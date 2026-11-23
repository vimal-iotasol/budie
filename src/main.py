"""Budie application entry point & controller.

Wires together the audio capture, transcription, LLM, screen-solver, and the
PyQt6 overlay. Registers global hotkeys via ``pynput`` and bridges their
callbacks (which run on a background thread) into the GUI thread using Qt
signals.
"""

from __future__ import annotations

import logging
import queue
import sys
from pathlib import Path
from typing import Optional

# Ensure workspace root is in sys.path for direct script execution.
# When frozen by PyInstaller, modules are already bundled so this is skipped.
if not getattr(sys, "frozen", False):
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

try:
    from .audio_capture import AudioCaptureWorker
    from .config_loader import AppConfig, load_config, parse_resume_summary
    from .intelligent_agent import IntelligentAssessmentAgent
    from .llm_engine import ConversationHistory, LLMWorker
    from .screen_solver import ScreenSolverWorker
    from .transcriber import TranscriberWorker
    from .ui_overlay import CareerContextDialog, OverlayWindow
    from .window_utils import get_window_bounds, find_window_by_title, find_test_or_browser_window
except ImportError:
    from src.audio_capture import AudioCaptureWorker
    from src.config_loader import AppConfig, load_config, parse_resume_summary
    from src.intelligent_agent import IntelligentAssessmentAgent
    from src.llm_engine import ConversationHistory, LLMWorker
    from src.screen_solver import ScreenSolverWorker
    from src.transcriber import TranscriberWorker
    from src.ui_overlay import CareerContextDialog, OverlayWindow
    from src.window_utils import get_window_bounds, find_window_by_title, find_test_or_browser_window

logger = logging.getLogger("budie")


class HotkeyBridge(QObject):
    """Bridges pynput hotkey callbacks (background thread) to Qt signals.

    pynput's global hotkey listener runs on its own daemon thread. We must not
    touch Qt widgets from that thread, so we emit signals that Qt delivers on
    the main GUI thread.
    """

    force_answer = pyqtSignal()
    screen_solve = pyqtSignal()
    analyze_media = pyqtSignal()
    clear = pyqtSignal()
    toggle_visibility = pyqtSignal()
    toggle_click_through = pyqtSignal()
    open_settings = pyqtSignal()


class Application:
    """Top-level controller owning all workers and the overlay window."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.qt_app = QApplication.instance() or QApplication(sys.argv)
        self.qt_app.setQuitOnLastWindowClosed(False)
        self.overlay = OverlayWindow(config.ui)

        # Shared audio queue between capture (thread) and transcriber (QThread).
        self.audio_queue: "queue.Queue[object]" = queue.Queue()

        # Conversation history shared across LLM workers.
        self.history = ConversationHistory()

        # Local documentation is opt-in and only attached to Ollama requests.
        self.document_retriever = None
        knowledge_cfg = self.config.knowledge
        if knowledge_cfg.enabled:
            if self.config.active_provider != "ollama":
                logger.warning("Local documentation is enabled but will only be used with the Ollama provider.")
            else:
                from src.document_retriever import DocumentRetriever

                index_path = Path(knowledge_cfg.index_path).expanduser()
                if not index_path.is_absolute():
                    index_path = self.config.root_dir / index_path
                self.document_retriever = DocumentRetriever(
                    index_path=index_path,
                    top_k=knowledge_cfg.top_k,
                    max_context_chars=knowledge_cfg.max_context_chars,
                )

        # Workers.
        self.audio_worker: Optional[AudioCaptureWorker] = None
        self.transcriber_worker: Optional[TranscriberWorker] = None
        self.llm_worker: Optional[LLMWorker] = None
        self.screen_solver: Optional[ScreenSolverWorker] = None

        # Periodic feature timers (toggleable via Analyze Call / Analyze Test).
        self._analyze_call_timer: Optional[QTimer] = None
        self._analyze_test_timer: Optional[QTimer] = None
        self._analyze_call_active = False
        self._analyze_test_active = False

        # Hotkey bridge.
        self.hotkey_bridge = HotkeyBridge()
        self._hotkey_listener = None
        # Non-modal settings dialog reference.
        self._context_dialog = None

        # Intelligent Assessment Agent for deduplication, session memory,
        # perceptual screen diffing, and speech audio deduplication.
        self.agent = IntelligentAssessmentAgent()

        # Intelligent caching: the last detected question + its answer, so the
        # periodic solver doesn't re-query the AI for the same question.
        self._last_question = ""
        self._last_answer = ""

    # ----------------------------------------------------------- startup
    def start(self) -> int:
        self._configure_ui()
        self._start_audio_pipeline()
        self._register_hotkeys()
        self.overlay.show()
        logger.info(
            "Budie started (provider=%s, model=%s, mock=%s)",
            self.config.active_provider,
            self.config.llm.text_model,
            self.config.is_mock_mode,
        )
        return self.qt_app.exec()

    def _configure_ui(self) -> None:
        self.overlay.set_mode(
            self.config.is_mock_mode,
            provider_name=self.config.active_provider,
            model_name=self.config.llm.text_model,
        )
        self.overlay.set_resume_context(parse_resume_summary(self.config.resume_text))
        self.overlay.set_status("Listening", "#22c55e")
        self._analyze_call_active = False
        self.overlay.set_analyze_call_active(False)
        self._analyze_test_active = False
        self.overlay.set_analyze_test_active(False)
        self.overlay.request_context_dialog.connect(self._open_context_dialog)
        self.overlay.request_analyze_media.connect(self._analyze_media)
        self.overlay.request_screen_solve.connect(self._screen_solve)

    def _start_audio_pipeline(self) -> None:
        # 1. Audio capture (plain thread -> enqueues PCM chunks).
        audio_cfg = self.config.audio
        self.audio_worker = AudioCaptureWorker(
            audio_queue=self.audio_queue,
            sample_rate=audio_cfg.sample_rate,
            frame_duration=audio_cfg.frame_duration,
            silence_duration=audio_cfg.silence_duration,
            rms_threshold=audio_cfg.rms_threshold,
            device_name=audio_cfg.device_name,
        )

        # 2. Transcriber (QThread -> emits partial/final transcript signals).
        self.transcriber_worker = TranscriberWorker(
            audio_queue=self.audio_queue,
            api_key=self.config.deepgram_api_key,
            model=self.config.transcriber.deepgram_model,
            mode=getattr(self.config.transcriber, "mode", "auto"),
            whisper_model=getattr(self.config.transcriber, "whisper_model", "tiny.en"),
            endpointing=self.config.transcriber.endpointing,
            sample_rate=audio_cfg.sample_rate,
        )
        self.transcriber_worker.partial_transcript.connect(self.overlay.set_partial_transcript)
        self.transcriber_worker.final_transcript.connect(self._on_final_transcript)
        self.transcriber_worker.error.connect(lambda msg: self.overlay.set_status(f"STT error: {msg[:40]}", "#ef4444"))

        self.transcriber_worker.start()
        # Start audio capture after transcriber is ready to consume.
        self.audio_worker.start()

    # -------------------------------------------------------- LLM trigger
    def _on_final_transcript(self, transcript: str) -> None:
        clean = transcript.strip()
        if not clean:
            return

        # Intelligent Agent audio deduplication (filters echoes and immediate repeats)
        if getattr(self, "agent", None) is not None:
            if not self.agent.evaluate_audio_transcript(clean):
                logger.debug("Intelligent Agent filtered repeated/echoed audio utterance: '%s'", clean)
                return

        # Filter out short filler utterances if an answer is currently in progress
        words = clean.split()
        is_filler = len(words) <= 2 and clean.lower().rstrip(".!,?") in (
            "yeah", "yes", "no", "okay", "ok", "uh", "um", "ah", "hmm", "right",
            "sure", "alright", "got it", "i see", "thanks", "thank you", "hello", "hi"
        )
        if is_filler and self.llm_worker is not None and self.llm_worker.isRunning():
            logger.debug("Ignoring filler audio utterance '%s' while answer generation is active", clean)
            return

        # Prevent duplicate answer generation for identical question
        if getattr(self, "_active_question", "") == clean and self.llm_worker is not None and self.llm_worker.isRunning():
            logger.debug("Question '%s' is already being answered; skipping duplicate trigger", clean)
            return

        self._active_question = clean

        # Cancel any in-flight answer cleanly.
        if self.llm_worker is not None and self.llm_worker.isRunning():
            self.llm_worker.stop()
            self.llm_worker.wait(300)

        self.overlay.set_answer_header(clean)
        self.overlay.set_status("Generating answer...", "#3b82f6")

        llm_cfg = self.config.llm
        self.llm_worker = LLMWorker(
            provider=self.config.active_provider,
            base_url=self.config.provider_base_url,
            api_key=self.config.provider_api_key,
            system_prompt=self.config.system_prompt,
            model=llm_cfg.text_model,
            temperature=llm_cfg.temperature,
            max_tokens=llm_cfg.max_tokens,
            history=self.history,
            document_retriever=self.document_retriever,
        )
        self.llm_worker.answer_started.connect(lambda: self.overlay.set_status("Answering...", "#22c55e"))
        self.llm_worker.token_received.connect(self.overlay.append_answer_token)
        self.llm_worker.answer_finished.connect(self._on_answer_finished)
        self.llm_worker.error.connect(self._on_llm_error)
        self.llm_worker.ask(clean)
        self.llm_worker.start()

    def _on_llm_error(self, msg: str) -> None:
        self.overlay.set_status(f"AI Notice: {msg[:35]}", "#f59e0b")
        if hasattr(self.overlay, "set_answer_error"):
            self.overlay.set_answer_error(msg)

    def _on_answer_finished(self, _answer: str) -> None:
        self.overlay.set_status("Listening", "#22c55e")

    # ----------------------------------------------------------- hotkeys
    def _register_hotkeys(self) -> None:
        from pynput import keyboard

        hk = self.config.hotkeys
        mapping = {
            hk.force_answer: lambda: self.hotkey_bridge.force_answer.emit(),
            hk.screen_solve: lambda: self.hotkey_bridge.screen_solve.emit(),
            hk.clear: lambda: self.hotkey_bridge.clear.emit(),
            hk.toggle_visibility: lambda: self.hotkey_bridge.toggle_visibility.emit(),
            hk.toggle_click_through: lambda: self.hotkey_bridge.toggle_click_through.emit(),
        }
        if hasattr(hk, "open_settings") and hk.open_settings:
            mapping[hk.open_settings] = lambda: self.hotkey_bridge.open_settings.emit()
        if hasattr(hk, "analyze_media") and hk.analyze_media:
            mapping[hk.analyze_media] = lambda: self.hotkey_bridge.analyze_media.emit()
        else:
            mapping["<ctrl>+<shift>+m"] = lambda: self.hotkey_bridge.analyze_media.emit()

        try:
            self._hotkey_listener = keyboard.GlobalHotKeys(mapping)
            self._hotkey_listener.daemon = True
            self._hotkey_listener.start()
        except Exception as e:
            logger.warning(f"Could not register global hotkeys: {e}")

        self.hotkey_bridge.force_answer.connect(self._force_answer)
        self.hotkey_bridge.screen_solve.connect(self._screen_solve)
        self.hotkey_bridge.analyze_media.connect(self._analyze_media)
        self.hotkey_bridge.clear.connect(self.overlay.clear)
        self.hotkey_bridge.toggle_visibility.connect(self._toggle_visibility)
        self.hotkey_bridge.toggle_click_through.connect(self.overlay.toggle_click_through)
        self.hotkey_bridge.open_settings.connect(self._open_context_dialog)
        logger.info("Global hotkeys registered")

    def _force_answer(self) -> None:
        """Force-trigger an answer using the latest partial transcript."""
        text = self.overlay.caption_label.text().replace("🎙 ", "").strip()
        if text and text != "Awaiting interviewer speech...":
            self._on_final_transcript(text)

    def _analyze_media(self) -> None:
        """Toggle active analysis of ongoing media/call audio."""
        self._analyze_call_active = not self._analyze_call_active
        self.overlay.set_analyze_call_active(self._analyze_call_active)

        if self._analyze_call_active:
            if self.audio_worker is not None:
                self.audio_worker.resume_capture()
            self.overlay.set_status("Call Analysis: ON (Listening to speaker)", "#0284c7")
            self.overlay.caption_label.setText("🎙 Awaiting interviewer speech...")
            # Analyze any ongoing call discussion or recently heard audio
            self._run_analyze_media()
        else:
            if self.audio_worker is not None:
                self.audio_worker.pause_capture()
            if self._analyze_call_timer is not None:
                self._analyze_call_timer.stop()
            self.overlay.set_status("Call Analysis: OFF (Audio Paused)", "#9ca3af")
            self.overlay.caption_label.setText("Audio listening paused · Click 'Analyze Call' to activate")

    def _run_analyze_media(self) -> None:
        """Analyze ongoing media/call audio heard on the speaker and generate immediate answer."""
        text = self.overlay.caption_label.text().replace("🎙 ", "").strip()
        if not text or text.startswith("Awaiting") or text.startswith("Audio listening"):
            if self.audio_worker and hasattr(self.audio_worker, "get_recent_speech_audio"):
                recent_samples = self.audio_worker.get_recent_speech_audio()
                if recent_samples.size > 8000:
                    self.overlay.set_status("Transcribing ongoing audio...", "#3b82f6")
                    try:
                        from faster_whisper import WhisperModel
                        wm = WhisperModel(getattr(self.config.transcriber, "whisper_model", "tiny.en"), device="cpu", compute_type="int8")
                        segments, _ = wm.transcribe(recent_samples, beam_size=1, language="en")
                        text = " ".join(s.text.strip() for s in segments).strip()
                    except Exception as exc:
                        logger.warning("On-demand audio transcribe fallback: %s", exc)
                        text = "Ongoing call discussion"
        if not text or text.startswith("Awaiting") or text.startswith("Audio listening"):
            text = "Summarize the key questions or technical discussion from this call/video and provide my tailored STAR answer."

        logger.info("Analyzing ongoing media/call audio: %s", text[:80])
        self.overlay.set_status("Analyzing call audio...", "#3b82f6")
        self._on_final_transcript(text)

    def _screen_solve(self) -> None:
        """Toggle periodic capture-and-solve of the test/questionnaire window."""
        self._analyze_test_active = not self._analyze_test_active
        self.overlay.set_analyze_test_active(self._analyze_test_active)

        if self._analyze_test_active:
            # Run solve immediately with force=True for the initial user trigger
            self._run_screen_solve(force=True)
            if self._analyze_test_timer is None:
                self._analyze_test_timer = QTimer(self.overlay)
                self._analyze_test_timer.timeout.connect(self._run_screen_solve)
            # Re-read screen for OCR every 4 seconds to detect changes
            self._analyze_test_timer.start(4_000)
            self.overlay.set_status("🧠 Agent: Active (monitoring screen every 4s)", "#7c3aed")
        else:
            if self._analyze_test_timer is not None:
                self._analyze_test_timer.stop()
            if self.screen_solver is not None and self.screen_solver.isRunning():
                self.screen_solver.stop()
            self.overlay.set_status("🧠 Agent: Paused", "#9ca3af")

    def _run_screen_solve(self, force: bool = False) -> None:
        """Capture the screen/window and solve the visible test question with Intelligent Agent."""
        if self.screen_solver is not None and self.screen_solver.isRunning():
            return

        # Resolve the capture region: target window if configured, else auto-detect active test / browser
        target_window = (getattr(self.config, "target_window", "") or "").strip()
        is_auto = target_window.lower() in (
            "auto_browser", "auto-browser", "auto", "browser", "test",
            "[auto-detect active browser / test window]",
        )
        is_fullscreen = not target_window or target_window.lower() in (
            "[full screen monitor]", "[fullscreen]", "fullscreen", "full screen", "full"
        )

        if is_auto:
            target_info = find_test_or_browser_window()
        elif is_fullscreen:
            target_info = None
        else:
            # Manually configured window: strictly find this configured window without snapping to active window
            target_info = find_window_by_title(target_window, fallback_to_active=False)

        if target_info is not None:
            x, y, w, h = target_info.to_tuple()
            # Crop top ~75px on browser windows to omit browser tabs, URL bar, bookmarks
            is_browser = any(b in target_info.title.lower() for b in ("chrome", "edge", "firefox", "brave", "opera", "vivaldi"))
            if is_browser and h > 220:
                crop_top = min(75, int(h * 0.15))
                capture_region = (x, y + crop_top, w, h - crop_top)
            else:
                capture_region = (x, y, w, h)

            target_title = target_info.title
            if len(target_title) > 38:
                target_title = target_title[:35] + "..."
            self.overlay.set_status(f"🧠 Agent: Inspecting {target_title}...", "#3b82f6")
        else:
            capture_region = None
            if not is_fullscreen and target_window:
                short_req = target_window if len(target_window) <= 25 else target_window[:22] + "..."
                target_title = short_req
                logger.warning("Configured window '%s' not visible. Capturing full screen.", target_window)
                self.overlay.set_status(f"⚠️ Window '{short_req}' not found (capturing screen)...", "#f59e0b")
            else:
                target_title = "Screen"
                self.overlay.set_status("🧠 Agent: Inspecting screen (OCR 4s)...", "#3b82f6")

        llm_cfg = self.config.llm
        solver_mode = getattr(self.config, "solver_mode", "auto") or "auto"
        auto_click = getattr(self.config, "auto_click_answer", False)
        concise = getattr(self.config, "concise_answer", False)

        # Temporarily hide overlay only if it intersects the capture region
        # so candidate reading the HUD experiences no UI flicker during the 4-second loop
        was_visible = hasattr(self, "overlay") and self.overlay is not None and self.overlay.isVisible()
        overlay_rect = None
        should_hide = False
        if was_visible:
            geom = self.overlay.geometry()
            overlay_rect = (geom.x(), geom.y(), geom.width(), geom.height())
            if capture_region is None:
                should_hide = True
            else:
                cx, cy, cw, ch = capture_region
                ox, oy, ow, oh = overlay_rect
                should_hide = not (ox + ow <= cx or cx + cw <= ox or oy + oh <= cy or cy + ch <= oy)

        pre_img = None
        if should_hide:
            self.overlay.hide()
            QApplication.processEvents()

        try:
            import mss
            from PIL import Image
            with mss.MSS() as sct:
                if capture_region is not None:
                    left, top, width, height = capture_region
                    mon = {"left": left, "top": top, "width": width, "height": height}
                else:
                    mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                raw = sct.grab(mon)
                pre_img = Image.frombytes("RGB", raw.size, raw.rgb)
        except Exception as exc:
            logger.debug("GUI-thread unobstructed MSS screen grab failed: %s", exc)
        finally:
            if should_hide:
                self.overlay.show()
                QApplication.processEvents()

        self.screen_solver = ScreenSolverWorker(
            # Text model config (used by the OCR -> text-LLM path).
            provider=self.config.active_provider,
            base_url=self.config.provider_base_url,
            api_key=self.config.provider_api_key,
            # Vision model config (may differ from the text model).
            vision_provider=self.config.vision_provider,
            vision_base_url=self.config.vision_base_url,
            vision_api_key=self.config.vision_api_key,
            system_prompt=self.config.vision_system_prompt,
            text_model=llm_cfg.text_model,
            vision_model=llm_cfg.vision_model,
            max_tokens=llm_cfg.max_tokens,
            solver_mode=solver_mode,
            capture_region=capture_region,
            overlay_rect=overlay_rect,
            auto_click_answer=auto_click,
            concise_answer=concise,
            agent=getattr(self, "agent", None),
            force_refresh=force,
            target_title=target_title,
            pre_captured_img=pre_img,
            last_question=self._last_question,
            last_answer=self._last_answer,
        )
        self.screen_solver.status.connect(lambda s: self.overlay.set_status(s, "#3b82f6"))
        self.screen_solver.question_detected.connect(self._on_question_detected)
        self.screen_solver.solved.connect(self._on_screen_solved)
        self.screen_solver.error.connect(lambda m: self.overlay.set_status(f"Solver error: {m[:40]}", "#ef4444"))
        self.screen_solver.start()

    def _on_question_detected(self, question: str) -> None:
        import re
        clean_q = question.strip()
        # Clean redundant markers like "Q:", "Question:", "Test Q:", "1. Question"
        clean_q = re.sub(r"^(?:(?:\d+[\.\)\:\-]\s*)?(?:q(?:uestion)?|test\s*q)\s*[:\.\-]?\s*)+", "", clean_q, flags=re.IGNORECASE).strip()
        if clean_q:
            # Display the full question without truncation in the HUD question card
            self.overlay.set_answer_header(clean_q)
            status_summary = clean_q[:42] + "..." if len(clean_q) > 45 else clean_q
            self.overlay.set_status(f"Solving: {status_summary}", "#3b82f6")
        # Cache the question stem so the next cycle can skip the AI if unchanged.
        if question and question.strip():
            self._last_question = question.strip()

    def _on_screen_solved(self, answer: str) -> None:
        self.overlay.set_answer(answer)
        self.overlay.set_status("Solved", "#22c55e")
        # Cache the answer keyed to the last detected question.
        if answer and answer.strip():
            self._last_answer = answer.strip()

    def _toggle_visibility(self) -> None:
        if self.overlay.isVisible():
            self.overlay.hide()
        else:
            self.overlay.show()

    def _open_context_dialog(self) -> None:
        """Open the settings and career context dialog (non-modal, not always-on-top)."""
        # If the dialog is already open, just raise/focus it.
        if getattr(self, "_context_dialog", None) is not None and self._context_dialog.isVisible():
            self._context_dialog.raise_()
            self._context_dialog.activateWindow()
            return
        # NOTE: parent=None so the dialog is a truly independent top-level window.
        # Passing the overlay as parent would inherit its Tool / AlwaysOnTop flags
        # on Windows, which strips the minimize/maximize buttons and keeps it on top.
        dialog = CareerContextDialog(self.config, parent=None)
        dialog.context_saved.connect(self._on_context_updated)
        dialog.audio_settings_saved.connect(self._on_audio_settings_updated)
        dialog.window_settings_saved.connect(self._on_window_settings_updated)
        # Keep a reference so the dialog is not garbage collected while open.
        self._context_dialog = dialog
        # The dialog manages its own always-on-top state (see CareerContextDialog.
        # changeEvent): it stays above the overlay while active and drops to a
        # normal window when the user switches to another app.  We deliberately
        # do NOT touch the overlay's window flags here, because toggling them
        # recreates the overlay's native window while background audio/transcriber
        # threads are emitting signals to it — that causes a native crash.
        dialog.finished.connect(self._on_context_dialog_closed)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_context_dialog_closed(self, result: int = 0) -> None:
        """Clean up the dialog reference after it closes."""
        self._context_dialog = None

    def _on_window_settings_updated(
        self, target_window: str, solver_mode: str,
        auto_click_answer: bool = False, concise_answer: bool = False,
    ) -> None:
        """Apply target window capture, question solver mode, and auto-answer options."""
        self.config.update_window_settings(
            target_window=target_window,
            solver_mode=solver_mode,
            auto_click_answer=auto_click_answer,
            concise_answer=concise_answer,
        )
        behaviour = []
        if concise_answer:
            behaviour.append("concise")
        if auto_click_answer:
            behaviour.append("auto-click")
        behaviour_str = " (" + ", ".join(behaviour) + ")" if behaviour else ""
        if target_window:
            self.overlay.set_status(
                f"Target window: {target_window} (mode: {solver_mode}){behaviour_str}",
                "#22c55e",
            )
        else:
            self.overlay.set_status(
                f"Full-screen capture (mode: {solver_mode}){behaviour_str}", "#22c55e"
            )
        logger.info(
            "Window settings updated: target_window=%r solver_mode=%r auto_click=%r concise=%r",
            target_window, solver_mode, auto_click_answer, concise_answer,
        )

    def _on_audio_settings_updated(
        self, device_name: str, rms_threshold: float, silence_duration: float
    ) -> None:
        """Apply new audio capture settings and restart the capture worker."""
        self.config.update_audio(
            device_name=device_name,
            rms_threshold=rms_threshold,
            silence_duration=silence_duration,
        )
        # Restart audio capture worker with the new settings.
        if self.audio_worker is not None:
            self.audio_worker.stop()
            self.audio_worker.join(2.0)
        audio_cfg = self.config.audio
        self.audio_worker = AudioCaptureWorker(
            audio_queue=self.audio_queue,
            sample_rate=audio_cfg.sample_rate,
            frame_duration=audio_cfg.frame_duration,
            silence_duration=audio_cfg.silence_duration,
            rms_threshold=audio_cfg.rms_threshold,
            device_name=audio_cfg.device_name,
        )
        self.audio_worker.start()
        device_label = audio_cfg.device_name or "default speaker"
        self.overlay.set_status(f"Audio: {device_label}", "#22c55e")
        logger.info(
            "Audio capture restarted: device=%s, rms=%.4f, silence=%.1fs",
            device_label, rms_threshold, silence_duration,
        )

    def _on_context_updated(
        self,
        resume_text: str,
        job_text: str,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
    ) -> None:
        """Handle context and provider updates saved from CareerContextDialog."""
        self.config.update_career_context(resume=resume_text, job_description=job_text)
        self.config.update_llm_provider(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
        )
        self.overlay.set_mode(
            self.config.is_mock_mode,
            provider_name=self.config.active_provider,
            model_name=self.config.llm.text_model,
        )
        self.overlay.set_resume_context(parse_resume_summary(self.config.resume_text))
        self.overlay.set_status(f"Context updated: {provider.upper()}", "#22c55e")
        logger.info(
            "Context and provider updated at runtime: provider=%s, model=%s, resume_len=%d",
            provider,
            model,
            len(resume_text),
        )

    # ----------------------------------------------------------- cleanup
    def shutdown(self) -> None:
        # Stop periodic feature timers.
        if self._analyze_call_timer is not None:
            self._analyze_call_timer.stop()
        if self._analyze_test_timer is not None:
            self._analyze_test_timer.stop()
        if self.audio_worker is not None:
            self.audio_worker.stop()
            self.audio_worker.join(2.0)
        if self.transcriber_worker is not None:
            self.transcriber_worker.stop()
            self.transcriber_worker.wait(1000)
        if self.llm_worker is not None and self.llm_worker.isRunning():
            self.llm_worker.stop()
            self.llm_worker.wait(1000)
        if self.screen_solver is not None and self.screen_solver.isRunning():
            self.screen_solver.stop()
            self.screen_solver.wait(1000)
        if self._hotkey_listener is not None:
            self._hotkey_listener.stop()
        # Disconnect all signals so stale lambdas/slots don't fire against a
        # deleted overlay after this Application is garbage collected.
        for obj in (self.audio_worker, self.transcriber_worker,
                    self.llm_worker, self.screen_solver):
            if obj is not None:
                try:
                    obj.disconnect()
                except Exception:
                    pass


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Budie - Local AI Interview Copilot")
    parser.add_argument("--test-run", type=float, default=None, help="Automatically exit after N seconds (for dry-run testing)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = load_config()
    app = Application(config)
    if args.test_run:
        QTimer.singleShot(int(args.test_run * 1000), app.qt_app.quit)
    try:
        return app.start()
    finally:
        app.shutdown()


# Aliases for flexible importing
BudieApp = Application
OpenParakeetApp = BudieApp


if __name__ == "__main__":
    sys.exit(main())

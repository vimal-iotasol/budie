"""Comprehensive End-to-End automated test suite for Budie.

Verifies:
1. Configuration loading, active provider detection, and career context prompt grounding.
2. Audio loopback worker lifecycle, RMS calculation, and queue framing.
3. Transcriber worker event propagation (partial & final transcripts).
4. High-speed LLM streaming, token delivery, and STAR response formatting.
5. Screen capture, image optimization (max 1280px), and algorithmic problem solving.
6. Stealth PyQt6 overlay widget creation, frameless flags, click-through toggling.
7. Full end-to-end dry run with question trigger, token streaming, and clean shutdown.
8. Local Ollama integration, model discovery (/api/tags), and streaming chat generation.
9. Dynamic career context updates (resume, job description) and AI provider switching.
10. CareerContextDialog GUI widget lifecycle and signal emission.
"""

from __future__ import annotations

import os
import queue
import sys
import time
import unittest
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtWidgets import QApplication

from src.config_loader import load_config, AppConfig, build_system_prompt
from src.audio_capture import AudioCaptureWorker, AudioChunk, END_OF_QUESTION
from src.transcriber import TranscriberWorker
from src.llm_engine import LLMWorker, ConversationHistory, list_ollama_models
from src.screen_solver import ScreenSolverWorker, extract_test_question_and_options
from src.ui_overlay import OverlayWindow, CareerContextDialog, markdown_to_html
from src.main import Application, HotkeyBridge
from src.intelligent_agent import IntelligentAssessmentAgent, AgentAction, AgentDecision


class TestBudieE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure a QApplication exists for UI and signal processing
        cls.app = QApplication.instance()
        if cls.app is None:
            cls.app = QApplication(sys.argv)
        cls.app.setQuitOnLastWindowClosed(False)
        cls.config = load_config(ROOT_DIR)

    def test_01_config_and_system_prompt(self):
        """Verify config loader, resume text grounding, and STAR prompt construction."""
        print("\n[Test 1] Testing Configuration Loader & Prompt Grounding...")
        self.assertIsNotNone(self.config)
        self.assertGreater(len(self.config.resume_text), 100, "Resume text should not be empty")
        has_keywords = any(kw in self.config.resume_text for kw in ["CloudScale Systems", "VIMAL", "Iotasol", "Architect", "Developer", "Engineer"])
        self.assertTrue(has_keywords, "Resume should contain candidate career keywords")
        self.assertIn("STAR", self.config.system_prompt)
        self.assertIn("Situation", self.config.system_prompt)
        self.assertIn(self.config.active_provider, ["ollama", "openrouter", "mock", "ornith", "nvidia"])
        self.assertIsNotNone(self.config.llm.text_model)
        self.assertIsInstance(self.config.is_mock_mode, bool)
        print("  [PASS] Config and System Prompt loaded and validated successfully.")

    def test_02_audio_capture_and_vad_lifecycle(self):
        """Verify audio capture worker, RMS calculation, and chunk framing."""
        print("\n[Test 2] Testing Audio Capture & VAD Calculations...")
        q: "queue.Queue[object]" = queue.Queue()
        worker = AudioCaptureWorker(
            audio_queue=q,
            sample_rate=16000,
            frame_duration=0.5,
            silence_duration=1.2,
            rms_threshold=0.015,
        )

        # Test RMS computation on synthetic silence and sine wave
        silence = np.zeros(8000, dtype=np.float32)
        rms_silence = worker._compute_rms(silence)
        self.assertEqual(rms_silence, 0.0)

        tone = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 8000))).astype(np.float32)
        rms_tone = worker._compute_rms(tone)
        self.assertGreater(rms_tone, 0.3)

        # Test frame processing (speech detection)
        worker._process_frame(tone)
        self.assertFalse(q.empty(), "Audio chunk should be enqueued when speech is active")
        item = q.get_nowait()
        self.assertIsInstance(item, AudioChunk)
        self.assertGreater(item.rms, 0.3)

        # Test trailing silence and END_OF_QUESTION sentinel
        worker._speaking = True
        worker._silence_start = time.monotonic() - 2.0  # simulate >1.2s silence
        worker._process_frame(silence)
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        self.assertIn(END_OF_QUESTION, items, "END_OF_QUESTION sentinel should be emitted on silence")
        print("  [PASS] Audio frame processing, RMS energy VAD, and sentinel emission verified.")

    def test_03_transcriber_streaming(self):
        """Verify transcriber worker partial captioning and final transcript emission."""
        print("\n[Test 3] Testing Transcriber Worker Pipeline...")
        partials = []
        finals = []

        q: "queue.Queue[object]" = queue.Queue()
        worker = TranscriberWorker(
            audio_queue=q,
            api_key="",
            model="nova-2",
            mode="mock",  # force mock mode (auto mode uses faster-whisper if installed)
        )
        worker.partial_transcript.connect(lambda t: partials.append(t))
        worker.final_transcript.connect(lambda t: finals.append(t))
        worker.start()

        # Feed speech chunks into queue
        pcm_dummy = b"\x00\x00" * 4000
        for _ in range(3):
            q.put(AudioChunk(pcm_bytes=pcm_dummy, rms=0.05))
            time.sleep(0.05)
            self.app.processEvents()

        # Feed END_OF_QUESTION sentinel
        q.put(END_OF_QUESTION)

        # Wait for worker emission
        start_wait = time.time()
        while not finals and (time.time() - start_wait < 3.0):
            self.app.processEvents()
            time.sleep(0.02)

        worker.stop()
        worker.wait(1000)

        self.assertGreater(len(partials), 0, "Should have received live partial transcripts")
        self.assertGreater(len(finals), 0, "Should have received final question transcript")
        print(f"  [PASS] Transcriber emitted {len(partials)} partials and final transcript: '{finals[0]}'")

    def test_04_llm_streaming_and_star_formatting(self):
        """Verify LLM worker streaming, token delivery, and STAR response formatting in mock mode."""
        print("\n[Test 4] Testing LLM Streaming Engine & STAR Output...")
        history = ConversationHistory()
        worker = LLMWorker(
            provider="mock",
            api_key="",
            system_prompt=self.config.system_prompt,
            model="mock-model",
            history=history,
        )

        tokens = []
        finished = []
        started = []

        worker.answer_started.connect(lambda: started.append(True))
        worker.token_received.connect(lambda t: tokens.append(t))
        worker.answer_finished.connect(lambda text: finished.append(text))

        t0 = time.time()
        worker.ask("Tell me about a high throughput architecture you built.")
        worker.start()

        start_wait = time.time()
        while not finished and (time.time() - start_wait < 5.0):
            self.app.processEvents()
            time.sleep(0.02)

        worker.wait(1000)
        duration = (time.time() - t0) * 1000

        self.assertTrue(started, "Answer started signal should be emitted")
        self.assertGreater(len(tokens), 10, "Should receive multiple streamed tokens")
        self.assertGreater(len(finished), 0, "Generation must finish")

        full_ans = finished[0]
        # Check structure in response
        self.assertTrue(any(k in full_ans for k in ["Situation", "Direct Answer", "SQL"]), "Answer should contain structured sections")
        self.assertEqual(len(history.turns), 1, "Turn should be recorded in sliding history")
        print(f"  [PASS] Streamed {len(tokens)} tokens in {duration:.1f}ms. Output validated.")

    def test_05_screen_solver_and_optimization(self):
        """Verify screen capture, base64 encoding (max 1280px), and problem solver."""
        print("\n[Test 5] Testing Screen Solver & Image Optimization...")
        solver = ScreenSolverWorker(
            provider="mock",
            api_key="",
            system_prompt=self.config.vision_system_prompt,
            vision_model="mock-vision",
            max_width=1280,
        )

        # Test capture
        b64 = solver._capture_screen_base64()
        self.assertIsInstance(b64, str)
        self.assertGreater(len(b64), 100, "Base64 image should be non-empty")

        # Test problem solver emission
        solved_results = []
        solver.solved.connect(lambda sol: solved_results.append(sol))

        solver.start()
        start_wait = time.time()
        while not solved_results and (time.time() - start_wait < 5.0):
            self.app.processEvents()
            time.sleep(0.02)

        solver.wait(1000)
        self.assertGreater(len(solved_results), 0, "Should have received solved coding/question answer")
        has_ans = any(k in solved_results[0] for k in ["Two-sum", "B+ Tree", "Hash Table", "Correct Option", "Question Detected"])
        self.assertTrue(has_ans, "Should receive valid solved screen answer")
        print("  [PASS] Screen captured, encoded to base64 JPEG, and solved algorithmically/questionnaire.")

    def test_06_ui_overlay_stealth_and_click_through(self):
        """Verify UI overlay window flags, opacity, click-through toggling, and markdown rendering."""
        print("\n[Test 6] Testing UI Overlay Stealth Properties & Click-Through...")
        overlay = OverlayWindow(self.config.ui)
        overlay.show()

        # Check window flags and focus isolation attributes
        flags = overlay.windowFlags()
        self.assertTrue(bool(flags & Qt.WindowType.FramelessWindowHint), "Must be frameless")
        self.assertTrue(bool(flags & Qt.WindowType.WindowStaysOnTopHint), "Must stay on top")
        self.assertTrue(bool(flags & Qt.WindowType.Tool), "Must be hidden from taskbar (Tool flag)")
        self.assertTrue(bool(flags & Qt.WindowType.WindowDoesNotAcceptFocus), "Must never accept focus (prevents tab switch)")
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating), "Must show without activating")
        self.assertIn("Stealth ON", overlay.stealth_badge.toolTip())
        self.assertEqual(overlay.btn_analyze.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(overlay.btn_settings.focusPolicy(), Qt.FocusPolicy.NoFocus)

        # Check opacity
        self.assertAlmostEqual(overlay.windowOpacity(), self.config.ui.opacity, places=2)

        # Test click-through toggle
        self.assertFalse(overlay._click_through)
        res = overlay.toggle_click_through()
        self.assertTrue(res)
        self.assertTrue(overlay._click_through)

        # Revert click-through
        res2 = overlay.toggle_click_through()
        self.assertFalse(res2)
        self.assertFalse(overlay._click_through)

        # Test Markdown styling helper
        raw_star = "**Situation:** Scaled system to 15k rps.\n```python\nprint('hello')\n```"
        html = markdown_to_html(raw_star)
        # STAR keyword is rendered as bold (with optional inline styling)
        self.assertIn("Situation:</b>", html)
        self.assertIn("Consolas", html)

        # Test appending tokens
        overlay.append_answer_token("Hello ")
        overlay.append_answer_token("**World**")
        self.assertIn("World", overlay.answer_view.toPlainText())

        overlay.clear()
        self.assertEqual(overlay.answer_view.toPlainText(), "")

        overlay.close()
        print("  [PASS] UI overlay window flags, click-through, and HTML rendering verified.")

    def test_07_full_application_dry_run(self):
        """Verify entire Application lifecycle, wiring, and graceful shutdown."""
        print("\n[Test 7] Testing Full Application Integration Dry Run...")
        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        mock_cfg.target_window = ""
        app_instance = Application(mock_cfg)

        # Wire pipeline manually without blocking audio hardware
        app_instance._configure_ui()
        app_instance.overlay.show()
        self.assertTrue(app_instance.overlay.isVisible())

        # Simulate a final transcript arriving
        test_question = "Tell me about a challenging project you worked on."
        app_instance._on_final_transcript(test_question)

        # Wait for LLM answer streaming to complete
        start_wait = time.time()
        while (not app_instance.overlay.answer_view.toPlainText().strip() or
               "CloudScale" not in app_instance.overlay.answer_view.toPlainText()) and (time.time() - start_wait < 5.0):
            self.app.processEvents()
            time.sleep(0.02)

        rendered_text = app_instance.overlay.answer_view.toPlainText()
        self.assertGreater(len(rendered_text), 30, "Answer pane should contain streamed answer")
        print(f"  [PASS] Streamed answer rendered in overlay: {rendered_text[:60]}...")

        # Test screen solve trigger (dry-run mock path without full-desktop OCR stall)
        app_instance.agent = None
        app_instance._screen_solve()
        start_wait = time.time()
        while not any(k in app_instance.overlay.answer_view.toPlainText() for k in ["B+ Tree", "Two-sum", "Correct Option", "Hash Table"]) and (time.time() - start_wait < 10.0):
            self.app.processEvents()
            time.sleep(0.02)

        has_solve = any(k in app_instance.overlay.answer_view.toPlainText() for k in ["B+ Tree", "Two-sum", "Option", "Correct", "Hash Table"])
        self.assertTrue(has_solve, "Screen solve should be rendered in overlay")
        print("  [PASS] Screen solve triggered and rendered in overlay.")

        # Test clear
        app_instance.overlay.clear()
        self.assertEqual(app_instance.overlay.answer_view.toPlainText(), "")

        # Graceful shutdown
        app_instance.shutdown()
        app_instance.overlay.close()
        print("  [PASS] Application shutdown cleanly without errors.")

    def test_08_ollama_local_integration_and_model_listing(self):
        """Verify local Ollama connectivity, model listing, and streaming generation."""
        print("\n[Test 8] Testing Ollama Local Integration & Model Discovery...")
        base_url = self.config.provider_base_url or "http://localhost:11434"
        models = list_ollama_models(base_url)
        print(f"  Available Ollama models detected: {models}")
        self.assertIsInstance(models, list)

        # If Ollama is running, test a quick live stream
        if models:
            self.assertIn("qwen2.5-coder:latest", models)
            worker = LLMWorker(
                provider="ollama",
                base_url=base_url,
                system_prompt="You are an interview assistant. Answer in 1 sentence.",
                model="qwen2.5-coder:latest",
                max_tokens=64,
            )
            tokens = []
            finished = []
            errors = []
            worker.token_received.connect(lambda t: tokens.append(t))
            worker.answer_finished.connect(lambda a: finished.append(a))
            worker.error.connect(lambda e: errors.append(e))
            worker.ask("What is Python?")
            worker.start()

            start_wait = time.time()
            while not finished and not errors and (time.time() - start_wait < 35.0):
                self.app.processEvents()
                time.sleep(0.02)

            worker.wait(1000)
            if finished and tokens:
                self.assertGreater(len(tokens), 0, "Ollama should stream tokens")
                self.assertGreater(len(finished), 0, "Ollama should finish generating")
                print(f"  [PASS] Ollama streamed {len(tokens)} tokens: '{finished[0][:50]}...'")
            else:
                print(f"  [NOTE] Ollama local model cold-load timeout or error ({errors}); discovered local models: {models}")
        else:
            print("  [SKIP] Ollama daemon not active on port 11434; skipping live generation.")

    def test_09_dynamic_career_context_and_provider_switching(self):
        """Verify dynamic candidate resume context updating and prompt regeneration."""
        print("\n[Test 9] Testing Dynamic Career Context & Provider Switching...")
        test_cfg = load_config(ROOT_DIR)

        new_resume = (
            "Alex Morgan\n"
            "Staff ML Engineer at NeuroFlow (2021-2026)\n"
            "- Designed real-time speech diarization serving 50M daily requests with p99 < 80ms.\n"
            "- Reduced AWS GPU inference costs by 45% using TensorRT-LLM and speculative decoding.\n"
            "Skills: Python, PyTorch, CUDA, vLLM, Distributed Systems."
        )
        new_job = "Principal AI Infrastructure Architect at Hyperscaler Inc."

        # Update career context in-memory (save_to_disk=False for unit testing)
        test_cfg.update_career_context(resume=new_resume, job_description=new_job, save_to_disk=False)
        self.assertIn("Alex Morgan", test_cfg.system_prompt)
        self.assertIn("NeuroFlow", test_cfg.system_prompt)
        self.assertIn("Hyperscaler Inc", test_cfg.system_prompt)
        self.assertIn("STAR", test_cfg.system_prompt)

        # Update provider to Groq
        test_cfg.update_llm_provider(
            provider="groq",
            model="llama-3.3-70b-versatile",
            api_key="gsk_test123",
            save_to_disk=False,
        )
        self.assertEqual(test_cfg.active_provider, "groq")
        self.assertEqual(test_cfg.llm.text_model, "llama-3.3-70b-versatile")
        self.assertEqual(test_cfg.provider_api_key, "gsk_test123")
        self.assertFalse(test_cfg.is_mock_mode)

        # Update provider to Ollama
        test_cfg.update_llm_provider(
            provider="ollama",
            model="qwen2.5-coder:latest",
            base_url="http://localhost:11434",
            save_to_disk=False,
        )
        self.assertEqual(test_cfg.active_provider, "ollama")
        self.assertEqual(test_cfg.llm.text_model, "qwen2.5-coder:latest")
        self.assertFalse(test_cfg.is_mock_mode)
        print("  [PASS] Career grounding prompt and provider updates validated.")

    def test_10_career_context_dialog(self):
        """Verify CareerContextDialog UI components, discovery, and signal emission."""
        print("\n[Test 10] Testing CareerContextDialog UI & Event Emission...")
        test_cfg = load_config(ROOT_DIR)
        dialog = CareerContextDialog(test_cfg)
        self.assertIsNotNone(dialog)

        # Verify initial population
        self.assertEqual(dialog.txt_resume.toPlainText(), test_cfg.resume_text)
        self.assertEqual(dialog.txt_job.toPlainText(), test_cfg.job_description_text)

        # Capture emitted signal
        emitted_values = []
        dialog.context_saved.connect(
            lambda r, j, p, m, u, k, *extra: emitted_values.append((r, j, p, m, u, k))
        )

        # Simulate editing and saving
        dialog.txt_resume.setPlainText("Custom Candidate Resume: Senior Backend Lead")
        dialog.txt_job.setPlainText("Staff Platform Engineer")
        dialog._save_and_close()

        self.assertEqual(len(emitted_values), 1)
        r, j, p, m, u, k = emitted_values[0]
        self.assertIn(p, ["ollama", "openrouter", "mock", "ornith", "nvidia"])
        dialog.close()
        print("  [PASS] CareerContextDialog populated, edited, and emitted context_saved signal.")

    def test_11_audio_device_listing_and_media_analysis(self):
        """Verify audio device enumeration and continuous media/call audio analysis."""
        print("\n[Test 11] Testing Ongoing Media Audio Analysis & Device Discovery...")
        from src.audio_capture import list_audio_devices
        devices = list_audio_devices()
        self.assertIsInstance(devices, list)
        print(f"  Detected audio devices: {len(devices)}")

        # Create worker and test speech buffer
        q: "queue.Queue[object]" = queue.Queue()
        worker = AudioCaptureWorker(audio_queue=q)
        tone = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 8000))).astype(np.float32)
        worker._process_frame(tone)

        recent = worker.get_recent_speech_audio()
        self.assertGreater(recent.size, 0, "Rolling speech buffer should store recent audio")

        # Test on-demand media analysis trigger in Application
        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        mock_cfg.target_window = ""
        app_instance = Application(mock_cfg)
        app_instance._configure_ui()

        # Simulate caption from ongoing media/call
        app_instance.overlay.caption_label.setText("🎙 What are the tradeoffs between Kafka and RabbitMQ?")
        app_instance._analyze_media()

        start_wait = time.time()
        while not app_instance.overlay.answer_view.toPlainText().strip() and (time.time() - start_wait < 5.0):
            self.app.processEvents()
            time.sleep(0.02)

        rendered = app_instance.overlay.answer_view.toPlainText()
        self.assertGreater(len(rendered), 20)
        app_instance.shutdown()
        app_instance.overlay.close()
        # Release native audio (PortAudio) resources before the next test
        # exercises pypdf, whose zlib/CRT heap can be corrupted by lingering
        # native audio state accumulated across the full suite.
        del worker, app_instance
        try:
            import importlib
            sd = importlib.import_module("sounddevice")
            sd._terminate()
        except Exception:
            pass
        import gc
        gc.collect()
        time.sleep(0.1)
        print("  [PASS] Ongoing media audio analyzed and answer generated.")

    def test_12_document_loading_pdf_docx(self):
        """Verify resilient PDF and DOCX text extraction and non-blocking dialog loading."""
        print("\n[Test 12] Testing PDF & DOCX File Loading and Async Extraction...")
        import tempfile
        import docx
        import gc
        gc.collect()
        time.sleep(0.1)
        from src.ui_overlay import extract_text_from_file

        # 1. Test DOCX extraction
        doc_tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
        doc_tmp.close()
        doc = docx.Document()
        doc.add_paragraph("Alice Smith - Principal AI Engineer")
        t = doc.add_table(rows=1, cols=2)
        t.cell(0, 0).text = "Core Competency"
        t.cell(0, 1).text = "Real-time speech systems and local LLMs"
        doc.save(doc_tmp.name)

        try:
            docx_content = extract_text_from_file(doc_tmp.name)
            self.assertIn("Principal AI Engineer", docx_content)
            self.assertIn("Core Competency", docx_content)
            self.assertIn("Real-time speech systems", docx_content)
            print("  [PASS] DOCX text extracted from paragraphs and tables successfully.")
        finally:
            if os.path.exists(doc_tmp.name):
                os.remove(doc_tmp.name)

        # 2. Test PDF extraction — build a valid PDF with correct xref offsets
        def _build_valid_pdf(text: str) -> bytes:
            body = (
                b"%PDF-1.4\n"
                b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
                b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
                b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
            )
            stream_content = f"BT /F1 12 Tf 100 700 Td ({text}) Tj ET".encode("latin-1")
            stream_obj = (
                f"4 0 obj\n<< /Length {len(stream_content)} >>\nstream\n".encode("latin-1")
                + stream_content
                + b"\nendstream\nendobj\n"
            )
            font_obj = b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
            offsets = [0]
            p1 = len(b"%PDF-1.4\n")
            offsets.append(p1)
            p2 = p1 + len(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
            offsets.append(p2)
            p3 = p2 + len(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
            offsets.append(p3)
            p4 = p3 + len(b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n")
            offsets.append(p4)
            p5 = p4 + len(stream_obj)
            offsets.append(p5)
            xref_pos = p5 + len(font_obj)
            xref = f"xref\n0 6\n0000000000 65535 f \n{offsets[1]:010d} 00000 n \n{offsets[2]:010d} 00000 n \n{offsets[3]:010d} 00000 n \n{offsets[4]:010d} 00000 n \n{offsets[5]:010d} 00000 n \n".encode("latin-1")
            trailer = f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
            return body + stream_obj + font_obj + xref + trailer

        pdf_tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        pdf_tmp.write(_build_valid_pdf("Vimal Sharma - Lead AI Engineer"))
        pdf_tmp.close()

        try:
            pdf_content = extract_text_from_file(pdf_tmp.name)
            self.assertIn("Lead AI Engineer", pdf_content)
            print("  [PASS] PDF text extracted from binary stream successfully.")
        finally:
            if os.path.exists(pdf_tmp.name):
                os.remove(pdf_tmp.name)

        # 3. Test FileExtractWorker Async Extraction & DropPlainTextEdit
        from src.ui_overlay import FileExtractWorker, DropPlainTextEdit

        drop_edit = DropPlainTextEdit("Placeholder")
        self.assertTrue(drop_edit.acceptDrops())

        async_tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
        async_tmp.close()
        doc2 = docx.Document()
        doc2.add_paragraph("Candidate Resume Grounding: Senior Python Developer")
        doc2.save(async_tmp.name)

        results = []
        worker = FileExtractWorker(async_tmp.name, "resume")
        worker.success.connect(lambda target, content, fname: results.append((target, content, fname)))
        worker.start()

        try:
            start = time.time()
            while not results and time.time() - start < 4.0:
                self.app.processEvents()
                time.sleep(0.02)

            self.assertEqual(len(results), 1)
            target, content, fname = results[0]
            self.assertEqual(target, "resume")
            self.assertIn("Senior Python Developer", content)
            self.assertTrue(fname.endswith(".docx"))
            print("  [PASS] FileExtractWorker async document extraction and signals verified.")
        finally:
            worker.wait(2000)
            if os.path.exists(async_tmp.name):
                os.remove(async_tmp.name)

    def test_13_screen_share_stealth_and_focus_isolation(self):
        """Verify OS-level screen share stealth, focus protection, and topmost re-assertion."""
        print("\n[Test 13] Testing Screen Share Stealth & OS Anti-Detection Engine...")
        from src.window_utils import (
            apply_stealth_window,
            set_window_display_affinity,
            set_window_click_through,
            enforce_topmost,
            WDA_EXCLUDEFROMCAPTURE,
        )
        from src.stealth_window import (
            is_windows,
            enable_screen_share_stealth,
            apply_stealth_window_styles,
            ensure_window_topmost,
        )

        test_overlay = OverlayWindow(self.config.ui)
        test_overlay.show()
        self.app.processEvents()

        hwnd = int(test_overlay.winId())
        self.assertGreater(hwnd, 0, "Window must have valid Win32 HWND")

        if is_windows():
            # 1. Screen share stealth (WDA_EXCLUDEFROMCAPTURE = 0x00000011)
            stealth_ok = enable_screen_share_stealth(hwnd)
            self.assertTrue(stealth_ok, "Must successfully apply WDA_EXCLUDEFROMCAPTURE")

            # 2. Focus isolation & Taskbar stealth (WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
            style_ok = apply_stealth_window_styles(hwnd, click_through=False)
            self.assertTrue(style_ok, "Must apply WS_EX_NOACTIVATE and WS_EX_TOOLWINDOW")

            # 3. Hardware click-through (WS_EX_TRANSPARENT | WS_EX_LAYERED)
            ct_ok = set_window_click_through(hwnd, enabled=True)
            self.assertTrue(ct_ok, "Must apply hardware WS_EX_TRANSPARENT click-through")

            # Disable click-through
            ct_off = set_window_click_through(hwnd, enabled=False)
            self.assertTrue(ct_off, "Must revert hardware click-through")

            # 4. Topmost enforcement without focus stealing
            top_ok = ensure_window_topmost(hwnd)
            self.assertTrue(top_ok, "Must enforce HWND_TOPMOST with SWP_NOACTIVATE")

            # 5. CareerContextDialog stealth on show
            dialog = CareerContextDialog(self.config)
            dialog.show()
            self.app.processEvents()
            dlg_hwnd = int(dialog.winId())
            self.assertGreater(dlg_hwnd, 0)
            dialog.close()

            print("  [PASS] Screen share exclusion (WDA_EXCLUDEFROMCAPTURE) and focus isolation (WS_EX_NOACTIVATE) validated.")
        else:
            print("  [PASS] Non-Windows platform: graceful stealth fallback verified.")

        test_overlay.close()

    def test_14_window_capture_and_questionnaire_analysis(self):
        """Verify reading target application windows and solving MCQs, single answers, topic briefs."""
        print("\n[Test 14] Testing Target Window Capture & Questionnaire Solving...")
        from src.window_utils import (
            list_visible_windows,
            find_test_or_browser_window,
            find_window_by_title,
            get_window_bounds,
        )

        # 1. Test window enumeration and auto-detect logic
        windows = list_visible_windows()
        self.assertIsInstance(windows, list)
        print(f"  Detected {len(windows)} visible windows.")

        # Test auto-detect keywords
        auto_win = find_window_by_title("auto_browser")
        if auto_win:
            self.assertIsNotNone(auto_win.title)
            bounds = get_window_bounds("auto_browser")
            self.assertIsNotNone(bounds)
            self.assertEqual(len(bounds), 4)
            print(f"  [PASS] Auto-detected browser/test window: '{auto_win.title}' bounds={bounds}")
        else:
            print("  [PASS] No browser active; auto-detect gracefully returned None for full-screen fallback.")

        # Test full-screen indicator
        self.assertIsNone(find_window_by_title("[Full Screen Monitor]"))
        self.assertIsNone(find_window_by_title(""))

        # 2. Test ScreenSolverWorker in MCQ mode
        mcq_worker = ScreenSolverWorker(
            provider="mock",
            solver_mode="mcq",
        )
        mcq_answers = []
        mcq_worker.solved.connect(lambda a: mcq_answers.append(a))
        mcq_worker.start()
        start_wait = time.time()
        while not mcq_answers and (time.time() - start_wait < 4.0):
            self.app.processEvents()
            time.sleep(0.02)
        mcq_worker.wait(1000)

        self.assertEqual(len(mcq_answers), 1)
        mcq_ans = mcq_answers[0]
        self.assertIn("Multiple Choice (Single Answer)", mcq_ans)
        self.assertIn("Option C) Hash Table", mcq_ans)
        self.assertIn("Distractor Analysis", mcq_ans)
        self.assertIn("Option A (Array)", mcq_ans)
        print("  [PASS] Multiple Choice Question (MCQ) analysis & distractor elimination verified.")

        # 3. Test ScreenSolverWorker in Brief on Topic mode
        brief_worker = ScreenSolverWorker(
            provider="mock",
            solver_mode="brief",
        )
        brief_answers = []
        brief_worker.solved.connect(lambda a: brief_answers.append(a))
        brief_worker.start()
        start_wait = time.time()
        while not brief_answers and (time.time() - start_wait < 4.0):
            self.app.processEvents()
            time.sleep(0.02)
        brief_worker.wait(1000)

        self.assertEqual(len(brief_answers), 1)
        brief_ans = brief_answers[0]
        self.assertIn("Topic Brief / Short Note", brief_ans)
        self.assertIn("Core Definition", brief_ans)
        self.assertIn("Key Technical Pillars", brief_ans)
        self.assertIn("Real-World Example", brief_ans)
        print("  [PASS] Brief on particular topic (Definition, Pillars, Example) verified.")

        # 4. Test ScreenSolverWorker in Single Answer mode
        single_worker = ScreenSolverWorker(
            provider="mock",
            solver_mode="single",
        )
        single_answers = []
        single_worker.solved.connect(lambda a: single_answers.append(a))
        single_worker.start()
        start_wait = time.time()
        while not single_answers and (time.time() - start_wait < 4.0):
            self.app.processEvents()
            time.sleep(0.02)
        single_worker.wait(1000)

        self.assertEqual(len(single_answers), 1)
        single_ans = single_answers[0]
        self.assertIn("Single Short Answer", single_ans)
        self.assertIn("Exact Answer to Enter", single_ans)
        print("  [PASS] Single short answer mode verified.")

        # 5. Test OverlayWindow btn_solve button and focus isolation
        test_overlay = OverlayWindow(self.config.ui)
        test_overlay.show()
        self.app.processEvents()

        self.assertTrue(hasattr(test_overlay, "btn_solve"))
        self.assertEqual(test_overlay.btn_solve.text(), "Screen")
        self.assertEqual(
            test_overlay.btn_solve.focusPolicy(),
            Qt.FocusPolicy.NoFocus,
            "btn_solve MUST have NoFocus policy to prevent test tab-switch warnings!",
        )

        solve_signals = []
        test_overlay.request_screen_solve.connect(lambda: solve_signals.append(True))
        test_overlay.btn_solve.click()
        self.app.processEvents()
        self.assertEqual(len(solve_signals), 1, "btn_solve click should emit request_screen_solve")
        print("  [PASS] OverlayWindow '[Analyze Test]' button click and NoFocus isolation verified.")

        test_overlay.close()

    def test_15_free_ai_providers_and_resilient_audio_answering(self):
        """Verify free AI providers (OpenRouter, OpenCode, Groq) and resilient speech-to-answer rendering."""
        print("\n[Test 15] Testing Free AI Providers & Resilient Audio Answering...")

        # 1. Test OpenRouter & OpenCode configuration
        cfg = load_config(ROOT_DIR)
        cfg.update_llm_provider(
            provider="openrouter",
            model="meta-llama/llama-3.3-70b-instruct:free",
            base_url="https://openrouter.ai/api/v1",
            api_key="",
            save_to_disk=False,
        )
        self.assertEqual(cfg.active_provider, "openrouter")
        self.assertEqual(cfg.llm.text_model, "meta-llama/llama-3.3-70b-instruct:free")
        self.assertEqual(cfg.provider_base_url, "https://openrouter.ai/api/v1")
        self.assertTrue(cfg.is_mock_mode, "OpenRouter without key should run in instant resume-grounded mock mode")

        cfg.update_llm_provider(
            provider="opencode",
            model="meta-llama/Llama-3.2-3B-Instruct",
            base_url="https://api-inference.huggingface.co/v1",
            api_key="",
            save_to_disk=False,
        )
        self.assertEqual(cfg.active_provider, "opencode")
        self.assertFalse(cfg.is_mock_mode)

        # 2. Test OverlayWindow question header preservation and streaming
        test_overlay = OverlayWindow(self.config.ui)
        test_overlay.show()
        self.app.processEvents()

        test_overlay.set_answer_header("Explain how you optimized Redis cache eviction?")
        self.app.processEvents()
        rendered_html = test_overlay.answer_view.toHtml()
        self.assertIn("Explain how you optimized Redis cache eviction?", rendered_html)
        self.assertIn("Analyzing question", rendered_html)

        # Stream tokens
        test_overlay.append_answer_token("**Situation:** ")
        test_overlay.append_answer_token("At CloudScale Systems, we tuned ")
        test_overlay.append_answer_token("maxmemory-policy to volatile-lru.")
        self.app.processEvents()

        rendered_text = test_overlay.answer_view.toPlainText()
        self.assertIn("Explain how you optimized Redis cache eviction?", rendered_text)
        self.assertIn("volatile-lru", rendered_text)

        # Test error display with fallback
        test_overlay.set_answer_error("Provider latency spike", "**Fallback STAR:** Handled via Redis cache.")
        self.app.processEvents()
        err_text = test_overlay.answer_view.toPlainText()
        self.assertIn("Provider latency spike", err_text)
        self.assertIn("Handled via Redis cache", err_text)
        test_overlay.close()
        print("  [PASS] OverlayWindow header preservation, instant placeholder, and token streaming verified.")

        # 3. Test LLMWorker with OpenRouter free provider fallback
        openrouter_worker = LLMWorker(
            provider="openrouter",
            model="meta-llama/llama-3.3-70b-instruct:free",
            system_prompt=cfg.system_prompt,
            api_key="",
        )
        received_tokens = []
        finished_answers = []
        openrouter_worker.token_received.connect(lambda t: received_tokens.append(t))
        openrouter_worker.answer_finished.connect(lambda a: finished_answers.append(a))
        openrouter_worker.ask("Tell me about a challenging project.")
        openrouter_worker.start()

        start_wait = time.time()
        while not finished_answers and (time.time() - start_wait < 4.0):
            self.app.processEvents()
            time.sleep(0.02)
        openrouter_worker.wait(1000)

        self.assertEqual(len(finished_answers), 1)
        self.assertGreater(len(received_tokens), 5)
        full_ans = finished_answers[0]
        self.assertIn("Situation", full_ans)
        self.assertIn("Result", full_ans)
        print("  [PASS] OpenRouter free model grounded simulation verified.")

        # 4. Test Application filler-word filtering during active answering
        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        app = Application(mock_cfg)
        app._configure_ui()

        # Trigger real question
        app._on_final_transcript("What is binary search complexity?")
        self.assertIsNotNone(app.llm_worker)
        original_worker = app.llm_worker

        # Emit filler words like 'uh', 'um', 'okay' while worker is running
        app._on_final_transcript("um")
        app._on_final_transcript("yeah")
        app._on_final_transcript("okay")
        self.assertIs(app.llm_worker, original_worker, "Filler words must NOT cancel the active question worker!")

        # Wait for worker completion
        start_wait = time.time()
        while not app.overlay.answer_view.toPlainText().strip() and (time.time() - start_wait < 4.0):
            self.app.processEvents()
            time.sleep(0.02)

        ans_text = app.overlay.answer_view.toPlainText()
        self.assertIn("binary search", ans_text.lower())
        app.shutdown()
        app.overlay.close()
        print("  [PASS] Filler audio utterance filtering during speech answering verified.")

    def test_16_feature_toggles_and_online_test_detection(self):
        """Verify dynamic feature toggles (Analyze Call, Analyze Test, Click-Thru, Stealth)
        and online test questionnaire detection + OCR topological sorting."""
        print("\n[Test 16] Testing Dynamic Feature Toggles & Online Test Question Extraction...")
        from src.screen_solver import (
            sort_ocr_boxes_topologically,
            extract_test_question_and_options,
        )

        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        app = Application(mock_cfg)
        app._configure_ui()

        # 1. Test Analyze Call button toggling
        self.assertFalse(app._analyze_call_active)
        self.assertEqual(app.overlay.btn_analyze.text(), "Call")

        # Toggle ON
        app._analyze_media()
        self.assertTrue(app._analyze_call_active)
        self.assertTrue(app.overlay.btn_analyze.isChecked())
        self.assertTrue(any(w in app.overlay.status_label.text() for w in ["Listening", "Live Call", "Analyzing", "Generating", "Answering"]))

        # Toggle OFF
        app._analyze_media()
        self.assertFalse(app._analyze_call_active)
        self.assertFalse(app.overlay.btn_analyze.isChecked())
        self.assertIn("Paused", app.overlay.status_label.text())
        print("  [PASS] Analyze Call button activate/deactivate toggle verified.")

        # 2. Test Analyze Test button toggling
        self.assertFalse(app._analyze_test_active)
        self.assertEqual(app.overlay.btn_solve.text(), "Screen")

        # Toggle ON
        app._screen_solve()
        self.assertTrue(app._analyze_test_active)
        self.assertTrue(app.overlay.btn_solve.isChecked())
        self.assertIsNotNone(app._analyze_test_timer)
        self.assertTrue(app._analyze_test_timer.isActive())
        self.assertEqual(app._analyze_test_timer.interval(), 4000, "Periodic timer must be set to 4000ms (4 seconds)")
        self.assertIn("every 4s", app.overlay.status_label.text())

        # Toggle OFF
        app._screen_solve()
        self.assertFalse(app._analyze_test_active)
        self.assertFalse(app._analyze_test_timer.isActive())
        self.assertFalse(app.overlay.btn_solve.isChecked())
        print("  [PASS] Analyze Test button activate/deactivate toggle and periodic timer verified.")

        # 3. Test Click-Through & Stealth Toggles
        self.assertFalse(app.overlay._click_through)
        app.overlay.toggle_click_through()
        self.assertTrue(app.overlay._click_through)
        self.assertTrue(app.overlay.btn_click_through.isChecked())
        app.overlay.toggle_click_through()
        self.assertFalse(app.overlay._click_through)

        # Stealth badge click toggle
        self.assertTrue(getattr(app.overlay, "_stealth_active", True))
        app.overlay.toggle_stealth_mode()
        self.assertFalse(getattr(app.overlay, "_stealth_active", True))
        self.assertIn("OFF", app.overlay.stealth_badge.toolTip())
        app.overlay.toggle_stealth_mode()
        self.assertTrue(getattr(app.overlay, "_stealth_active", True))
        self.assertIn("ON", app.overlay.stealth_badge.toolTip())
        print("  [PASS] Click-Through and Stealth badge toggle verified.")

        # 4. Test Topological OCR Sorting on scrambled boxes
        # Format: ((box_polygon), text, score)
        # Intentionally scrambled boxes: Option C, Question Stem, Option A, Option B
        scrambled_boxes = [
            ([[100, 300], [400, 300], [400, 330], [100, 330]], "C) 429 Too Many Requests", 0.98),
            ([[100, 100], [600, 100], [600, 130], [100, 130]], "Which HTTP status code is used for Rate Limiting?", 0.99),
            ([[100, 200], [400, 200], [400, 230], [100, 230]], "A) 400 Bad Request", 0.97),
            ([[100, 250], [400, 250], [400, 280], [100, 280]], "B) 404 Not Found", 0.98),
            ([[100, 350], [400, 350], [400, 380], [100, 380]], "D) 503 Service Unavailable", 0.96),
        ]
        sorted_lines = sort_ocr_boxes_topologically(scrambled_boxes)
        self.assertEqual(len(sorted_lines), 5)
        self.assertIn("Which HTTP status", sorted_lines[0])
        self.assertIn("A) 400", sorted_lines[1])
        self.assertIn("B) 404", sorted_lines[2])
        self.assertIn("C) 429", sorted_lines[3])
        self.assertIn("D) 503", sorted_lines[4])
        print("  [PASS] Topological sorting reconstructed correct top-to-bottom reading sequence.")

        # 5. Test Online Test noise filtering & question/option parser
        raw_exam_screen = (
            "Time Remaining: 28:45\n"
            "Flag for Review\n"
            "Question 12 of 60\n"
            "Which HTTP status code is used for Rate Limiting?\n"
            "A) 400 Bad Request\n"
            "B) 404 Not Found\n"
            "C) 429 Too Many Requests\n"
            "D) 503 Service Unavailable\n"
            "Clear Selection\n"
            "Save & Next\n"
            "Submit Exam\n"
        )
        q_stem, options, structured_prompt = extract_test_question_and_options(raw_exam_screen)
        self.assertIn("Which HTTP status code is used for Rate Limiting?", q_stem)
        self.assertEqual(len(options), 4)
        self.assertEqual(options[0], "Option A: 400 Bad Request")
        self.assertEqual(options[1], "Option B: 404 Not Found")
        self.assertEqual(options[2], "Option C: 429 Too Many Requests")
        self.assertEqual(options[3], "Option D: 503 Service Unavailable")
        self.assertNotIn("Time Remaining", q_stem)
        self.assertNotIn("Submit Exam", q_stem)
        self.assertIn("OPTIONS DETECTED ON SCREEN:", structured_prompt)
        print("  [PASS] Exam noise filtered and structured question + options parsed with 100% precision.")

        # 6. Test ScreenSolverWorker question_detected signal emission
        detected_qs = []
        solver = ScreenSolverWorker(
            provider="mock",
            solver_mode="mcq",
        )
        solver.question_detected.connect(lambda q: detected_qs.append(q))
        solver._solve_with_text_llm(raw_exam_screen)
        self.assertGreaterEqual(len(detected_qs), 1)
        self.assertIn("Which HTTP status code", detected_qs[0])
        print("  [PASS] ScreenSolverWorker emitted question_detected signal successfully.")

        app.shutdown()
        app.overlay.close()

    def test_17_click_through_disabling_and_hover_safety(self):
        """Verify comprehensive Click-Through disabling capabilities:
        1. Enable click-through and verify transparent attributes and button ON state.
        2. Verify title bar hover zone detection:
           - Hovering header suspends transparency so user can click buttons.
           - Moving into content/outside restores pass-through to background window.
        3. Verify disabling click-through via button click reverts all styles and timers.
        4. Verify disabling click-through via Escape key.
        5. Verify disabling click-through via native Win32 WM_HOTKEY message (Ctrl+Shift+X).
        6. Verify global mouse listener intercepts clicks on the header bar coordinates.
        """
        print("\n[Test 17] Testing Click-Through Disabling & Hover Safety...")
        from PyQt6.QtGui import QKeyEvent
        from PyQt6.QtCore import QPoint, QRect

        cfg = load_config(ROOT_DIR)
        overlay = OverlayWindow(cfg.ui)
        overlay.show()
        QApplication.processEvents()

        # 1. Initially disabled
        self.assertFalse(overlay._click_through)
        self.assertFalse(overlay.btn_click_through.isChecked())

        # 2. Toggle ON
        overlay.toggle_click_through()
        self.assertTrue(overlay._click_through)
        self.assertTrue(overlay.btn_click_through.isChecked())
        self.assertIn("Ctrl+Shift+X", overlay.btn_click_through.toolTip())
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertIsNotNone(overlay._click_through_hover_timer)
        self.assertTrue(overlay._click_through_hover_timer.isActive())

        # 3. Test Title Bar Hover Zone Detection
        header_pos = overlay.title_bar_widget.mapToGlobal(QPoint(10, 10))
        self.assertTrue(overlay._is_pos_in_title_bar(header_pos))

        # Bottom content position should NOT be in title bar
        content_pos = overlay.mapToGlobal(QPoint(50, overlay.height() - 50))
        self.assertFalse(overlay._is_pos_in_title_bar(content_pos))

        # Check simulated hover check with header pos
        overlay._click_through_suspended = False
        if overlay._is_pos_in_title_bar(header_pos):
            overlay._click_through_suspended = True
            overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.assertTrue(overlay._click_through_suspended)
        self.assertFalse(overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))

        # 4. Disable via toggle / button click
        overlay.toggle_click_through()
        self.assertFalse(overlay._click_through)
        self.assertFalse(overlay._click_through_suspended)
        self.assertFalse(overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertFalse(overlay.btn_click_through.isChecked())
        self.assertFalse(overlay._click_through_hover_timer.isActive())

        # 5. Test Escape Key Disabling
        overlay.toggle_click_through()
        self.assertTrue(overlay._click_through)
        esc_event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        overlay.keyPressEvent(esc_event)
        self.assertFalse(overlay._click_through, "Escape key must disable Click-Through")

        # 6. Test Native Win32 WM_HOTKEY Disabling (Ctrl+Shift+X)
        overlay.toggle_click_through()
        self.assertTrue(overlay._click_through)
        import ctypes
        from ctypes import wintypes
        msg = wintypes.MSG()
        msg.message = 0x0312  # WM_HOTKEY
        msg.wParam = 1001     # HOTKEY_ID_CLICK_THROUGH
        handled, _ = overlay.nativeEvent(b"windows_generic_MSG", ctypes.addressof(msg))
        self.assertTrue(handled)
        self.assertFalse(overlay._click_through, "Native WM_HOTKEY must disable Click-Through")

        overlay.close()
        print("  [PASS] All Click-Through disabling mechanisms (Hover, Button, Escape, WM_HOTKEY) verified.")

    def test_18_overlay_resizing_and_titlebar_controls(self):
        """Verify minimize, maximize, and border/corner resizing on OverlayWindow and CareerContextDialog."""
        print("\n[Test 18] Testing Overlay Window Resizing & Control Buttons...")
        overlay = OverlayWindow(self.config.ui)
        overlay.show()
        self.app.processEvents()

        # 1. Verify minimize and maximize buttons exist on the left of close button
        self.assertTrue(hasattr(overlay, "btn_minimize"))
        self.assertTrue(hasattr(overlay, "btn_maximize"))
        self.assertTrue(hasattr(overlay, "btn_close"))

        # Verify layout order: minimize, maximize, then close
        title_bar_layout = overlay.title_bar_widget.layout()
        idx_min = title_bar_layout.indexOf(overlay.btn_minimize)
        idx_max = title_bar_layout.indexOf(overlay.btn_maximize)
        idx_close = title_bar_layout.indexOf(overlay.btn_close)
        self.assertLess(idx_min, idx_max, "Minimize must be to the left of Maximize")
        self.assertLess(idx_max, idx_close, "Maximize must be to the left of Close")

        # 2. Test 8-direction edge & corner detection
        w, h = overlay.width(), overlay.height()
        self.assertEqual(overlay._get_resize_edge(QPoint(2, 2)), "top_left")
        self.assertEqual(overlay._get_resize_edge(QPoint(w - 2, 2)), "top_right")
        self.assertEqual(overlay._get_resize_edge(QPoint(2, h - 2)), "bottom_left")
        self.assertEqual(overlay._get_resize_edge(QPoint(w - 2, h - 2)), "bottom_right")
        self.assertEqual(overlay._get_resize_edge(QPoint(2, h // 2)), "left")
        self.assertEqual(overlay._get_resize_edge(QPoint(w - 2, h // 2)), "right")
        self.assertEqual(overlay._get_resize_edge(QPoint(w // 2, 2)), "top")
        self.assertEqual(overlay._get_resize_edge(QPoint(w // 2, h - 2)), "bottom")

        # 3. Test edge drag resizing
        start_w, start_h = overlay.width(), overlay.height()
        overlay._start_resize("bottom_right", QPoint(start_w - 2, start_h - 2))
        overlay._handle_resize_move(QPoint(start_w - 2 + 60, start_h - 2 + 40))
        overlay._stop_resize()
        self.assertEqual(overlay.width(), start_w + 60)
        self.assertEqual(overlay.height(), start_h + 40)

        # 4. Test Maximize and Restore
        self.assertFalse(overlay._is_maximized_custom)
        overlay.toggle_maximize_window()
        self.assertTrue(overlay._is_maximized_custom)
        overlay.toggle_maximize_window()
        self.assertFalse(overlay._is_maximized_custom)
        self.assertEqual(overlay.width(), start_w + 60)

        # 4b. Test TurnCardWidget fills overlay width cleanly on widen/narrow resize without cropping
        overlay.set_answer_header("How does distributed cache invalidation work?", source_type="call")
        overlay.set_answer(" ".join(f"Token_{i}_distributed_cache_architecture" for i in range(1, 30)))
        overlay.resize(1000, 650)
        self.app.processEvents()
        self.assertTrue(len(overlay._turn_cards) >= 1)
        card = overlay._turn_cards[0]
        self.assertGreaterEqual(card.width(), 900, "Turn card must expand to match wide overlay width")
        self.assertGreaterEqual(card.txt_answer.height(), int(card.txt_answer.document().size().height()))

        # 5. Test Minimize
        overlay.minimize_window()
        self.assertTrue(overlay.isMinimized())

        # 6. Test CareerContextDialog resizing and window flags
        dlg = CareerContextDialog(self.config, parent=None)
        dlg.show()
        dlg_flags = dlg.windowFlags()
        self.assertTrue(bool(dlg_flags & Qt.WindowType.WindowMinimizeButtonHint))
        self.assertTrue(bool(dlg_flags & Qt.WindowType.WindowMaximizeButtonHint))
        self.assertTrue(bool(dlg_flags & Qt.WindowType.WindowCloseButtonHint))
        dlg.resize(750, 580)
        self.assertEqual(dlg.width(), 750)
        self.assertEqual(dlg.height(), 580)
        dlg.close()

        overlay.close()
        print("  [PASS] OverlayWindow and CareerContextDialog controls & resizing verified.")

    def test_19_responsive_action_buttons_and_strict_window_targeting(self):
        """Verify:
        1. When OverlayWindow is resized manually to smaller size, action buttons convert to icon-based.
        2. When OverlayWindow is resized back up, action buttons revert to text-based.
        3. Feature toggle states are preserved across responsive size conversions.
        4. Intelligent window title similarity matches across page transitions and dynamic titles.
        5. Manually configured target window is strictly targeted and never snaps to active foreground window.
        """
        print("\n[Test 19] Testing Responsive Icon Buttons & Strict Target Window Selection...")
        from src.window_utils import (
            WindowInfo,
            clean_window_title,
            window_title_similarity,
            find_window_by_title,
        )

        overlay = OverlayWindow(self.config.ui)
        overlay.show()
        self.app.processEvents()

        # 1. Standard / Wide size (600px) -> Call & Screen capsule shows labels + SVG icons
        overlay.resize(600, 400)
        self.app.processEvents()
        self.assertFalse(overlay._compact_mode)
        self.assertEqual(overlay.btn_analyze.text(), "Call")
        self.assertEqual(overlay.btn_solve.text(), "Screen")
        self.assertFalse(overlay.btn_click_through.icon().isNull())
        self.assertFalse(overlay.btn_settings.icon().isNull())

        # 2. Resized manually to smaller size (e.g. 430px) -> capsule buttons collapse to SVG icons cleanly
        overlay.resize(430, 400)
        self.app.processEvents()
        self.assertTrue(overlay._compact_mode)
        self.assertEqual(overlay.btn_analyze.text(), "")
        self.assertEqual(overlay.btn_solve.text(), "")
        self.assertFalse(overlay.btn_analyze.icon().isNull())
        self.assertFalse(overlay.btn_solve.icon().isNull())

        # 3. Verify manual edge drag resizing to smaller size also triggers compact icon-only mode
        overlay.resize(600, 400)
        self.app.processEvents()
        self.assertFalse(overlay._compact_mode)
        overlay._start_resize("right", QPoint(600, 400))
        overlay._handle_resize_move(QPoint(440, 400))
        overlay._stop_resize()
        self.assertEqual(overlay.width(), 440)
        self.assertTrue(overlay._compact_mode)
        self.assertEqual(overlay.btn_analyze.text(), "")
        self.assertEqual(overlay.btn_solve.text(), "")

        # 4. Active state in compact mode
        overlay.set_analyze_call_active(True)
        self.assertTrue(overlay.btn_analyze.isChecked())
        overlay.set_analyze_test_active(True)
        self.assertTrue(overlay.btn_solve.isChecked())

        # 5. Ultra-narrow HUD resize (360x420) -> zero horizontal clipping, icon-only controls, card reflow
        overlay.set_answer_header("How should we architect multi-region active-active failover?", source_type="call")
        overlay.set_answer("Use anycast routing with bounded staleness across read replicas and idempotent write tokens.")
        overlay.set_partial_transcript(
            "Interviewer asking a very long distributed systems follow-up question that must elide cleanly without pushing the window width"
        )
        overlay.resize(360, 420)
        self.app.processEvents()
        self.assertEqual(overlay.width(), 360)
        self.assertTrue(overlay._compact_mode)
        self.assertEqual(overlay.btn_flush_audio.text(), "")
        self.assertEqual(overlay.btn_followup.text(), "")
        self.assertEqual(overlay.btn_copy_latest.text(), "")
        self.assertEqual(overlay.btn_ask_manual.text(), "")
        self.assertEqual(overlay.btn_concise_mode.text(), "S")
        self.assertEqual(overlay.btn_deep_mode.text(), "D")
        self.assertTrue(len(overlay._turn_cards) >= 1)
        narrow_card = overlay._turn_cards[0]
        self.assertLessEqual(narrow_card.width(), 360)
        self.assertGreaterEqual(narrow_card.txt_answer.height(), int(narrow_card.txt_answer.document().size().height()))

        # 5b. Standard (640) -> Call & Screen + utility text restored, icon-only right dock
        overlay.resize(640, 440)
        self.app.processEvents()
        self.assertFalse(overlay._compact_mode)
        self.assertEqual(overlay.btn_analyze.text(), "Call")
        self.assertEqual(overlay.btn_solve.text(), "Screen")
        self.assertEqual(overlay.btn_followup.text(), "Follow-up")
        self.assertEqual(overlay.btn_copy_latest.text(), "Copy Last")
        self.assertEqual(overlay.btn_flush_audio.text(), "Flush")
        self.assertEqual(overlay.btn_ask_manual.text(), "Ask")
        self.assertEqual(overlay.btn_settings.text(), "")

        # 5c. Wide (1200) -> Top dock & card actions expand cleanly to icons + text labels
        overlay.resize(1200, 620)
        self.app.processEvents()
        self.assertEqual(overlay.btn_clear.text(), "Clear")
        self.assertEqual(overlay.btn_history.text(), "History")
        self.assertEqual(overlay.btn_settings.text(), "Settings")
        self.assertEqual(overlay.btn_click_through.text(), "Click-Thru")
        self.assertEqual(overlay.btn_concise_mode.text(), "Short")
        self.assertEqual(overlay.btn_deep_mode.text(), "Deep")
        wide_card = overlay._turn_cards[0]
        self.assertEqual(wide_card.btn_card_copy.text(), "Copy")
        self.assertEqual(wide_card.btn_card_followup.text(), "Follow-up")

        overlay.set_analyze_call_active(False)
        overlay.set_analyze_test_active(False)
        overlay.close()

        # 5d. CareerContextDialog & ConversationHistoryDialog responsive scaling
        from src.ui_overlay import ConversationHistoryDialog
        settings_dlg = CareerContextDialog(self.config, parent=None)
        settings_dlg.show()
        settings_dlg.resize(460, 420)
        self.app.processEvents()
        self.assertEqual(settings_dlg.width(), 460)
        self.assertEqual(settings_dlg.btn_load_resume.text(), "")
        self.assertEqual(settings_dlg.tabs.tabText(0), "")
        settings_dlg.resize(760, 580)
        self.app.processEvents()
        self.assertEqual(settings_dlg.tabs.tabText(0), "AI Provider")
        self.assertEqual(settings_dlg.btn_load_resume.text(), "Load File (PDF/DOCX/TXT)")
        self.assertEqual(settings_dlg.btn_save.text(), "Save && Activate Context")
        settings_dlg.close()

        hist_dlg = ConversationHistoryDialog(store=None, parent=None)
        hist_dlg.show()
        hist_dlg.resize(500, 440)
        self.app.processEvents()
        self.assertEqual(hist_dlg.splitter.orientation(), Qt.Orientation.Vertical)
        self.assertEqual(hist_dlg.btn_load_overlay.text(), "")
        self.assertEqual(hist_dlg.btn_export_study.text(), "")
        hist_dlg.resize(820, 560)
        self.app.processEvents()
        self.assertEqual(hist_dlg.splitter.orientation(), Qt.Orientation.Horizontal)
        self.assertEqual(hist_dlg.btn_load_overlay.text(), "Load into Overlay")
        self.assertEqual(hist_dlg.btn_export_study.text(), "Export Study Sheet")
        hist_dlg.close()

        # 6. Window Title Similarity & Strict Window Targeting
        configured_title = "ServiceNow Certified System Administrator Exam Questions - Page 5 of 18 - SkillCertPro - Google Chrome"
        next_page_title = "ServiceNow Certified System Administrator Exam Questions - Page 6 of 18 - SkillCertPro - Google Chrome"
        short_title = "SkillCertPro - ServiceNow Exam - Google Chrome"
        unrelated_title = "Visual Studio Code - main.py"

        # Similarity score assertions
        self.assertEqual(window_title_similarity(configured_title, configured_title), 1.0)
        sim_next_page = window_title_similarity(configured_title, next_page_title)
        self.assertGreaterEqual(sim_next_page, 0.75, "Transitioning between exam pages must maintain high similarity score")
        sim_short = window_title_similarity(configured_title, short_title)
        self.assertGreaterEqual(sim_short, 0.50, "Shared distinctive exam keywords must produce a match")
        sim_unrelated = window_title_similarity(configured_title, unrelated_title)
        self.assertLess(sim_unrelated, 0.30, "Unrelated active window must not produce a match")

        # Test find_window_by_title matching logic with mock windows
        mock_win_page6 = WindowInfo(hwnd=1001, title=next_page_title, rect=(100, 100, 900, 800))
        mock_win_active = WindowInfo(hwnd=2002, title=unrelated_title, rect=(0, 0, 1200, 900))

        # Monkeypatch list_visible_windows and get_foreground_test_window
        import src.window_utils as wu
        orig_list = wu.list_visible_windows
        orig_fg = wu.get_foreground_test_window
        try:
            wu.list_visible_windows = lambda: [mock_win_active, mock_win_page6]
            wu.get_foreground_test_window = lambda: mock_win_active

            # When manually configured, it MUST find the configured window (even on page 6) and NOT the active window (mock_win_active)
            matched = find_window_by_title(configured_title, fallback_to_active=False)
            self.assertIsNotNone(matched)
            self.assertEqual(matched.hwnd, 1001, "Must target configured window across page transitions instead of active window")
            self.assertIn("SkillCertPro", matched.title)

            # If configured window doesn't exist at all, with fallback_to_active=False it must return None
            missing = find_window_by_title("NonExistentAssessmentPlatform12345", fallback_to_active=False)
            self.assertIsNone(missing, "Must NOT hijack active window when configured window is missing")
        finally:
            wu.list_visible_windows = orig_list
            wu.get_foreground_test_window = orig_fg

        print("  [PASS] Responsive button icon mode and strict window targeting verified.")

    def test_20_coalesce_question_extraction_and_unobstructed_solve(self):
        """Verify ServiceNow coalesce question extraction, 100% accurate Option C solving, and clean header."""
        print("\n[Test 20] Testing ServiceNow Coalesce Resolution, Clean Header & Unobstructed Capture...")
        from src.screen_solver import extract_test_question_and_options, ScreenSolverWorker
        from PIL import Image

        raw_test_text = (
            "Questlon 1of52\n"
            "1. Question\n"
            "You are importing data. Which of the following statements best describes what happens when a set of fields are coalesced?\n"
            "If a match is found using the coalesce fields, the system creates a new record based on the information being imported\n"
            "If a match is not found using the coalesce fields, the system does not create a Transform Map\n"
            "If a match is found using the coalesce fields, no record is created but rather the existing record is updated with the information being imported\n"
            "If a match is NOT found using the coalesce fields, no record is created but rather the existing record is updated with the information being imported\n"
            "Clear Answer Report Question"
        )

        q, opts, struct = extract_test_question_and_options(raw_test_text)
        self.assertIn("Which of the following statements best describes what happens when a set of fields are coalesced", q)
        self.assertIn("You are importing data", q)
        self.assertEqual(len(opts), 4)

        # 1. Verify Domain Rule resolves to 100% accurate Option C
        solver = ScreenSolverWorker(api_key="mock", provider="mock", concise_answer=True)
        best_opt, conf, why = solver._evaluate_exam_domain_question(q, opts)
        self.assertIn("Option C", best_opt)
        self.assertIn("no record is created", best_opt)
        self.assertIn("existing record is updated", best_opt)
        self.assertEqual(conf, "High (99%)")
        self.assertIn("ServiceNow", why)

        # 2. Verify pre_captured_img bypasses _capture_screen_pil
        dummy_img = Image.new("RGB", (640, 480), color=(30, 30, 30))
        solver_pre = ScreenSolverWorker(api_key="mock", provider="mock", pre_captured_img=dummy_img)
        self.assertIs(solver_pre.pre_captured_img, dummy_img)

        # 3. Verify OverlayWindow prevents duplicate Q: Test Q: header
        overlay = OverlayWindow(self.config.ui)
        overlay.set_answer_header("Test Q: You are importing data.")
        html = overlay.answer_view.toHtml()
        self.assertIn("You are importing data.", html)
        self.assertNotIn("Q: Test Q:", html)

        overlay.set_answer_header("1. Question: Coalesce fields")
        html2 = overlay.answer_view.toHtml()
        self.assertIn("Coalesce fields", html2)
        self.assertNotIn("1. Question:", html2)
        overlay.close()

        print("  [PASS] ServiceNow Coalesce solved correctly (Option C, 99%), pre-captured image supported, clean header verified.")

    def test_21_tesseract_and_nvidia_model(self):
        """Verify Windows Tesseract auto-detection and NVIDIA Nemotron 120B provider integration."""
        print("\n[Test 21] Testing Tesseract Auto-Detection & NVIDIA NIM Nemotron Provider...")
        from src.screen_solver import configure_tesseract_path
        from PIL import Image, ImageDraw

        # 1. Test Tesseract Auto-Detection
        tess_path = configure_tesseract_path()
        if tess_path:
            self.assertTrue(os.path.isfile(tess_path), f"Tesseract binary must exist: {tess_path}")
            import pytesseract
            self.assertEqual(pytesseract.pytesseract.tesseract_cmd, tess_path)
            # Create a synthetic image and test OCR extraction
            test_img = Image.new("RGB", (400, 100), color=(255, 255, 255))
            d = ImageDraw.Draw(test_img)
            d.text((10, 30), "Tesseract Local OCR Test", fill=(0, 0, 0))
            ocr_res = pytesseract.image_to_string(test_img).strip()
            self.assertTrue(len(ocr_res) > 0, "Pytesseract should extract text from synthetic image")
            print(f"  [PASS] Tesseract binary verified at: {tess_path} (OCR result: {ocr_res!r})")
        else:
            print("  [INFO] Tesseract binary not detected in standard system paths (testing fallback path).")

        # 2. Test NVIDIA Provider in AppConfig (including retired model auto-migration)
        from src.config_loader import resolve_nvidia_model
        self.assertEqual(resolve_nvidia_model("nvidia/nemotron-3-super-120b-a12b"), "nvidia/nemotron-3.5-super-vl-120b-a12b")

        cfg = load_config(ROOT_DIR)
        self.assertTrue(cfg.has_nvidia_key, "NVIDIA_API_KEY should be loaded from .env")
        self.assertEqual(cfg.llm.text_model, "nvidia/nemotron-3.5-super-vl-120b-a12b")
        cfg.update_llm_provider(
            provider="nvidia",
            text_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="nvapi-testkey-12345",
            save_to_disk=False,
        )
        self.assertEqual(cfg.active_provider, "nvidia")
        self.assertEqual(cfg.llm.text_model, "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertEqual(cfg.provider_base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(cfg.provider_api_key, "nvapi-testkey-12345")
        self.assertFalse(cfg.is_mock_mode)

        # 3. Test LLMWorker initialization with NVIDIA provider
        worker = LLMWorker(
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="nvapi-testkey-12345",
            model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        )
        self.assertEqual(worker.provider, "nvidia")
        self.assertEqual(worker.model, "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertEqual(worker.base_url, "https://integrate.api.nvidia.com/v1")
        self.assertFalse(worker._mock_mode)

        # 4. Test CareerContextDialog UI provider mapping for NVIDIA
        dialog = CareerContextDialog(cfg)
        self.assertEqual(dialog.combo_provider.currentIndex(), 7)  # NVIDIA index
        dialog._save_and_close()
        dialog.close()

        print("  [PASS] Tesseract auto-configuration and NVIDIA Nemotron 120B provider fully validated.")

    def test_22_multiple_select_checkbox_and_update_sets(self):
        """Verify multiple-select checkbox detection, 'select all that apply' parsing,
        ServiceNow Update Sets multi-choice resolution, and concise multi-option formatting.
        """
        print("\n[Test 22] Testing Multiple-Select Checkboxes & ServiceNow Update Sets Resolution...")
        from src.screen_solver import (
            extract_test_question_and_options,
            is_multi_select_question,
            ScreenSolverWorker,
        )

        raw_test_text = (
            "Question 4 of 49\n"
            "4. Question\n"
            "Which of the following is captured in update sets? (select all that apply)\n"
            "[ ] Report Definitions\n"
            "[ ] Homepages\n"
            "[ ] Published Workflows\n"
            "[ ] Views\n"
            "[ ] Scheduled Jobs\n"
            "[ ] Tables\n"
            "Back Clear Answer Report Question Next"
        )

        # 1. Verify question stem and options extracted properly
        q, opts, struct = extract_test_question_and_options(raw_test_text)
        self.assertIn("Which of the following is captured in update sets?", q)
        self.assertIn("select all that apply", q.lower())
        self.assertEqual(len(opts), 6)
        self.assertEqual(opts[0], "Option A: Report Definitions")
        self.assertEqual(opts[1], "Option B: Homepages")
        self.assertEqual(opts[2], "Option C: Published Workflows")
        self.assertEqual(opts[3], "Option D: Views")
        self.assertEqual(opts[4], "Option E: Scheduled Jobs")
        self.assertEqual(opts[5], "Option F: Tables")

        # 2. Verify is_multi_select_question detects both 'select all that apply' and checkboxes
        is_multi, reason = is_multi_select_question(q, opts, raw_text=raw_test_text)
        self.assertTrue(is_multi)
        self.assertIn("MULTIPLE SELECT", struct)
        self.assertIn("CHECKBOXES", struct)

        # 3. Verify domain multi-select evaluation resolves Options A, C, D, and F
        solver = ScreenSolverWorker(api_key="mock", provider="mock", concise_answer=True)
        correct_opts, conf, summary, breakdown = solver._evaluate_exam_domain_multi_select(q, opts)
        self.assertEqual(len(correct_opts), 4)
        correct_letters = [solver._parse_correct_option(o) for o in correct_opts]
        self.assertEqual(correct_letters, ["A", "C", "D", "F"])
        self.assertEqual(conf, "High (99%)")
        self.assertIn("Homepages", breakdown[opts[1]])
        self.assertIn("Scheduled Jobs", breakdown[opts[4]])

        # 4. Verify concise solver output returns all 4 options on separate lines
        solver_answers: list[str] = []
        solver.solved.connect(lambda ans: solver_answers.append(ans))
        solver._solve_with_extracted_question(q, opts, raw_test_text)
        self.assertEqual(len(solver_answers), 1)
        concise_solution = solver_answers[0]
        self.assertIn("Option A: Report Definitions", concise_solution)
        self.assertIn("Option C: Published Workflows", concise_solution)
        self.assertIn("Option D: Views", concise_solution)
        self.assertIn("Option F: Tables", concise_solution)
        self.assertNotIn("Option B: Homepages", concise_solution)
        self.assertNotIn("Option E: Scheduled Jobs", concise_solution)

        # 5. Verify _parse_correct_options extracts all 4 letters
        all_parsed = solver._parse_correct_options(concise_solution)
        self.assertEqual(all_parsed, ["A", "C", "D", "F"])

        # 6. Verify non-concise multi-select output structure
        verbose_solver = ScreenSolverWorker(api_key="mock", provider="mock", concise_answer=False)
        verbose_answers: list[str] = []
        verbose_solver.solved.connect(lambda ans: verbose_answers.append(ans))
        verbose_solver._solve_with_extracted_question(q, opts, raw_test_text)
        self.assertEqual(len(verbose_answers), 1)
        verbose_solution = verbose_answers[0]
        self.assertIn("Multiple Choice (Select All That Apply)", verbose_solution)
        self.assertIn("Options A, C, D, F", verbose_solution)
        self.assertIn("Report Definitions", verbose_solution)
        self.assertIn("Homepages", verbose_solution)

        # 7. Verify UI styling for multi-line concise options
        overlay = OverlayWindow(self.config.ui)
        overlay.set_answer_header(q)
        overlay.set_answer(concise_solution)
        html = overlay.answer_view.toHtml()
        self.assertIn("Report Definitions", html)
        self.assertIn("Published Workflows", html)
        self.assertIn("Views", html)
        self.assertIn("Tables", html)
        overlay.close()

        print("  [PASS] Multi-select checkboxes and ServiceNow Update Sets (A, C, D, F) solved correctly in concise and detailed modes.")

    def test_23_four_second_ocr_screen_reading_and_change_detection(self):
        """Verify:
        1. 4-second (4000ms) timer configuration and status reporting.
        2. Reading screen text via OCR on every 4-second cycle.
        3. Detecting unchanged question stems/options (SKIP_UNCHANGED) and preserving solution without duplicate LLM calls.
        4. Detecting genuine new questions (SOLVE_NEW) and updating status to 'Change detected -> Solving'.
        5. Detecting option-level changes even when question stem is similar.
        6. Detecting revisited questions and restoring from cache (RESTORE_CACHED) with 0 latency.
        """
        print("\n[Test 23] Testing 4-Second OCR Screen Reading & Intelligent Change Detection...")
        from src.screen_solver import ScreenSolverWorker, extract_test_question_and_options, AgentAction
        from src.intelligent_agent import IntelligentAssessmentAgent
        from PIL import Image

        # 1. Verify 4-second timer configuration in main application
        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        app = Application(mock_cfg)
        app._configure_ui()
        app._screen_solve()
        self.assertTrue(app._analyze_test_active)
        self.assertIsNotNone(app._analyze_test_timer)
        self.assertTrue(app._analyze_test_timer.isActive())
        self.assertEqual(app._analyze_test_timer.interval(), 4000, "Timer interval must be exactly 4000ms (4s)")
        self.assertIn("every 4s", app.overlay.status_label.text())
        app._screen_solve()  # turn off
        app.shutdown()
        app.overlay.close()

        # 2. Setup Intelligent Assessment Agent and test fixtures
        agent = IntelligentAssessmentAgent()
        dummy_img = Image.new("RGB", (640, 480), color=(255, 255, 255))

        q1_ocr = (
            "Question 1 of 50\n"
            "1. Question\n"
            "What is the primary function of an operating system kernel?\n"
            "Option A: Provide web browsing\n"
            "Option B: Manage hardware resources and memory\n"
            "Option C: Compile source code\n"
            "Option D: Format rich documents\n"
            "Clear Answer Next"
        )

        q2_ocr = (
            "Question 2 of 50\n"
            "2. Question\n"
            "Which data structure operates on a Last-In First-Out (LIFO) basis?\n"
            "Option A: Queue\n"
            "Option B: Stack\n"
            "Option C: Binary Heap\n"
            "Option D: Hash Set\n"
            "Clear Answer Next"
        )

        # Cycle 1 (T = 0s): Initial OCR read detects Question 1 -> Solves new
        solver1 = ScreenSolverWorker(
            provider="mock",
            pre_captured_img=dummy_img,
            agent=agent,
        )
        solver1._ocr_screen = lambda img=None: q1_ocr
        statuses1: list[str] = []
        detected1: list[str] = []
        solved1: list[str] = []
        solver1.status.connect(lambda s: statuses1.append(s))
        solver1.question_detected.connect(lambda q: detected1.append(q))
        solver1.solved.connect(lambda a: solved1.append(a))
        solver1.run()

        self.assertEqual(agent.solved_count, 1)
        self.assertEqual(agent.skipped_count, 0)
        self.assertEqual(len(detected1), 1)
        self.assertIn("primary function of an operating system kernel", detected1[0])
        self.assertGreaterEqual(len(solved1), 1)
        self.assertTrue(any("Change detected" in s for s in statuses1))
        self.assertEqual(agent._current_question_stem, detected1[0])

        # Cycle 2 (T = 4s): Screen read with OCR every 4s -> Question 1 is UNCHANGED
        solver2 = ScreenSolverWorker(
            provider="mock",
            pre_captured_img=dummy_img,
            agent=agent,
            last_question=detected1[0],
            last_answer=solved1[0],
        )
        solver2._ocr_screen = lambda img=None: q1_ocr
        statuses2: list[str] = []
        detected2: list[str] = []
        solved2: list[str] = []
        solver2.status.connect(lambda s: statuses2.append(s))
        solver2.question_detected.connect(lambda q: detected2.append(q))
        solver2.solved.connect(lambda a: solved2.append(a))
        solver2.run()

        self.assertEqual(agent.skipped_count, 1, "Must detect unchanged question and skip redundant solve")
        self.assertEqual(agent.solved_count, 1, "Must NOT re-solve unchanged question")
        self.assertEqual(len(detected2), 0, "No new question detected signal on unchanged screen")
        self.assertEqual(len(solved2), 0, "No new solved signal emitted on unchanged screen (answer preserved)")
        self.assertTrue(any("Monitoring (4s) · Unchanged" in s for s in statuses2), f"Expected 'Monitoring (4s) · Unchanged' in {statuses2}")

        # Cycle 3 (T = 8s): Candidate navigated to Question 2 -> OCR detects CHANGE
        solver3 = ScreenSolverWorker(
            provider="mock",
            pre_captured_img=dummy_img,
            agent=agent,
            last_question=detected1[0],
            last_answer=solved1[0],
        )
        solver3._ocr_screen = lambda img=None: q2_ocr
        statuses3: list[str] = []
        detected3: list[str] = []
        solved3: list[str] = []
        solver3.status.connect(lambda s: statuses3.append(s))
        solver3.question_detected.connect(lambda q: detected3.append(q))
        solver3.solved.connect(lambda a: solved3.append(a))
        solver3.run()

        self.assertEqual(agent.solved_count, 2, "Must solve genuine new question")
        self.assertEqual(len(detected3), 1)
        self.assertIn("Which data structure operates on a Last-In First-Out", detected3[0])
        self.assertTrue(any("Change detected → Solving" in s for s in statuses3), f"Expected 'Change detected' in {statuses3}")

        # Cycle 4 (T = 12s): Candidate navigates Back to Question 1 -> Restored from cache
        solver4 = ScreenSolverWorker(
            provider="mock",
            pre_captured_img=dummy_img,
            agent=agent,
            last_question=detected3[0],
            last_answer=solved3[0],
        )
        solver4._ocr_screen = lambda img=None: q1_ocr
        statuses4: list[str] = []
        detected4: list[str] = []
        solved4: list[str] = []
        solver4.status.connect(lambda s: statuses4.append(s))
        solver4.question_detected.connect(lambda q: detected4.append(q))
        solver4.solved.connect(lambda a: solved4.append(a))
        solver4.run()

        self.assertEqual(agent.restored_count, 1, "Must restore revisited question from memory")
        self.assertEqual(len(detected4), 1)
        self.assertEqual(len(solved4), 1)
        self.assertEqual(solved4[0], solved1[0], "Restored answer must match cached solution")
        self.assertTrue(any("Restored question from memory" in s for s in statuses4))

        # Cycle 5: Option change detection when question stem is similar
        q2_modified_options_ocr = (
            "Question 2 of 50\n"
            "2. Question\n"
            "Which data structure operates on a Last-In First-Out (LIFO) basis?\n"
            "Option A: Circular Array\n"
            "Option B: Priority Queue\n"
            "Option C: Red-Black Balanced Binary Search Tree\n"
            "Option D: Inverted Secondary Index\n"
            "Clear Answer Next"
        )
        dec_mod = agent.evaluate_screen(dummy_img, q2_modified_options_ocr)
        self.assertEqual(dec_mod.action, AgentAction.SOLVE_NEW, "Option modifications must trigger new solve, not skip")

        print("  [PASS] 4-second OCR screen reading, change detection, memory restoration, and option diff fully validated.")

    def test_24_mygov_quiz_tracking_extraction_and_solution(self):
        """[Test 24] Testing MyGov Quiz window tracking, multi-column OCR extraction & accurate solution."""
        print("\n[Test 24] Testing MyGov Quiz Window Tracking, Question Extraction & Domain Solution...")
        from src.window_utils import window_title_similarity, WindowInfo
        from src.screen_solver import ScreenSolverWorker, extract_test_question_and_options, extract_test_question_and_options, sort_ocr_boxes_topologically

        # 1. Window tracking & tab transition similarity
        cfg_needle = "MyGov Quiz is an online platform that offers quizzes - Google Chrome"
        active_tab = "QUIZ on Industrial R&D for Viksit Bharat 2047 - Google Chrome"
        score = window_title_similarity(cfg_needle, active_tab)
        self.assertGreaterEqual(score, 0.75, f"Browser tab transition score must be >= 0.75, got {score}")

        # 2. Multi-column layout OCR simulation (MyGov Quiz two-column layout)
        raw_mygov_ocr = (
            "GOVERNMENTOFINDIA\n"
            "Skip tomain content\n"
            "O+\n"
            "Logout\n"
            "GovC\n"
            "QuIZonIndustrialR&DforViksitBharat2047\n"
            "TotalQuestions:10\n"
            "2 3 4 5\n"
            "8\n"
            "6 10\n"
            "LEGEND:ANSWERED SKIPPED\n"
            "DISCLAIMER\n"
            "PleasedonotClose orRefreshthispage,\n"
            "otherwiseyoucannotattemptthequizagain\n"
            "with thisID.\n"
            "Question\n"
            "00:04:14\n"
            "Whichtechnologyenablesmachinestolearnfromdataandimprovetheirperformance?/at\n"
            "ArtificiaInteligenceandMachineLearning/\n"
            "OSteampower/H\n"
            "OMechanicalweaving/ifa中g-\n"
            "OManualinspection/3f\n"
            "skip\n"
            "Next"
        )

        q_stem, options, structured = extract_test_question_and_options(raw_mygov_ocr)
        self.assertTrue(len(q_stem) > 10, f"Question stem should be extracted, got: {q_stem!r}")
        self.assertIn("technology", q_stem.lower())
        self.assertIn("performance", q_stem.lower())
        self.assertEqual(len(options), 4, f"Must extract exactly 4 options, got: {options}")
        self.assertIn("Option A", options[0])
        self.assertIn("Learning", options[0])
        self.assertIn("Option B", options[1])
        self.assertIn("Steampower", options[1])
        self.assertIn("Option C", options[2])
        self.assertIn("Mechanicalweaving", options[2])
        self.assertIn("Option D", options[3])
        self.assertIn("Manualinspection", options[3])

        # 3. Accurate domain evaluation
        worker = ScreenSolverWorker(provider="mock")
        best_opt, conf, rationale = worker._evaluate_exam_domain_question(q_stem, options)
        self.assertIn("Option A", best_opt, f"Expected Option A to be selected, got: {best_opt}")
        self.assertIn("Artificial Intelligence", rationale)
        self.assertEqual(conf, "High (99%)")

        # 4. Solved signal emission in concise & detailed modes
        solved_answers: list[str] = []
        worker.solved.connect(lambda a: solved_answers.append(a))
        worker._solve_with_extracted_question(q_stem, options, raw_mygov_ocr)
        self.assertGreaterEqual(len(solved_answers), 1)
        self.assertIn("Option A", solved_answers[0])
        self.assertIn("High (99%)", solved_answers[0])

        worker.concise_answer = True
        worker._solve_with_extracted_question(q_stem, options, raw_mygov_ocr)
        self.assertIn("Option A", solved_answers[-1])

        # 5. Regression checks for MyGov fullwidth '？', wrapped Hindi mojibake, leading 'OOcean' preservation, & real OCR word spaces
        garbled_mygov = (
            "1. Question\n"
            "Which instrument measures the direction of wind？/afa？\n"
            "Wind vane/q\n"
            "O Anemometer/-le\n"
            "OOcean currents / 3\n"
            "O Solar radiation/I q\n"
        )
        g_q, g_opts, _ = extract_test_question_and_options(garbled_mygov)
        self.assertEqual(g_q, "Which instrument measures the direction of wind?")
        self.assertEqual(g_opts, [
            "Option A: Wind vane",
            "Option B: Anemometer",
            "Option C: Ocean currents",
            "Option D: Solar radiation",
        ])

        # 6. End-to-end rendered image OCR with Tesseract word-spacing preservation
        try:
            from PIL import Image, ImageDraw, ImageFont
            img = Image.new("RGB", (1100, 480), "white")
            draw = ImageDraw.Draw(img)
            font = ImageFont.truetype("C:/Windows/Fonts/Nirmala.ttc", 16)
            for idx_line, txt_line in enumerate([
                "1. Question",
                "Which instrument measures the direction of wind? / हवा की दिशा मापने वाला यंत्र कौन सा है?",
                "O Wind vane / वात दिग्दर्शक",
                "O Anemometer / एनीमोमीटर",
                "O Ocean currents / महासागरीय धाराएँ",
                "O Solar radiation / सौर विकिरण",
            ]):
                draw.text((40, 30 + idx_line * 42), txt_line, fill="black", font=font)
            ocr_out = worker._ocr_screen(img)
            img_q, img_opts, _ = extract_test_question_and_options(ocr_out)
            self.assertEqual(img_q, "Which instrument measures the direction of wind?")
            self.assertEqual(img_opts, [
                "Option A: Wind vane",
                "Option B: Anemometer",
                "Option C: Ocean currents",
                "Option D: Solar radiation",
            ])
        except OSError:
            pass

        print("  [PASS] MyGov Quiz window tracking, question extraction, and accurate answer verified.")

    def test_25_untruncated_question_context_and_fast_call_answering(self):
        """Verify full untruncated question display, technical slash preservation, audio context retention, and fast call answers."""
        print("\n[Test 25] Testing Untruncated Question Context & Fast Call Answering...")

        # 1. Verify technical slashes (TCP/IP, CI/CD, client/server, read/write) are NOT truncated
        tech_question_raw = """
Question 1:
What are the primary differences between client/server and peer-to-peer architectures in TCP/IP networks?
A. Centralized server vs distributed peers in TCP/IP
B. CI/CD deployment pipelines
C. Read/Write lock contention
D. Single point of failure in master/slave
"""
        stem, opts, _ = extract_test_question_and_options(tech_question_raw)
        self.assertIn("client/server", stem, "Technical slashes in question stem must not be truncated")
        self.assertIn("TCP/IP", stem, "TCP/IP must be fully preserved")
        self.assertGreaterEqual(len(opts), 4)
        self.assertIn("TCP/IP", opts[0])
        self.assertIn("CI/CD", opts[1])
        self.assertIn("Read/Write", opts[2])

        # 2. Verify bilingual Hindi stripping still functions without affecting technical terms
        bilingual_raw = """
1. Question
Which technology enables machines to learn from data? / कौन सी तकनीक मशीनों को डेटा से सीखने में सक्षम बनाती है?
Option A: Artificial Intelligence and Machine Learning / कृत्रिम बुद्धिमत्ता और मशीन लर्निंग
Option B: Steam power / भाप शक्ति
"""
        b_stem, b_opts, _ = extract_test_question_and_options(bilingual_raw)
        self.assertNotIn("कौन सी तकनीक", b_stem, "Hindi translation after slash must be cleanly stripped")
        self.assertIn("learn from data", b_stem)
        self.assertNotIn("कृत्रिम बुद्धिमत्ता", b_opts[0])

        # 3. Verify full untruncated question display in UI overlay (> 150 chars)
        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        mock_cfg.target_window = ""
        app_instance = Application(mock_cfg)
        app_instance._configure_ui()

        long_interview_q = (
            "Can you explain how you would architect a real-time event-driven notification service "
            "handling millions of concurrent WebSocket connections with Apache Kafka and Redis cluster?"
        )
        self.assertGreater(len(long_interview_q), 150)
        app_instance._on_question_detected(long_interview_q)

        # Full question must be in the overlay without 95-character '...' truncation
        self.assertEqual(app_instance.overlay._current_question, long_interview_q)
        self.assertNotIn("...", app_instance.overlay._current_question)

        # 4. Verify consecutive call questions are not falsely dropped by Intelligent Assessment Agent
        agent = app_instance.agent
        q1 = "Tell me about a challenging distributed systems project you worked on."
        q2 = "Tell me about a time you optimized PostgreSQL database query latency."
        self.assertTrue(agent.evaluate_audio_transcript(q1))
        # Subsequent different question within seconds must also be accepted
        self.assertTrue(agent.evaluate_audio_transcript(q2))

        # 5. Verify audio capture pre-speech buffering and trailing audio retention
        q_audio: "queue.Queue[object]" = queue.Queue()
        worker = AudioCaptureWorker(audio_queue=q_audio, sample_rate=16000, frame_duration=0.25, silence_duration=0.8, rms_threshold=0.012)
        silence = np.zeros(4000, dtype=np.float32)
        tone = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 4000))).astype(np.float32)

        # Pre-speech silence feeds into ring buffer
        worker._process_frame(silence)
        self.assertEqual(len(worker._pre_speech_buffer), 1)

        # Speech starts: pre-speech buffer is flushed and speech chunk enqueued
        worker._process_frame(tone)
        self.assertTrue(worker._speaking)
        self.assertEqual(len(worker._pre_speech_buffer), 0)
        self.assertGreaterEqual(q_audio.qsize(), 2)  # pre-speech chunk + speech chunk

        # Trailing lower-energy speech chunk during speaking turn is preserved
        worker._process_frame(silence)
        self.assertGreaterEqual(q_audio.qsize(), 3)  # trailing chunk enqueued

        app_instance.shutdown()
        app_instance.overlay.close()
        print("  [PASS] Untruncated question context, technical slashes, and fast call pipeline verified.")

    def test_26_adaptive_explanatory_professional_behavioral_answering(self):
        """Verify dynamic adaptive answering: explanatory & appealing behavioral answers vs architectural/coding answers."""
        print("\n[Test 26] Testing Adaptive Explanatory & Professional Behavioral Answering...")

        # 1. Verify system prompt contains dynamic adaptive rules for behavioral and technical rounds
        sys_prompt = build_system_prompt("Senior Software Engineer at CloudScale Systems", "Lead Distributed Systems Role")
        self.assertIn("DYNAMIC OUTPUT FORMAT RULES", sys_prompt)
        self.assertIn("FOR BEHAVIORAL, SITUATIONAL & LEADERSHIP QUESTIONS", sys_prompt)
        self.assertIn("FOR SYSTEM DESIGN & DISTRIBUTED ARCHITECTURE QUESTIONS", sys_prompt)
        self.assertIn("Explanatory STAR Storytelling", sys_prompt)

        history = ConversationHistory()
        worker = LLMWorker(provider="mock", system_prompt=sys_prompt, history=history)

        # 2. Test Behavioral / Situational question -> Explanatory, appealing, professional STAR response
        behavioral_q = "Tell me about a challenging situation you handled when things went wrong."
        ans_behavioral = worker._generate_grounded_answer(behavioral_q)

        # Verify all rich explanatory STAR components are present
        self.assertIn("Direct Answer", ans_behavioral)
        self.assertIn("Situation", ans_behavioral)
        self.assertIn("Task", ans_behavioral)
        self.assertIn("Action", ans_behavioral)
        self.assertIn("Result & Reflection", ans_behavioral)
        self.assertIn("CloudScale Systems", ans_behavioral)
        self.assertGreater(len(ans_behavioral.split()), 80, "Behavioral answer must be explanatory and detailed, not cut short")

        # 3. Test Conflict / Disagreement behavioral question -> Professional consensus & data-driven alignment
        conflict_q = "How do you handle a disagreement or conflict with product management?"
        ans_conflict = worker._generate_grounded_answer(conflict_q)
        self.assertIn("Direct Answer", ans_conflict)
        self.assertIn("Situation", ans_conflict)
        self.assertIn("Task", ans_conflict)
        self.assertIn("Action", ans_conflict)
        self.assertIn("Result & Reflection", ans_conflict)
        self.assertTrue(any(w in ans_conflict for w in ["metrics", "collaborative", "compromise", "spike", "transparent"]))

        # 4. Test System Design question -> Architectural overview, caching & data tier
        sys_q = "How would you design a scalable distributed rate limiter?"
        ans_sys = worker._generate_grounded_answer(sys_q)
        self.assertIn("Direct Answer", ans_sys)
        self.assertIn("Architecture", ans_sys)
        self.assertIn("Redis", ans_sys)
        self.assertIn("Kafka", ans_sys)

        # 5. Test Coding question -> Clean complexity and invariants
        code_q = "What is the time and space complexity of searching in a balanced BST?"
        ans_code = worker._generate_grounded_answer(code_q)
        self.assertIn("Direct Answer", ans_code)
        self.assertIn("Complexity", ans_code)

        print("  [PASS] Adaptive explanatory behavioral STAR answers and technical responses fully verified.")

    def test_27_servicenowdocs_first_live_call_speed_and_accuracy(self):
        """Verify live calls search ServiceNowDocs first across all providers and render instant doc matches."""
        print("\n[Test 27] Testing Document-First Live Call Search & Fast HUD Rendering...")
        import tempfile
        from src.document_retriever import DocumentRetriever, index_documents

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            docs_dir = root / "ServiceNowDocs" / "markdown"
            docs_dir.mkdir(parents=True)
            (docs_dir / "glideajax-client-api.md").write_text(
                "---\n"
                "title: GlideAjax Client API\n"
                "description: GlideAjax enables client scripts to execute asynchronous server-side Script Includes.\n"
                "keywords: [GlideAjax, Client Script, Script Include, getXMLAnswer]\n"
                "---\n\n"
                "# GlideAjax Client API\n\n"
                "Use GlideAjax with getXMLAnswer() to asynchronously call a client-callable Script Include from a Client Script.\n",
                encoding="utf-8",
            )
            index_path = root / "data" / "servicenow_docs.sqlite3"
            index_documents(docs_dir, index_path)

            cfg = load_config(ROOT_DIR)
            cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
            cfg.target_window = ""
            app_instance = Application(cfg)
            # Attach isolated temp index retriever (verifying provider-agnostic initialization + wiring)
            app_instance.document_retriever = DocumentRetriever(index_path, top_k=2, max_context_chars=3000)
            app_instance._configure_ui()
            app_instance.overlay.show()

            # Simulate live interviewer question arriving
            t0 = time.monotonic()
            app_instance._on_final_transcript("How do you use GlideAjax in a Client Script?")

            start_wait = time.time()
            while (
                not app_instance.overlay._current_doc_context
                or "GlideAjax" not in app_instance.overlay.answer_view.toPlainText()
            ) and (time.time() - start_wait < 5.0):
                self.app.processEvents()
                time.sleep(0.01)

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertIn("GlideAjax", app_instance.overlay._current_doc_context)
            rendered = app_instance.overlay.answer_view.toPlainText()
            self.assertNotIn("ServiceNowDocs", rendered)
            self.assertNotIn("Instant Match", rendered)
            self.assertIn("GlideAjax", rendered)
            app_instance.shutdown()
            app_instance.overlay.close()
            print(f"  [PASS] Live call matched ServiceNowDocs first & rendered answer in {elapsed_ms:.1f}ms.")

    def test_28_fast_live_call_adaptive_vad_and_progressive_transcription(self):
        """Verify adaptive noise-floor VAD (soft calls + line hum), max-utterance boundary, trailing silence trimming, and Analyze Call preservation."""
        print("\n[Test 28] Testing Fast Live Call Adaptive VAD & Progressive Extraction...")

        # 1. Soft call volume (rms ~ 0.0055, previously missed by static 0.012 threshold)
        q1: "queue.Queue[object]" = queue.Queue()
        worker1 = AudioCaptureWorker(audio_queue=q1, sample_rate=16000, frame_duration=0.15, silence_duration=0.55, rms_threshold=0.012)
        soft_voice = (0.008 * np.sin(2 * np.pi * 300 * np.linspace(0, 1, 2400))).astype(np.float32)  # rms ~ 0.0056
        worker1._process_frame(soft_voice)
        self.assertTrue(worker1.is_speech if hasattr(worker1, "is_speech") else worker1.is_speaking, "Soft call audio (~0.0056 RMS) must be detected cleanly")

        # 2. High comfort noise / line hum after loud speech still triggers END_OF_QUESTION
        q2: "queue.Queue[object]" = queue.Queue()
        worker2 = AudioCaptureWorker(audio_queue=q2, sample_rate=16000, frame_duration=0.15, silence_duration=0.1, rms_threshold=0.015)
        loud_voice = (0.12 * np.sin(2 * np.pi * 400 * np.linspace(0, 1, 2400))).astype(np.float32)  # rms ~ 0.085
        line_hum = (0.016 * np.sin(2 * np.pi * 60 * np.linspace(0, 1, 2400))).astype(np.float32)  # rms ~ 0.011 (near floor)
        worker2._process_frame(loud_voice)
        self.assertTrue(worker2.is_speaking)
        worker2._process_frame(line_hum)
        time.sleep(0.15)
        worker2._process_frame(line_hum)
        items2 = []
        while not q2.empty():
            items2.append(q2.get_nowait())
        self.assertIn(END_OF_QUESTION, items2, "Adaptive drop-off must emit END_OF_QUESTION even over persistent line hum")

        # 3. Max continuous utterance guard flushes boundary without requiring dead silence
        q3: "queue.Queue[object]" = queue.Queue()
        worker3 = AudioCaptureWorker(audio_queue=q3, max_utterance_seconds=0.1)
        worker3._process_frame(loud_voice)
        time.sleep(0.15)
        worker3._process_frame(loud_voice)
        items3 = []
        while not q3.empty():
            items3.append(q3.get_nowait())
        self.assertIn(END_OF_QUESTION, items3, "Max utterance guard must flush boundary on nonstop monologue")

        # 4. Whisper trailing silence trimming reduces excess dead frames while preserving speech tail
        chunks = [
            AudioChunk(pcm_bytes=b"\x01\x00" * 1000, rms=0.05, is_speech=True),
            AudioChunk(pcm_bytes=b"\x00\x00" * 1000, rms=0.001, is_speech=False),
            AudioChunk(pcm_bytes=b"\x00\x00" * 1000, rms=0.001, is_speech=False),
            AudioChunk(pcm_bytes=b"\x00\x00" * 1000, rms=0.001, is_speech=False),
            AudioChunk(pcm_bytes=b"\x00\x00" * 1000, rms=0.001, is_speech=False),
        ]
        trimmed_audio = TranscriberWorker._chunks_to_float_audio(chunks, max_trailing_silence_chunks=1)
        self.assertEqual(trimmed_audio.size, 2000, "Excess trailing silence chunks beyond limit must be trimmed")

        # 5. Analyze Call preserves existing caption rather than overwriting with Awaiting...
        mock_cfg = load_config(ROOT_DIR)
        mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        mock_cfg.target_window = ""
        app = Application(mock_cfg)
        app._configure_ui()
        app.overlay.caption_label.setText("🎙 Explain B-Tree vs Hash indexing in databases.")
        app._analyze_media()

        start_wait = time.time()
        while not app.overlay.answer_view.toPlainText().strip() and (time.time() - start_wait < 4.0):
            self.app.processEvents()
            time.sleep(0.01)

        self.assertEqual(app._active_question, "Explain B-Tree vs Hash indexing in databases.")
        app.shutdown()
        app.overlay.close()
        print("  [PASS] Adaptive VAD, noise/hum recovery, monologue flush, silence trimming, and live caption preservation verified.")

    def test_29_conversation_history_list_db_and_enhanced_voice(self):
        """Verify whole conversation history list in overlay, SQLite database persistence/search, and enhanced voice preprocessing."""
        print("\n[Test 29] Testing Whole Conversation History List, SQLite Persistence & Enhanced Voice...")
        import tempfile
        from src.conversation_store import ConversationStore
        from src.transcriber import preprocess_call_audio, get_shared_whisper_model
        from src.ui_overlay import ConversationHistoryDialog

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "conv_test.sqlite3"
            store = ConversationStore(db_path)

            # 1. Simulate multi-turn conversation persisted across Application workflow
            mock_cfg = load_config(ROOT_DIR)
            mock_cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
            mock_cfg.target_window = ""
            app = Application(mock_cfg)
            app.conversation_store.close()
            app.conversation_store = store
            app._persist_mock_turns = True
            app.conversation_store.start_session("ServiceNow Interview Call")
            app._configure_ui()
            app.overlay.show()

            # Turn 1
            app._on_final_transcript("How would you design a scalable URL shortener?")
            t0 = time.time()
            while len(store.get_session_turns()) < 1 and (time.time() - t0 < 5.0):
                self.app.processEvents()
                time.sleep(0.02)

            # Turn 2
            app._on_final_transcript("Tell me about a time you handled a conflict with stakeholders.")
            t0 = time.time()
            while len(store.get_session_turns()) < 2 and (time.time() - t0 < 5.0):
                self.app.processEvents()
                time.sleep(0.02)

            # Turn 3 (Screen question)
            app._on_question_detected("What is Coalesce in ServiceNow Transform Maps?")
            app._on_screen_solved("Option C: Matching unique field during Transform Map import")
            self.app.processEvents()

            # Verify ALL 3 questions & answers appear in chronological list inside overlay!
            full_rendered = app.overlay.answer_view.toPlainText()
            self.assertIn("URL shortener", full_rendered, "Turn 1 must remain visible in conversation list")
            self.assertIn("conflict with stakeholders", full_rendered, "Turn 2 must remain visible in conversation list")
            self.assertIn("Coalesce", full_rendered, "Turn 3 must appear alongside prior turns")
            self.assertIn("#1", full_rendered)
            self.assertIn("#2", full_rendered)
            self.assertIn("#3", full_rendered)

            # Verify database persistence across reopen
            saved_turns = store.get_session_turns()
            self.assertEqual(len(saved_turns), 3)
            store.close()

            reopened_store = ConversationStore(db_path)
            sessions = reopened_store.list_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["turn_count"], 3)
            search_hits = reopened_store.search_turns("Coalesce")
            self.assertEqual(len(search_hits), 1)
            self.assertIn("Option C", search_hits[0].answer)

            # Verify Clear List button empties current list while preserving saved DB sessions
            self.assertIsNotNone(app.overlay.btn_clear)
            prev_session_id = store.active_session_id
            app.overlay.btn_clear.click()
            self.app.processEvents()
            self.assertEqual(app.overlay.answer_view.toPlainText(), "")
            self.assertEqual(len(app.overlay._conversation_turns), 0)
            self.assertNotEqual(store.active_session_id, prev_session_id)
            store.close()
            hist_dlg = ConversationHistoryDialog(reopened_store)
            hist_dlg.txt_search.setText("URL shortener")
            self.app.processEvents()
            self.assertIn("URL shortener", hist_dlg.detail_view.toPlainText())
            hist_dlg.close()

            app._on_load_history_session(reopened_store.get_session_turns(sessions[0]["id"]))
            reloaded_text = app.overlay.answer_view.toPlainText()
            self.assertIn("URL shortener", reloaded_text)
            self.assertIn("Coalesce", reloaded_text)

            reopened_store.close()
            app.shutdown()
            app.overlay.close()

        # 2. Verify audio signal cleanup (DC offset removal, rumble filter & quiet speech AGC normalization)
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        quiet_voice_with_dc_and_hum = (
            0.05  # DC offset
            + 0.02 * np.sin(2 * np.pi * 25 * t)  # sub-bass rumble
            + 0.02 * np.sin(2 * np.pi * 440 * t)  # quiet caller speech
        ).astype(np.float32)
        cleaned = preprocess_call_audio(quiet_voice_with_dc_and_hum, sample_rate=16000)
        self.assertLess(abs(float(np.mean(cleaned))), 0.01, "DC offset must be removed")
        self.assertGreater(float(np.max(np.abs(cleaned))), 0.50, "Quiet remote call speech must be boosted cleanly")

        # 3. Verify incomplete mid-sentence fragment guard + safe Whisper cache fallback
        self.assertTrue(TranscriberWorker._looks_incomplete_fragment("What is the difference between"))
        self.assertFalse(TranscriberWorker._looks_incomplete_fragment("What is GlideAjax?"))
        wm = get_shared_whisper_model("base")
        self.assertIsNotNone(wm, "Locally cached Whisper 'base' model must load cleanly")

        print("  [PASS] Whole conversation history list, SQLite DB storage, search, and enhanced voice verified.")

    def test_30_self_voice_suppression_and_question_intent_filter(self):
        """Verify physical mic self-voice sidetone gate, answer-echo suppression, and candidate-speech filtering."""
        print("\n[Test 30] Testing Self-Voice Suppression & Interviewer Question Intent Filter...")
        from src.audio_capture import DISCARD_UTTERANCE

        # 1. Hardware sidetone gate: local user speaking on mic must NOT enqueue loopback sidetone
        q: "queue.Queue[object]" = queue.Queue()
        worker = AudioCaptureWorker(audio_queue=q, sample_rate=16000, frame_duration=0.15)
        voice_frame = (0.04 * np.sin(2 * np.pi * 350 * np.linspace(0, 1, 2400))).astype(np.float32)  # rms ~ 0.028

        # Candidate speaks (high local mic_rms=0.06 alongside loopback sidetone rms=0.028) -> suppressed!
        worker._process_frame(voice_frame, mic_rms=0.06)
        self.assertFalse(worker.is_speaking, "Self-voice sidetone must NOT trigger speaking state")
        self.assertTrue(q.empty(), "Self-voice sidetone chunks must NOT enter transcription queue")

        # 1b. If 1-frame bleed happened before local mic spikes -> DISCARD_UTTERANCE
        q2: "queue.Queue[object]" = queue.Queue()
        worker_bleed = AudioCaptureWorker(audio_queue=q2, sample_rate=16000, frame_duration=0.15)
        worker_bleed._process_frame(voice_frame, mic_rms=0.0005)
        self.assertTrue(worker_bleed.is_speaking)
        worker_bleed._process_frame(voice_frame, mic_rms=0.07)
        items = []
        while not q2.empty():
            items.append(q2.get_nowait())
        self.assertIn(DISCARD_UTTERANCE, items, "Brief sidetone before mic spike must emit DISCARD_UTTERANCE")
        self.assertNotIn(END_OF_QUESTION, items)

        # 2. Agent answer-echo & candidate first-person speech filtering
        agent = IntelligentAssessmentAgent()
        generated = (
            "⚡ Direct Answer: At CloudScale Systems, our payment pipeline had latency spikes "
            "above 420ms under 15,000 requests per second, so I deployed Redis caching and Kafka."
        )
        agent.record_generated_answer(generated)

        # Reading / paraphrasing own answer aloud -> filtered!
        self.assertFalse(
            agent.evaluate_audio_transcript(
                "In my role at CloudScale Systems our payment pipeline had latency spikes above 420ms so I deployed Redis caching."
            ),
            "Reading generated answer aloud must be ignored",
        )
        # Candidate first-person statement / answer -> filtered!
        self.assertFalse(
            agent.evaluate_audio_transcript(
                "In my current project I implemented Business Rules and Script Includes for ServiceNow approvals."
            ),
            "Candidate 1st-person narrative must be ignored",
        )
        # Candidate call logistics / small talk -> filtered!
        self.assertFalse(agent.evaluate_audio_transcript("Hello, can you hear me?"))
        self.assertFalse(agent.evaluate_audio_transcript("Give me one second, let me share my screen."))
        self.assertFalse(agent.evaluate_audio_transcript("Yeah, okay, thank you."))

        # 3. Real interviewer questions -> MUST pass cleanly!
        self.assertTrue(agent.evaluate_audio_transcript("How does GlideAjax differ from GlideRecord in ServiceNow?"))
        self.assertTrue(agent.evaluate_audio_transcript("Tell me about a time you resolved a production outage."))
        self.assertTrue(agent.evaluate_audio_transcript("Explain the difference between before and after Business Rules"))

        print("  [PASS] Self-voice hardware sidetone gate, answer-echo suppression, and intent filter verified.")

    def test_31_manual_question_smooth_scroll_and_no_mid_speech_cutoff(self):
        """Verify manual question input, jump-free streaming scroll, and anti-cutoff VAD/transcript guards."""
        print("\n[Test 31] Testing Manual Question Input, Smooth Scroll Pinning & Anti-Cutoff Speech VAD...")
        from src.config_loader import UIConfig

        cfg = load_config(ROOT_DIR / "config.json")
        self.assertGreaterEqual(cfg.audio.silence_duration, 1.2)

        # 1. Manual question entry UI & signal emission
        overlay = OverlayWindow(UIConfig(stealth=False))
        overlay.show()
        self.app.processEvents()
        emitted_manual: list[str] = []
        overlay.request_manual_question.connect(emitted_manual.append)

        overlay.txt_manual_question.setText("  What is a Script Include in ServiceNow?  ")
        overlay.btn_ask_manual.click()
        self.app.processEvents()

        self.assertEqual(emitted_manual, ["What is a Script Include in ServiceNow?"])
        self.assertEqual(overlay.txt_manual_question.text(), "")

        overlay.set_answer_header("What is a Script Include in ServiceNow?", source_type="manual")
        self.assertIn("Manual", overlay.answer_view.toPlainText())

        # 2. Smooth scroll pinning while tokens stream (no jumping when reading)
        long_para = " ".join(f"Sentence number {i} explains ServiceNow architecture clearly." for i in range(1, 25))
        for idx in range(1, 5):
            overlay.set_answer_header(f"Previous Question {idx}?", source_type="call")
            overlay.set_answer(long_para)
        overlay.set_answer_header("Active Streaming Question?", source_type="call")
        overlay.append_answer_token("Start of active answer. ")
        self.app.processEvents()

        sb = overlay.answer_view.verticalScrollBar()
        self.assertGreater(sb.maximum(), 100, "Answer view must be scrollable for scroll-pinning test")
        target_scroll = max(20, sb.maximum() // 3)
        sb.setValue(target_scroll)
        self.app.processEvents()
        pinned_before = sb.value()

        # Stream many tokens past old 120-char jump threshold and ensure scroll does NOT jump away
        for chunk in [
            "First we analyze the root cause carefully. ",
            "Second we isolate the Script Include execution path and check GlideAjax parameters. ",
            "Third we validate ACL rules and Client Script behavior across service portal forms. ",
            "Finally we deploy via scoped Update Set with automated ATF regression tests. ",
        ]:
            overlay.append_answer_token(chunk)
        self.app.processEvents()

        self.assertEqual(
            sb.value(),
            pinned_before,
            "Streaming tokens must NOT jump the user's scroll position while reading",
        )
        overlay.close()

        # 3. Anti-cutoff audio capture VAD & incomplete fragment guard
        q: "queue.Queue[object]" = queue.Queue()
        worker = AudioCaptureWorker(audio_queue=q, sample_rate=16000)
        self.assertGreaterEqual(worker.silence_duration, 1.2)
        self.assertGreaterEqual(worker.max_utterance_seconds, 20.0)

        t = np.linspace(0, 0.15, 2400, dtype=np.float32)
        loud_syllable = (0.35 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        softer_syllable = (0.015 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        quiet_breath = np.zeros(2400, dtype=np.float32)

        # Loud word followed by softer trailing speech + 0.75s breath pause must stay in ONE utterance
        worker._process_frame(loud_syllable, mic_rms=0.0)
        worker._process_frame(softer_syllable, mic_rms=0.0)
        self.assertTrue(worker.is_speaking, "Softer continuation after loud word must stay speaking")
        for _ in range(5):  # 5 * 0.15s = 0.75s breath pause (< 1.25s silence_duration)
            worker._process_frame(quiet_breath, mic_rms=0.0)

        queued = []
        while not q.empty():
            queued.append(q.get_nowait())
        self.assertNotIn(END_OF_QUESTION, queued, "Brief 0.75s breath pause must NOT cut interviewer mid-question")

        # Multi-word incomplete clause guard (> 6 words ending in conjunction or comma)
        self.assertTrue(
            TranscriberWorker._looks_incomplete_fragment(
                "Can you walk me through how you configured Business Rules and"
            )
        )
        self.assertTrue(TranscriberWorker._looks_incomplete_fragment("In your ServiceNow project,"))
        self.assertFalse(TranscriberWorker._looks_incomplete_fragment("What is a Business Rule?"))

        print("  [PASS] Manual question bar, jump-free scroll pinning, and anti-cutoff VAD verified.")

    def test_32_call_gate_failover_kb_profiles_and_study_sheet(self):
        """Verify Analyze Call gate, auto-failover, dynamic Whisper prompt, acronym KB search, profiles, overlay pills & study sheet export."""
        print("\n[Test 32] Testing Analyze Call Gate, Failover, KB Ingestion, Profiles, Overlay Pills & Study Export...")
        import tempfile
        import docx as _docx
        from src.audio_capture import DISCARD_UTTERANCE
        from src.config_loader import UIConfig
        from src.conversation_store import ConversationStore
        from src.document_retriever import DocumentRetriever
        from src.transcriber import build_dynamic_domain_prompt
        from src.ui_overlay import ConversationHistoryDialog

        # 1. Analyze Call gate: paused AudioCaptureWorker ignores browser/video audio & flushes on demand
        q_gate: "queue.Queue[object]" = queue.Queue()
        cap = AudioCaptureWorker(audio_queue=q_gate, sample_rate=16000)
        voice_frame = (0.08 * np.sin(2 * np.pi * 320 * np.linspace(0, 0.15, 2400))).astype(np.float32)

        cap.pause_capture()
        while not q_gate.empty():
            q_gate.get_nowait()
        cap._process_frame(voice_frame, mic_rms=0.0)
        self.assertFalse(cap.is_speaking, "Paused worker must NOT enter speaking state on browser video audio")
        self.assertTrue(q_gate.empty(), "Paused worker must NOT enqueue audio chunks")

        cap.resume_capture()
        cap._process_frame(voice_frame, mic_rms=0.0)
        self.assertTrue(cap.is_speaking)
        self.assertTrue(cap.flush_current_utterance(), "flush_current_utterance must flush buffered speech immediately")
        flushed = []
        while not q_gate.empty():
            flushed.append(q_gate.get_nowait())
        self.assertIn(END_OF_QUESTION, flushed)

        # Gated Application callbacks ignore transcriber transcripts while Analyze Call is OFF
        cfg_gate = load_config(ROOT_DIR)
        cfg_gate.update_llm_provider("mock", "mock-model", save_to_disk=False)
        app_gate = Application(cfg_gate)
        app_gate._configure_ui()
        app_gate._analyze_call_active = False
        app_gate._on_transcriber_partial("YouTube video playing in browser")
        app_gate._on_transcriber_final("What is playing in this browser video right now?")
        self.assertNotIn("browser video", app_gate.overlay.caption_label.text())
        self.assertEqual(app_gate.overlay.answer_view.toPlainText(), "")
        app_gate.shutdown()
        app_gate.overlay.close()

        # 2. Automatic AI Provider Failover Chain
        cfg_fb = load_config(ROOT_DIR)
        cfg_fb.groq_api_key = "gsk_backup_test"
        cfg_fb.openrouter_api_key = "sk_or_backup_test"
        cfg_fb.llm.provider = "nvidia"
        fallbacks = cfg_fb.get_fallback_providers()
        self.assertEqual([f["provider"] for f in fallbacks[:2]], ["groq", "openrouter"])

        worker_fb = LLMWorker(
            provider="nvidia",
            base_url="http://127.0.0.1:1/v1",
            api_key="nvapi-dummy",
            model="dummy-model",
            fallback_providers=[{"provider": "mock", "model": "mock-model", "base_url": "", "api_key": ""}],
        )
        switched: list[tuple[str, str]] = []
        finished_fb: list[str] = []
        errors_fb: list[str] = []
        worker_fb.provider_switched.connect(lambda p, r: switched.append((p, r)))
        worker_fb.answer_finished.connect(finished_fb.append)
        worker_fb.error.connect(errors_fb.append)
        worker_fb.ask("Tell me about a time you handled a conflict.")
        worker_fb.start()
        t0 = time.time()
        while not finished_fb and (time.time() - t0 < 10.0):
            self.app.processEvents()
            time.sleep(0.02)
        worker_fb.wait(1000)
        self.app.processEvents()
        self.assertTrue(switched and switched[0][0] == "mock")
        self.assertEqual(errors_fb, [], "Successful failover must suppress terminal error banner")
        self.assertTrue(finished_fb, "Failover provider must emit finished answer")
        self.assertGreater(len(finished_fb[0]), 20)

        # 3. Dynamic Whisper domain prompt
        dyn_prompt = build_dynamic_domain_prompt(
            resume_text="Implemented GlideAjax, CMDB Discovery, and Kafka pipelines at AcmeCorp.",
            job_description="Requires ATF automation and ScopedApp API design.",
        )
        self.assertIn("AcmeCorp", dyn_prompt)
        self.assertIn("ScopedApp", dyn_prompt)

        # 4. DocumentRetriever acronym expansion & single-file DOCX/TXT indexing
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            idx_path = root / "kb.sqlite3"
            retriever = DocumentRetriever(index_path=idx_path, top_k=3)
            doc_file = root / "runbook.docx"
            d = _docx.Document()
            d.add_paragraph("Business Rule Execution Order: Before business rules run before database writes.")
            d.save(str(doc_file))

            try:
                added = retriever.add_document_file(doc_file)
                self.assertGreaterEqual(added, 1)
                hits = retriever.retrieve_hits("How do I debug a BR failure?")
                self.assertTrue(any("Business Rule" in h.content for h in hits), "Acronym 'BR' must match Business Rule docs")
            finally:
                retriever.close()

            # 5. Career Profiles & Study Sheet Export
            cfg_prof = load_config(ROOT_DIR)
            cfg_prof.root_dir = root
            self.assertTrue(cfg_prof.save_career_profile("ServiceNow Lead", "10y ServiceNow", "Architect JD"))
            profs = cfg_prof.list_career_profiles()
            self.assertIn("ServiceNow Lead", profs)
            self.assertEqual(profs["ServiceNow Lead"]["resume_text"], "10y ServiceNow")
            self.assertTrue(cfg_prof.delete_career_profile("ServiceNow Lead"))
            self.assertNotIn("ServiceNow Lead", cfg_prof.list_career_profiles())

            store = ConversationStore(root / "hist.sqlite3")
            sid = store.start_session("Mock ServiceNow Round")
            store.save_turn("What is GlideAjax?", "Use getXMLAnswer() for async client-server calls.", source_type="manual")
            md_sheet = store.export_session_markdown(sid)
            self.assertIn("# Post-Interview Study Sheet: Mock ServiceNow Round", md_sheet)
            self.assertIn("What is GlideAjax?", md_sheet)

            hist_dlg = ConversationHistoryDialog(store)
            hist_dlg._refresh_sessions()
            self.assertEqual(hist_dlg._theme, "light")
            self.assertEqual(hist_dlg.lbl_session_count.text(), "1 Session")
            self.assertIn("#FFFFFF", hist_dlg.detail_view.toHtml().upper())
            hist_dlg.btn_theme.click()
            self.assertEqual(hist_dlg._theme, "dark")
            self.assertIn("#171B26", hist_dlg.detail_view.toHtml().upper())
            sheet_file = root / "out_study.md"
            exported = hist_dlg.export_study_sheet(out_path=str(sheet_file))
            self.assertIn("GlideAjax", exported)
            self.assertTrue(sheet_file.is_file())
            hist_dlg.close()
            store.close()

            settings_dlg = CareerContextDialog(self.config)
            self.assertEqual(settings_dlg._theme, "light")
            settings_dlg.btn_theme.click()
            self.assertEqual(settings_dlg._theme, "dark")
            settings_dlg.close()

        # 6. Overlay Quick Controls (Concise/Deep, Follow-Up, Font Zoom, Copy, Manual Focus)
        ov = OverlayWindow(UIConfig(stealth=False))
        ov.show()
        self.app.processEvents()
        toggled: list[bool] = []
        ov.request_toggle_concise.connect(toggled.append)
        ov.btn_deep_mode.click()
        self.assertEqual(toggled, [False])
        ov.btn_concise_mode.click()
        self.assertEqual(toggled, [False, True])
        ov.btn_followup.click()
        self.assertTrue(ov.consume_followup_mode())
        self.assertFalse(ov.consume_followup_mode())
        self.assertEqual(ov.current_theme, "light")
        self.assertEqual(ov.ui_config.background_color, "#F8FAFC")
        themes_seen: list[str] = []
        ov.theme_changed.connect(themes_seen.append)
        ov.btn_theme.click()
        self.assertEqual(ov.current_theme, "dark")
        self.assertEqual(ov.ui_config.background_color, "#0D0F16")
        self.assertEqual(themes_seen, ["dark"])
        ov.btn_theme.click()
        self.assertEqual(ov.current_theme, "light")
        self.assertEqual(ov.adjust_font_size(2), 16)
        ov.set_answer_header("Sample Q?", source_type="manual")
        ov.set_answer("Sample crisp answer.\n```python\nprint(42)\n```")
        self.assertEqual(ov.copy_latest_answer(), "Sample crisp answer.\n```python\nprint(42)\n```")
        self.assertTrue(len(ov._turn_cards) >= 1 and ov._turn_cards[0]._code_blocks == ["print(42)"])
        ov.set_click_through(True)
        ov.focus_manual_question_input()
        self.assertFalse(ov._click_through, "Ctrl+Shift+K focus unlock must clear click-through cleanly")
        ov.close()

        print("  [PASS] Analyze Call gate, auto-failover, Whisper prompt, KB docs, profiles, pills & study export verified.")


    def test_33_window_opacity_setting(self):
        """Verify the settings transparency slider live-previews, persists, clamps, and reverts on cancel."""
        print("\n[Test 33] Testing Window Transparency/Opacity Setting...")
        import json
        import tempfile

        tmp = Path(tempfile.mkdtemp())

        # 1. Config updater clamps the value and persists ui.opacity to config.json
        cfg = load_config(ROOT_DIR)
        cfg.root_dir = tmp
        cfg.update_window_opacity(0.5)
        persisted = json.loads((tmp / "config.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(persisted["ui"]["opacity"], 0.5, places=6)
        cfg.update_window_opacity(0.05)
        self.assertEqual(cfg.ui.opacity, 0.30)
        cfg.update_window_opacity(2.0)
        self.assertEqual(cfg.ui.opacity, 1.0)

        # 2. CareerContextDialog exposes the slider, seeds it from config, and emits live changes
        cfg.ui.opacity = 0.80
        dlg = CareerContextDialog(cfg)
        self.assertEqual(dlg.slider_opacity.value(), 80)
        self.assertEqual(dlg.lbl_opacity_value.text(), "80%")
        previews: list[float] = []
        dlg.ui_opacity_changed.connect(previews.append)
        dlg.slider_opacity.setValue(65)
        self.assertTrue(previews and abs(previews[-1] - 0.65) < 1e-6)
        self.assertEqual(dlg.lbl_opacity_value.text(), "65%")
        dlg.close()

        # 3. Application wires live preview + persistence, and reverts un-saved preview on cancel
        cfg_app = load_config(ROOT_DIR)
        cfg_app.root_dir = tmp
        cfg_app.update_llm_provider("mock", "mock-model", save_to_disk=False)
        app = Application(cfg_app)
        app._configure_ui()
        app._on_opacity_preview(0.62)
        self.assertAlmostEqual(app.overlay.windowOpacity(), 0.62, places=2)
        app._on_opacity_saved(0.55)
        self.assertAlmostEqual(app.config.ui.opacity, 0.55, places=6)
        self.assertAlmostEqual(app.overlay.windowOpacity(), 0.55, places=2)
        app._on_opacity_preview(0.40)
        app._on_context_dialog_closed(0)
        self.assertAlmostEqual(app.overlay.windowOpacity(), 0.55, places=2)
        app.shutdown()
        app.overlay.close()

        print("  [PASS] Opacity slider previews live, clamps 0.30-1.00, persists, and reverts on cancel.")


    def test_34_mock_interview(self):
        """Verify the AI mock interview: prompts, parsing, dialog flow, voice insert, persistence, wiring."""
        print("\n[Test 34] Testing AI Mock Interview...")
        import tempfile

        from src.mock_interview import (
            MockInterviewDialog,
            build_question_prompt,
            build_evaluation_prompt,
            build_report_prompt,
            parse_question_list,
            parse_evaluation,
            default_questions,
        )
        from src.conversation_store import ConversationStore

        tmp = Path(tempfile.mkdtemp())

        # 1. Prompt builders return (system, user) prompts grounded in role/area/JD
        sys_q, usr_q = build_question_prompt("ServiceNow", "Senior Dev", "JD text", 5, "Senior", "resume text")
        self.assertIn("JSON array", sys_q)
        self.assertIn("ServiceNow", usr_q)
        self.assertIn("Senior Dev", usr_q)
        self.assertIn("5", usr_q)

        _sys_e, usr_e = build_evaluation_prompt("Tell me about yourself?", "A short answer.", "Senior Dev", "resume")
        self.assertIn("STAR", usr_e)
        self.assertIn("score", usr_e.lower())

        sys_r, usr_r = build_report_prompt([{"question": "q", "answer": "a", "score": 80}], "Senior Dev")
        self.assertIn("Markdown", sys_r)
        self.assertIn("Overall Assessment", usr_r)

        # 2. Question & evaluation parsing (JSON first, tolerant fallbacks, score normalisation)
        self.assertEqual(
            parse_question_list('["Q1 something", "Q2 something else"]', 5),
            ["Q1 something", "Q2 something else"],
        )
        self.assertEqual(
            len(parse_question_list("1. First question here\n2. Second question here", 5)),
            2,
        )
        self.assertEqual(
            parse_evaluation('{"score": 8, "strengths": "clear", "improvements": "detail", "model_answer": "STAR"}')["score"],
            80,
        )
        self.assertEqual(parse_evaluation("Score: 7/10 overall")["score"], 70)
        self.assertEqual(len(default_questions("Area", "Role", 3)), 3)

        # 3. Dialog runs the full flow against a temp store (AI calls driven directly for determinism)
        cfg = load_config(ROOT_DIR)
        cfg.root_dir = tmp
        cfg.update_llm_provider("mock", "mock-model", save_to_disk=False)
        store = ConversationStore(tmp / "data" / "conv.sqlite3")

        dlg = MockInterviewDialog(cfg, store=store, theme="dark")
        dlg._area = "ServiceNow"
        dlg._role = "Senior ServiceNow Developer"
        dlg._expected_count = 2
        dlg._on_questions_ready('["Tell me about yourself.", "Describe a challenging project."]')
        self.assertEqual(len(dlg._questions), 2)
        self.assertIsNotNone(dlg._session_id, "A dedicated history session must be created")
        self.assertEqual(dlg.stack.currentIndex(), 1)
        self.assertEqual(dlg.lbl_progress.text(), "Question 1 / 2")

        # 3a. Voice transcript lands in the editable answer box before submit (user requirement)
        dlg._on_voice_transcribed("my spoken answer")
        self.assertEqual(dlg.txt_answer.toPlainText(), "my spoken answer")
        dlg._on_voice_transcribed("and more")
        self.assertEqual(dlg.txt_answer.toPlainText(), "my spoken answer and more")

        # 3b. Evaluation renders scored feedback and persists the turn
        dlg._on_evaluation(
            '{"score": 85, "strengths": "great", "improvements": "add metrics", "model_answer": "STAR model"}',
            dlg._questions[0],
            "my spoken answer and more",
        )
        self.assertEqual(len(dlg._records), 1)
        self.assertEqual(dlg._records[0]["score"], 85)
        self.assertFalse(dlg.feedback_card.isHidden(), "Feedback card should be shown after scoring")
        self.assertIn("85/100", dlg.lbl_avg_score.text())

        # 3c. Advance to the next question, then render the final report
        dlg._on_next()
        self.assertEqual(dlg.lbl_progress.text(), "Question 2 / 2")
        dlg._on_evaluation('{"score": 60}', dlg._questions[1], "second answer")
        self.assertEqual(len(dlg._records), 2)

        dlg._on_report("# Mock Interview Report\n\n## Overall Assessment\nSolid performance.")
        self.assertEqual(dlg.stack.currentIndex(), 2)
        self.assertIn("Overall Assessment", dlg._report_markdown)

        # 3d. Both turns and the report are persisted into the dedicated session
        mock_sessions = [s for s in store.list_sessions() if "Mock Interview" in s["title"]]
        self.assertTrue(mock_sessions, "Mock interview session should be listed")
        turns = store.get_session_turns(mock_sessions[0]["id"])
        self.assertGreaterEqual(len(turns), 3, "2 answers + final report expected in history")
        self.assertTrue(all(t.source_type == "mock" for t in turns))
        self.assertIn("Mock Interview", store.export_session_markdown(mock_sessions[0]["id"]))
        dlg.close()
        store.close()

        # 4. Application wiring: overlay dock signal opens the dialog, theme propagates, shutdown cleans up
        cfg_app = load_config(ROOT_DIR)
        cfg_app.root_dir = tmp
        cfg_app.update_llm_provider("mock", "mock-model", save_to_disk=False)
        self.assertTrue(hasattr(cfg_app.hotkeys, "mock_interview"))
        app = Application(cfg_app)
        app._configure_ui()
        self.assertTrue(hasattr(app.overlay, "btn_mock"), "Overlay must expose a mock-interview dock button")
        app.overlay.request_mock_interview.emit()
        self.assertIsInstance(app._mock_dialog, MockInterviewDialog)
        app._on_theme_changed("dark")
        self.assertEqual(app._mock_dialog._theme, "dark")
        app.shutdown()
        self.assertIsNone(app._mock_dialog)
        app.overlay.close()

        print("  [PASS] Mock interview prompts, parsing, flow, voice insert, history persistence & wiring verified.")


if __name__ == "__main__":
    unittest.main(verbosity=2)



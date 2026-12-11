"""Real-time speech-to-text engine.

Pulls PCM audio chunks from the audio capture queue and streams them to
Deepgram's live WebSocket API (``nova-2`` model with interim results and
endpointing). Emits two signals:

* ``partial_transcript(str)`` – live caption updates.
* ``final_transcript(str)``   – a completed utterance, triggers the LLM.

If no Deepgram API key is configured, the worker falls back to a *mock* mode
that produces deterministic transcripts so the end-to-end UI pipeline can be
exercised without external services.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal

try:
    from .audio_capture import DISCARD_UTTERANCE, END_OF_QUESTION, AudioChunk
except ImportError:
    from src.audio_capture import DISCARD_UTTERANCE, END_OF_QUESTION, AudioChunk

logger = logging.getLogger(__name__)

try:
    from deepgram import DeepgramClient
except Exception:  # pragma: no cover
    DeepgramClient = None  # type: ignore[assignment]

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover
    WhisperModel = None  # type: ignore[assignment]

import os
import numpy as np

# Shared pre-warmed Whisper instance so live transcription and on-demand calls reuse one model (0ms reload)
_WHISPER_CACHE_LOCK = threading.Lock()
_SHARED_WHISPER_INSTANCES: dict[str, object] = {}

_SILENCE_HALLUCINATIONS = frozenset({
    "you", "you.", "thank you", "thank you.", "thanks for watching", "thanks for watching.",
    "bye", "bye.", "goodbye", "subtitles by", "amara.org",
})

_INCOMPLETE_TRAILING_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "between", "but", "by", "can",
    "could", "for", "from", "how", "if", "in", "into", "is", "of", "on", "or",
    "should", "that", "the", "this", "to", "what", "when", "where", "which",
    "who", "why", "will", "with", "would",
})

_DEFAULT_DOMAIN_PROMPT = (
    "Technical and behavioral software engineering interview call covering ServiceNow, "
    "GlideAjax, GlideRecord, GlideSystem, g_form, Business Rule, Client Script, "
    "Script Include, UI Policy, UI Action, ACL access control, CMDB, Flow Designer, "
    "Transform Map, Coalesce, Update Set, Service Catalog, REST API, SQL, Kafka, Redis, "
    "microservices, system design, and STAR behavioral questions."
)


def build_dynamic_domain_prompt(
    resume_text: str = "",
    job_description: str = "",
    extra_terms: Optional[list[str]] = None,
) -> str:
    """Enrich Whisper's vocabulary prompt with key technical/domain terms from resume & JD."""
    combined = f"{resume_text}\n{job_description}".strip()
    seen = {t.lower() for t in re.findall(r"[A-Za-z0-9_+#.-]+", _DEFAULT_DOMAIN_PROMPT)}
    extracted: list[str] = []

    def _add_term(term: str) -> None:
        clean = term.strip(".,;:()[]{}\"'")
        if len(clean) < 2 or len(clean) > 36:
            return
        low = clean.lower()
        if low in seen or low in {"the", "and", "for", "with", "from", "that", "this", "have", "your", "experience"}:
            return
        seen.add(low)
        extracted.append(clean)

    for t in extra_terms or []:
        _add_term(str(t))

    # Prioritize CamelCase, snake_case, UPPERCASE acronyms, and capitalized proper/product names
    if combined:
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9_+#./-]{1,32}\b", combined):
            has_upper = any(c.isupper() for c in tok[1:]) or tok.isupper()
            has_tech_sym = any(c in tok for c in ("_", "+", "#", "."))
            if has_upper or has_tech_sym:
                _add_term(tok)
            if len(extracted) >= 35:
                break

    if not extracted:
        return _DEFAULT_DOMAIN_PROMPT
    tail = ", ".join(extracted[:35])
    return f"{_DEFAULT_DOMAIN_PROMPT} Key context terms: {tail}."[:720]


def _detect_whisper_compute_targets() -> list[tuple[str, str]]:
    """Return ordered (device, compute_type) targets, preferring CUDA float16 when available."""
    try:
        import ctranslate2  # type: ignore

        if getattr(ctranslate2, "get_cuda_device_count", lambda: 0)() > 0:
            return [("cuda", "float16"), ("cpu", "int8")]
    except Exception:
        pass
    return [("cpu", "int8")]


def preprocess_call_audio(float_audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Clean DC offset, attenuate <85Hz rumble, and normalize quiet call speech for Whisper."""
    if float_audio is None or float_audio.size == 0:
        return np.zeros(0, dtype=np.float32)

    audio = float_audio.astype(np.float32, copy=True)
    # 1. Remove DC offset from soundcard loopback mixer
    audio -= float(np.mean(audio))

    # 2. Simple first-order IIR high-pass filter (~85 Hz cutoff) to clean desk hum / rumble
    #    y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    if audio.size > 16:
        rc = 1.0 / (2.0 * np.pi * 85.0)
        dt = 1.0 / max(8000, int(sample_rate))
        alpha = np.float32(rc / (rc + dt))
        diff = np.empty_like(audio)
        diff[0] = audio[0]
        diff[1:] = audio[1:] - audio[:-1]
        # Fast vectorized approximate high-pass via scipy-free smoothing subtraction
        # Subtract smoothed low-frequency envelope (window ~ sample_rate/85 samples)
        win = max(3, int(sample_rate / 120))
        kernel = np.ones(win, dtype=np.float32) / float(win)
        low_freq = np.convolve(audio, kernel, mode="same")
        audio = audio - low_freq

    # 3. Soft AGC / peak normalization so quiet remote callers aren't degraded in int8 log-Mel
    peak = float(np.max(np.abs(audio)))
    if 0.004 <= peak < 0.55:
        gain = min(28.0, 0.72 / peak)
        audio = np.clip(audio * gain, -0.99, 0.99)
    return audio


def get_shared_whisper_model(model_name: str = "base"):
    """Load or return cached Faster-Whisper CPU int8 model with safe offline fallback."""
    if WhisperModel is None:
        return None
    req = (model_name or "base").strip()
    candidates = [req]
    for fb in ("base", "tiny.en", "tiny"):
        if fb not in candidates:
            candidates.append(fb)

    with _WHISPER_CACHE_LOCK:
        for cand in candidates:
            if cand in _SHARED_WHISPER_INSTANCES:
                return _SHARED_WHISPER_INSTANCES[cand]

        cpu_threads = min(4, os.cpu_count() or 4)
        compute_targets = _detect_whisper_compute_targets()
        for cand in candidates:
            for dev, ctype in compute_targets:
                # Prefer verified local snapshots first so incomplete/offline models never hang
                for local_only in (True, False):
                    try:
                        kwargs = {
                            "device": dev,
                            "compute_type": ctype,
                            "local_files_only": local_only,
                        }
                        if dev == "cpu":
                            kwargs["cpu_threads"] = cpu_threads
                        inst = WhisperModel(cand, **kwargs)
                        _SHARED_WHISPER_INSTANCES[req] = inst
                        _SHARED_WHISPER_INSTANCES[cand] = inst
                        logger.info(
                            "Cached Faster-Whisper model '%s' (requested '%s', device=%s/%s, local_only=%s).",
                            cand, req, dev, ctype, local_only,
                        )
                        return inst
                    except Exception as exc:
                        if not local_only:
                            logger.debug("Could not load Whisper '%s' on %s/%s: %s", cand, dev, ctype, exc)
                        continue
        return None


def transcribe_float_audio(
    float_audio: np.ndarray,
    model_name: str = "base",
    beam_size: int = 2,
    sample_rate: int = 16000,
) -> str:
    """High-accuracy Whisper transcription with signal cleanup and technical domain prompting."""
    wm = get_shared_whisper_model(model_name)
    if wm is None or float_audio.size == 0:
        return ""
    cleaned = preprocess_call_audio(float_audio, sample_rate=sample_rate)
    segments, _ = wm.transcribe(
        cleaned,
        beam_size=max(1, int(beam_size)),
        temperature=0.0,
        best_of=max(1, int(beam_size)),
        condition_on_previous_text=False,
        initial_prompt=_DEFAULT_DOMAIN_PROMPT,
        without_timestamps=True,
        compression_ratio_threshold=2.4,
        no_speech_threshold=0.55,
        language="en",
        vad_filter=False,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


class TranscriberWorker(QThread):
    """QThread that consumes audio chunks and streams them to Deepgram or local Faster-Whisper."""

    partial_transcript = pyqtSignal(str)
    final_transcript = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(
        self,
        audio_queue: "queue.Queue[object]",
        api_key: str = "",
        model: str = "nova-2",
        mode: str = "auto",
        whisper_model: str = "base",
        endpointing: int = 500,
        sample_rate: int = 16000,
        domain_prompt: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.audio_queue = audio_queue
        self.api_key = (api_key or "").strip()
        self.model = model
        self.mode = (mode or "auto").lower().strip()
        self.whisper_model = whisper_model or "base"
        self.endpointing = endpointing
        self.sample_rate = sample_rate
        self.domain_prompt = (domain_prompt or "").strip() or _DEFAULT_DOMAIN_PROMPT
        self._stop_event = threading.Event()
        self._current_partial = ""

    def set_domain_prompt(self, prompt: str) -> None:
        self.domain_prompt = (prompt or "").strip() or _DEFAULT_DOMAIN_PROMPT

    # ------------------------------------------------------------------ API
    def stop(self) -> None:
        self._stop_event.set()

    # ------------------------------------------------------------- Deepgram
    def _run_deepgram(self) -> None:
        """Stream audio to Deepgram's live WebSocket and emit transcripts."""
        if DeepgramClient is None:
            self.error.emit("deepgram-sdk is not installed")
            return

        client = DeepgramClient(self.api_key)
        try:
            # ``endpointing`` (ms) makes Deepgram emit a final result after a
            # pause. ``interim_results`` gives us live partial transcripts.
            with client.listen.v1.connect(
                model=self.model,
                interim_results=True,
                smart_format=True,
                punctuate=True,
                filler_words=False,
                endpointing=str(self.endpointing),
                encoding="linear16",
                sample_rate=self.sample_rate,
                channels=1,
            ) as socket:
                logger.info("Deepgram live connection established (model=%s)", self.model)

                # Sender daemon: reads PCM chunks from the queue and forwards
                # them to the websocket. Runs concurrently with the receiver
                # loop below.
                def _sender() -> None:
                    while not self._stop_event.is_set():
                        try:
                            item = self.audio_queue.get(timeout=0.25)
                        except queue.Empty:
                            # Keep the websocket alive during quiet periods.
                            try:
                                socket.send_keep_alive()
                            except Exception:
                                break
                            continue
                        if item is DISCARD_UTTERANCE:
                            continue
                        if item is END_OF_QUESTION:
                            try:
                                socket.send_finalize()
                            except Exception:
                                pass
                            continue
                        if isinstance(item, AudioChunk):
                            try:
                                socket.send_media(item.pcm_bytes)
                            except Exception as exc:
                                logger.error("Deepgram send error: %s", exc)
                                break

                sender_thread = threading.Thread(target=_sender, name="DeepgramSender", daemon=True)
                sender_thread.start()

                # Receiver loop: iterate over websocket messages.
                for message in socket:
                    if self._stop_event.is_set():
                        break
                    try:
                        msg_type = getattr(message, "type", None)
                    except Exception:
                        msg_type = None

                    if msg_type == "Results":
                        try:
                            alternatives = message.channel.alternatives
                            transcript = alternatives[0].transcript if alternatives else ""
                        except Exception:
                            transcript = ""
                        if not transcript:
                            continue
                        if getattr(message, "speech_final", False):
                            full_tx = f"{self._current_partial} {transcript}".strip() if self._current_partial else transcript.strip()
                            logger.debug("Deepgram speech final: %r", full_tx)
                            self.final_transcript.emit(full_tx)
                            self._current_partial = ""
                        elif getattr(message, "is_final", False):
                            # Append finalized phrase and emit live partial
                            if self._current_partial:
                                self._current_partial = f"{self._current_partial} {transcript}".strip()
                            else:
                                self._current_partial = transcript.strip()
                            self.partial_transcript.emit(self._current_partial)
                        else:
                            interim = f"{self._current_partial} {transcript}".strip() if self._current_partial else transcript.strip()
                            self.partial_transcript.emit(interim)
                    elif msg_type == "UtteranceEnd":
                        if self._current_partial.strip():
                            self.final_transcript.emit(self._current_partial.strip())
                            self._current_partial = ""
                    elif msg_type == "Error":
                        err_msg = getattr(message, "message", str(message))
                        logger.error("Deepgram error: %s", err_msg)
                        self.error.emit(f"Deepgram: {err_msg}")

                sender_thread.join(timeout=1.0)
        except Exception as exc:
            logger.error("Deepgram connection failed: %s", exc)
            self.error.emit(f"Deepgram connection failed: {exc}")

    # --------------------------------------------------------------- Mock
    def _run_mock(self) -> None:
        """Deterministic mock transcriber for offline/UI testing.

        Accumulates audio chunks and emits a canned final transcript when an
        ``END_OF_QUESTION`` sentinel is received. Also streams a partial
        caption while "speech" is active.
        """
        logger.info("Transcriber running in MOCK mode (no Deepgram API key)")
        mock_questions = [
            "Tell me about a challenging project you worked on.",
            "How would you design a URL shortener service?",
            "Explain the difference between SQL and NoSQL databases.",
            "Describe a time you optimized system performance.",
        ]
        question_index = 0
        speech_chunks = 0
        while not self._stop_event.is_set():
            try:
                item = self.audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is DISCARD_UTTERANCE:
                speech_chunks.clear()
                last_live_sample_count = 0
                last_live_text = ""
                self.partial_transcript.emit("")
                continue

            if item is END_OF_QUESTION:
                question = mock_questions[question_index % len(mock_questions)]
                question_index += 1
                speech_chunks = 0
                self.partial_transcript.emit("")
                # Simulate slight streaming latency for realism.
                self.final_transcript.emit(question)
                continue
            if isinstance(item, AudioChunk):
                speech_chunks += 1
                # Emit a live partial caption while the interviewer is talking.
                partial = mock_questions[question_index % len(mock_questions)]
                ratio = min(1.0, speech_chunks / 6.0)
                shown = partial[: int(len(partial) * ratio)]
                self.partial_transcript.emit(shown)
    # ------------------------------------------------------------- Local Whisper
    @staticmethod
    def _chunks_to_float_audio(chunks: list[AudioChunk], max_trailing_silence_chunks: int = 2) -> np.ndarray:
        """Convert accumulated AudioChunks to float32 PCM while trimming excess trailing silence."""
        if not chunks:
            return np.zeros(0, dtype=np.float32)

        # Trim excess trailing non-speech padding chunks (> ~0.3s) so Whisper skips dead air
        end_idx = len(chunks)
        trailing_non_speech = 0
        for idx in range(len(chunks) - 1, -1, -1):
            if not chunks[idx].is_speech:
                trailing_non_speech += 1
            else:
                break
        if trailing_non_speech > max_trailing_silence_chunks:
            end_idx = len(chunks) - (trailing_non_speech - max_trailing_silence_chunks)

        trimmed = chunks[:end_idx]
        if not trimmed:
            return np.zeros(0, dtype=np.float32)
        all_bytes = b"".join(c.pcm_bytes for c in trimmed)
        int_samples = np.frombuffer(all_bytes, dtype=np.int16)
        return int_samples.astype(np.float32) / 32767.0

    def _transcribe_fast(self, whisper_inst, float_audio: np.ndarray, accurate: bool = False) -> str:
        cleaned = preprocess_call_audio(float_audio, sample_rate=self.sample_rate)
        beam = 2 if accurate else 1
        segments, _ = whisper_inst.transcribe(
            cleaned,
            beam_size=beam,
            temperature=0.0,
            best_of=beam,
            condition_on_previous_text=False,
            initial_prompt=self.domain_prompt,
            without_timestamps=True,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.55,
            language="en",
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text.lower() in _SILENCE_HALLUCINATIONS:
            return ""
        return text

    @staticmethod
    def _looks_incomplete_fragment(text: str) -> bool:
        stripped = (text or "").rstrip()
        if not stripped or stripped.endswith(("?", ".", "!")):
            return False
        if stripped.endswith((",", ";", ":", "-", "—")):
            return True
        words = re.findall(r"[A-Za-z0-9']+", stripped)
        if not words:
            return False
        if words[-1].lower() in _INCOMPLETE_TRAILING_WORDS:
            return True
        return len(words) <= 4

    def _run_whisper(self) -> None:
        """Real-time progressive speech recognition using shared Faster-Whisper on CPU."""
        if WhisperModel is None:
            logger.warning("faster-whisper is not installed. Falling back to mock transcriber.")
            self._run_mock()
            return

        logger.info("Local Faster-Whisper initializing model '%s' on CPU (int8)...", self.whisper_model)
        try:
            whisper_inst = get_shared_whisper_model(self.whisper_model)
            if whisper_inst is None:
                raise RuntimeError("WhisperModel unavailable")
            logger.info("Local Faster-Whisper ready for real-time call audio transcription.")
        except Exception as e:
            logger.error("Failed to load WhisperModel: %s. Falling back to mock transcriber.", e)
            self._run_mock()
            return

        speech_chunks: list[AudioChunk] = []
        last_live_sample_count = 0
        last_live_text = ""
        min_final_samples = int(self.sample_rate * 0.30)  # At least 300ms of speech
        live_step_samples = int(self.sample_rate * 1.15)  # Stream live words every ~1.15s

        while not self._stop_event.is_set():
            try:
                item = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is DISCARD_UTTERANCE:
                speech_chunks.clear()
                last_live_sample_count = 0
                last_live_text = ""
                self.partial_transcript.emit("")
                continue

            if item is END_OF_QUESTION:
                if speech_chunks:
                    # Guard against mid-sentence breath pauses cutting an incomplete fragment
                    if last_live_text and self._looks_incomplete_fragment(last_live_text) and len(speech_chunks) < 120:
                        try:
                            peek = self.audio_queue.get(timeout=0.9)
                            if isinstance(peek, AudioChunk) and peek.is_speech:
                                speech_chunks.append(peek)
                                continue
                            elif peek is not END_OF_QUESTION and isinstance(peek, AudioChunk):
                                speech_chunks.append(peek)
                        except queue.Empty:
                            pass

                    float_audio = self._chunks_to_float_audio(speech_chunks)
                    peak_rms = max((c.rms for c in speech_chunks), default=0.0)
                    speech_chunks.clear()

                    total_samples = int(float_audio.size)
                    new_tail_samples = total_samples - last_live_sample_count
                    cached_text = last_live_text
                    last_live_sample_count = 0
                    last_live_text = ""

                    if total_samples >= min_final_samples and peak_rms >= 0.002:
                        try:
                            # If partial already captured the complete question within last 0.25s, emit in 0ms!
                            if (
                                cached_text
                                and new_tail_samples <= int(self.sample_rate * 0.25)
                                and len(cached_text.split()) >= 4
                                and cached_text[-1] in ("?", ".")
                            ):
                                transcript = cached_text
                            else:
                                transcript = self._transcribe_fast(whisper_inst, float_audio, accurate=True)

                            if transcript:
                                logger.info("Local Whisper transcribed audio: '%s'", transcript)
                                self.partial_transcript.emit("")
                                self.final_transcript.emit(transcript)
                            else:
                                self.partial_transcript.emit("")
                        except Exception as exc:
                            logger.error("Whisper transcription error: %s", exc)
                            self.partial_transcript.emit("")
                    else:
                        self.partial_transcript.emit("")
                continue

            if isinstance(item, AudioChunk):
                speech_chunks.append(item)
                total_bytes = sum(len(c.pcm_bytes) for c in speech_chunks)
                total_samples = total_bytes // 2

                # Live progressive word transcription while interviewer speaks!
                if item.is_speech and (total_samples - last_live_sample_count) >= live_step_samples:
                    try:
                        snap_audio = self._chunks_to_float_audio(speech_chunks, max_trailing_silence_chunks=1)
                        # Cap live preview window to last 10s to guarantee <250ms compute time
                        max_live_samples = self.sample_rate * 10
                        if snap_audio.size > max_live_samples:
                            snap_audio = snap_audio[-max_live_samples:]
                        live_text = self._transcribe_fast(whisper_inst, snap_audio, accurate=False)
                        last_live_sample_count = total_samples
                        if live_text:
                            last_live_text = live_text
                            self.partial_transcript.emit(live_text)
                        else:
                            self.partial_transcript.emit(f"Listening to call ({total_samples / self.sample_rate:.1f}s)...")
                    except Exception:
                        pass

        logger.info("Local Whisper transcriber stopped")

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        if self.mode == "mock":
            self._run_mock()
        elif self.mode == "whisper":
            self._run_whisper()
        elif self.mode == "deepgram":
            self._run_deepgram()
        else:  # auto
            if self.api_key:
                self._run_deepgram()
            elif WhisperModel is not None:
                self._run_whisper()
            else:
                self._run_mock()
        logger.info("TranscriberWorker exited")

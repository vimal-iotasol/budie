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
import threading
import time
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal

try:
    from .audio_capture import END_OF_QUESTION, AudioChunk
except ImportError:
    from src.audio_capture import END_OF_QUESTION, AudioChunk

logger = logging.getLogger(__name__)

try:
    from deepgram import DeepgramClient
except Exception:  # pragma: no cover
    DeepgramClient = None  # type: ignore[assignment]

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover
    WhisperModel = None  # type: ignore[assignment]

import numpy as np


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
        whisper_model: str = "tiny.en",
        endpointing: int = 1000,
        sample_rate: int = 16000,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.audio_queue = audio_queue
        self.api_key = (api_key or "").strip()
        self.model = model
        self.mode = (mode or "auto").lower().strip()
        self.whisper_model = whisper_model or "tiny.en"
        self.endpointing = endpointing
        self.sample_rate = sample_rate
        self._stop_event = threading.Event()
        self._current_partial = ""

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
    def _run_whisper(self) -> None:
        """Local speech recognition using faster-whisper on captured PCM audio chunks."""
        if WhisperModel is None:
            logger.warning("faster-whisper is not installed. Falling back to mock transcriber.")
            self._run_mock()
            return

        logger.info("Local Faster-Whisper initializing model '%s' on CPU (int8)...", self.whisper_model)
        try:
            import os
            cpu_threads = min(4, os.cpu_count() or 4)
            whisper_inst = WhisperModel(self.whisper_model, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
            logger.info("Local Faster-Whisper ready for live call/media audio transcription (threads=%d).", cpu_threads)
        except Exception as e:
            logger.error("Failed to load WhisperModel: %s. Falling back to mock transcriber.", e)
            self._run_mock()
            return

        speech_pcm_buffer: list[bytes] = []
        speech_chunks = 0

        while not self._stop_event.is_set():
            try:
                item = self.audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if item is END_OF_QUESTION:
                if speech_pcm_buffer:
                    all_bytes = b"".join(speech_pcm_buffer)
                    speech_pcm_buffer.clear()
                    speech_chunks = 0
                    int_samples = np.frombuffer(all_bytes, dtype=np.int16)
                    float_audio = int_samples.astype(np.float32) / 32767.0
                    if float_audio.size >= int(self.sample_rate * 0.35):  # At least 350ms of audio
                        try:
                            self.partial_transcript.emit("Transcribing audio...")
                            segments, _ = whisper_inst.transcribe(
                                float_audio,
                                beam_size=1,
                                temperature=0.0,
                                best_of=1,
                                condition_on_previous_text=False,
                                compression_ratio_threshold=2.4,
                                language="en",
                                vad_filter=False,  # Audio is already pre-filtered by AudioCaptureWorker; disabling secondary VAD prevents cutting off trailing speech and saves ~400ms CPU latency
                            )
                            transcript = " ".join(seg.text.strip() for seg in segments).strip()
                            if transcript:
                                logger.info("Local Whisper transcribed audio: '%s'", transcript)
                                self.partial_transcript.emit("")
                                self.final_transcript.emit(transcript)
                            else:
                                self.partial_transcript.emit("")
                        except Exception as exc:
                            logger.error("Whisper transcription error: %s", exc)
                            self.partial_transcript.emit("")
                continue

            if isinstance(item, AudioChunk):
                # Always append all chunks (both speech and trailing padding) so the end of the sentence is preserved
                speech_pcm_buffer.append(item.pcm_bytes)
                speech_chunks += 1
                if speech_chunks % 4 == 0:
                    self.partial_transcript.emit(f"Listening to call/media ({speech_chunks * 0.25:.1f}s)...")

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

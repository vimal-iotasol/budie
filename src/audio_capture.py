"""System audio loopback capture with RMS-based Voice Activity Detection.

Captures system output audio (the interviewer's voice) using the ``soundcard``
library's loopback channel, chunks it into fixed-duration frames, runs a
lightweight RMS energy VAD, and pushes speech segments onto a thread-safe
``queue.Queue`` for downstream transcription.

A sentinel ``END_OF_QUESTION`` token is placed on the queue when a sustained
silence is detected after speech, signalling that the question has ended and
the transcription/LLM pipeline should trigger.

When no loopback audio device is available, the worker falls back to a
simulated idle loop so the application can still start.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

try:
    import soundcard as sc
except Exception:  # pragma: no cover - soundcard is optional at import time
    sc = None

logger = logging.getLogger(__name__)

# Sentinel objects placed on the queue
END_OF_QUESTION = object()
DISCARD_UTTERANCE = object()


@dataclass
class AudioChunk:
    """A chunk of PCM audio bytes plus its RMS energy and speech flag."""

    pcm_bytes: bytes
    rms: float
    is_speech: bool = True
    timestamp: float = 0.0


def list_audio_devices() -> list[dict[str, str | bool]]:
    """Enumerate all available output devices and their loopback capture interfaces."""
    devices: list[dict[str, str | bool]] = []
    if sc is None:
        return devices

    try:
        def_spk_name = sc.default_speaker().name
    except Exception:
        def_spk_name = ""

    try:
        for spk in sc.all_speakers():
            is_def = (spk.name == def_spk_name)
            devices.append({
                "id": str(spk.name),
                "name": str(spk.name),
                "is_default": is_def,
                "type": "output_loopback",
            })
    except Exception as exc:
        logger.warning("Error enumerating audio output devices: %s", exc)

    return devices


list_audio_loopback_devices = list_audio_devices


class AudioCaptureWorker(threading.Thread):
    """Background thread that captures system loopback audio and applies VAD."""

    END_OF_QUESTION = "END_OF_QUESTION"

    def __init__(
        self,
        audio_queue: Optional["queue.Queue[object]"] = None,
        sample_rate: int = 16000,
        frame_duration: float = 0.15,
        silence_duration: float = 1.25,
        rms_threshold: float = 0.005,
        device_name: Optional[str] = None,
        on_rms: Optional[Callable[[float], None]] = None,
        on_end_of_question: Optional[Callable[[], None]] = None,
        simulate_if_unavailable: bool = True,
        max_utterance_seconds: float = 22.0,
    ) -> None:
        super().__init__(name="AudioCaptureWorker", daemon=True)
        self.audio_queue = audio_queue if audio_queue is not None else queue.Queue()
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration
        self.silence_duration = silence_duration
        self.rms_threshold = rms_threshold
        self.device_name = device_name
        self.on_rms = on_rms
        self.on_end_of_question = on_end_of_question
        self.simulate_if_unavailable = simulate_if_unavailable
        self.max_utterance_seconds = max_utterance_seconds

        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._speaking = False
        self._silence_start: Optional[float] = None
        self._utterance_start: Optional[float] = None
        self._last_speech_time: float = 0.0
        self._noise_floor: float = 0.0
        self._speech_peak: float = 0.0
        self._clean_interviewer_frames: int = 0
        self._mic_rms: float = 0.0
        self._mic_noise_floor: float = 0.0
        self._last_mic_active_time: float = 0.0
        self._is_simulated = False
        self._pre_speech_buffer: list[AudioChunk] = []
        self._recent_chunks: list[AudioChunk] = []
        self._max_recent_seconds: float = 45.0

    # ------------------------------------------------------------------ API
    def stop(self) -> None:
        """Signal the capture loop to terminate."""
        self._stop_event.set()

    def pause_capture(self) -> None:
        self._paused.set()
        self._speaking = False
        self._silence_start = None
        self._utterance_start = None
        self._speech_peak = 0.0
        self._clean_interviewer_frames = 0
        self._pre_speech_buffer.clear()
        self._recent_chunks.clear()
        self.audio_queue.put(DISCARD_UTTERANCE)

    def resume_capture(self) -> None:
        self._paused.clear()

    def flush_current_utterance(self) -> bool:
        """Immediately emit END_OF_QUESTION if an utterance is currently buffered."""
        if not self._speaking and self._clean_interviewer_frames == 0:
            return False
        self._speaking = False
        self._silence_start = None
        self._utterance_start = None
        self._speech_peak = 0.0
        self._clean_interviewer_frames = 0
        self.audio_queue.put(END_OF_QUESTION)
        if self.on_end_of_question:
            try:
                self.on_end_of_question()
            except Exception:
                pass
        return True

    def get_recent_speech_audio(self) -> np.ndarray:
        """Return concatenated float32 audio samples of recent speech."""
        if not self._recent_chunks:
            return np.zeros(0, dtype=np.float32)
        all_pcm = b"".join([c.pcm_bytes for c in self._recent_chunks])
        int_samples = np.frombuffer(all_pcm, dtype=np.int16)
        return int_samples.astype(np.float32) / 32767.0

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def is_simulated(self) -> bool:
        return self._is_simulated

    @property
    def is_capturing(self) -> bool:
        return not self._stop_event.is_set() and not self._paused.is_set()

    # --------------------------------------------------------------- helper
    def resolve_loopback_mic(self):
        """Return a soundcard microphone capturing the speaker loopback."""
        if sc is None:
            return None

        if self.device_name:
            try:
                mic = sc.get_microphone(id=str(self.device_name), include_loopback=True)
                if mic:
                    logger.info("Using configured loopback device: %s", mic.name)
                    return mic
            except Exception as exc:
                logger.warning("Could not load device %r: %s", self.device_name, exc)

        try:
            default_speaker = sc.default_speaker()
            mic = sc.get_microphone(id=str(default_speaker.name), include_loopback=True)
            if mic:
                logger.info("Using default speaker loopback: %s", default_speaker.name)
                return mic
        except Exception as exc:
            logger.warning("Default speaker loopback unavailable: %s", exc)

        try:
            loopbacks = [m for m in sc.all_microphones(include_loopback=True) if getattr(m, "isloopback", False)]
            if loopbacks:
                logger.info("Selected first loopback device: %s", loopbacks[0].name)
                return loopbacks[0]
        except Exception as exc:
            logger.warning("Searching loopback devices failed: %s", exc)

        return None

    @staticmethod
    def _compute_rms(samples: np.ndarray) -> float:
        """Compute RMS energy of a float32 numpy array in [-1, 1]."""
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))

    def _process_frame(self, data: np.ndarray, mic_rms: Optional[float] = None) -> None:
        """Run VAD on a single audio frame and suppress candidate self-voice / mic bleed."""
        if self._paused.is_set():
            return
        if data.ndim > 1:
            data = data.mean(axis=1)
        rms = self._compute_rms(data)

        if self.on_rms:
            try:
                self.on_rms(rms)
            except Exception:
                pass

        current_time = time.monotonic()

        # Check physical mic activity to detect candidate speaking (headset sidetone / speaker communications bleed)
        cur_mic_rms = self._mic_rms if mic_rms is None else float(mic_rms)
        mic_active_thresh = max(0.008, self._mic_noise_floor * 3.0)
        is_mic_speaking_now = (cur_mic_rms >= mic_active_thresh) and (cur_mic_rms >= rms * 0.65)
        if is_mic_speaking_now:
            self._last_mic_active_time = current_time

        in_self_voice_hangover = (
            self._last_mic_active_time > 0.0
            and (current_time - self._last_mic_active_time) < 0.35
            and rms < max(0.035, cur_mic_rms * 1.4)
        )
        is_self_voice = is_mic_speaking_now or in_self_voice_hangover

        if is_self_voice:
            # Candidate is speaking: suppress loopback sidetone so own voice is NOT picked as input
            if self._speaking:
                logger.debug(
                    "Suppressing candidate self-voice sidetone (mic_rms=%.4f, loopback_rms=%.4f)",
                    cur_mic_rms, rms,
                )
                if self._clean_interviewer_frames >= 3:
                    # Interviewer already finished a real turn before candidate started answering
                    self.audio_queue.put(END_OF_QUESTION)
                    if self.on_end_of_question:
                        try:
                            self.on_end_of_question()
                        except Exception:
                            pass
                else:
                    # Only brief sidetone bleed occurred; discard buffered chunks cleanly
                    self.audio_queue.put(DISCARD_UTTERANCE)
                self._speaking = False
                self._silence_start = None
                self._utterance_start = None
                self._speech_peak = 0.0
                self._clean_interviewer_frames = 0
            self._pre_speech_buffer.clear()
            return

        pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
        pcm_bytes = pcm.tobytes()

        # Adaptive VAD thresholds handle both low-volume call audio and line/comfort noise cleanly
        min_sensitivity = 0.0022
        if self._speaking:
            # Hysteresis drop-off threshold: trigger silence once voice drops cleanly toward line noise
            noise_gate = max(min_sensitivity, self._noise_floor * 2.0)
            peak_gate = self._speech_peak * 0.15 if self._speech_peak > 0 else 0.0
            offset_thresh = max(noise_gate, min(self.rms_threshold, max(noise_gate, peak_gate)))
            is_speech = rms >= offset_thresh
        else:
            # Onset threshold adapts down safely for quiet loopback calls while ignoring digital silence
            if self._noise_floor > 0.0:
                onset_thresh = max(min_sensitivity, min(self.rms_threshold, max(self.rms_threshold * 0.4, self._noise_floor * 2.8)))
            else:
                onset_thresh = max(min_sensitivity, min(self.rms_threshold, 0.0045))
            is_speech = rms >= onset_thresh

        if is_speech:
            if not self._speaking:
                logger.debug("Speech started (rms=%.4f, peak=%.4f)", rms, self._speech_peak)
                self._utterance_start = current_time
                self._speech_peak = rms
                self._clean_interviewer_frames = 0
                # Flush rolling pre-speech buffer so initial consonants and syllables are never clipped
                for pre_chunk in self._pre_speech_buffer:
                    self._recent_chunks.append(pre_chunk)
                    self.audio_queue.put(pre_chunk)
                self._pre_speech_buffer.clear()
            else:
                self._speech_peak = max(self._speech_peak * 0.96, rms)
            self._speaking = True
            self._clean_interviewer_frames += 1
            self._last_speech_time = current_time
            self._silence_start = None
            chunk = AudioChunk(pcm_bytes=pcm_bytes, rms=rms, is_speech=True, timestamp=current_time)
            self._recent_chunks.append(chunk)
            cutoff = current_time - self._max_recent_seconds
            self._recent_chunks = [c for c in self._recent_chunks if c.timestamp >= cutoff]
            self.audio_queue.put(chunk)

            # Max continuous utterance guard: emit a clean boundary on long questions without pauses
            if (
                self._utterance_start is not None
                and self.max_utterance_seconds > 0
                and (current_time - self._utterance_start) >= self.max_utterance_seconds
            ):
                logger.debug("Max utterance duration (%.1fs) reached; flushing question boundary", self.max_utterance_seconds)
                self._speaking = False
                self._silence_start = None
                self._utterance_start = None
                self._speech_peak = 0.0
                self._clean_interviewer_frames = 0
                self.audio_queue.put(END_OF_QUESTION)
                if self.on_end_of_question:
                    try:
                        self.on_end_of_question()
                    except Exception:
                        pass
        else:
            # Update noise floor smoothly during non-speech intervals
            if rms > 0.0:
                if self._noise_floor == 0.0:
                    self._noise_floor = min(rms, 0.01)
                else:
                    alpha = 0.15 if rms < self._noise_floor else 0.05
                    self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * min(rms, 0.015)

            if self._speaking:
                # Retain trailing audio chunks during the silence-detection window so fading endings aren't lost
                chunk = AudioChunk(pcm_bytes=pcm_bytes, rms=rms, is_speech=False, timestamp=current_time)
                self._recent_chunks.append(chunk)
                cutoff = current_time - self._max_recent_seconds
                self._recent_chunks = [c for c in self._recent_chunks if c.timestamp >= cutoff]
                self.audio_queue.put(chunk)
                if self._silence_start is None:
                    self._silence_start = current_time
                elif current_time - self._silence_start >= self.silence_duration:
                    logger.debug("End of question after %.2fs silence", self.silence_duration)
                    self._speaking = False
                    self._silence_start = None
                    self._utterance_start = None
                    self._speech_peak = 0.0
                    self._clean_interviewer_frames = 0
                    self.audio_queue.put(END_OF_QUESTION)
                    if self.on_end_of_question:
                        try:
                            self.on_end_of_question()
                        except Exception:
                            pass
            else:
                # Keep small pre-speech ring buffer (~450ms) and rolling recent audio for on-demand call triggers
                pre_chunk = AudioChunk(pcm_bytes=pcm_bytes, rms=rms, is_speech=False, timestamp=current_time)
                self._pre_speech_buffer.append(pre_chunk)
                if len(self._pre_speech_buffer) > 3:
                    self._pre_speech_buffer.pop(0)
                self._recent_chunks.append(pre_chunk)
                cutoff = current_time - self._max_recent_seconds
                self._recent_chunks = [c for c in self._recent_chunks if c.timestamp >= cutoff]

    def _start_mic_monitor(self) -> None:  # pragma: no cover - hardware-dependent
        """Passive local-microphone RMS energy monitor to suppress user's own voice sidetone."""
        if sc is None:
            return

        def _monitor() -> None:
            frames = max(256, int(self.sample_rate * self.frame_duration))
            while not self._stop_event.is_set():
                try:
                    mic = sc.default_microphone()
                    if mic is None or getattr(mic, "isloopback", False):
                        time.sleep(2.0)
                        continue
                    with mic.recorder(samplerate=self.sample_rate, channels=1) as rec:
                        while not self._stop_event.is_set():
                            if self._paused.is_set():
                                self._mic_rms = 0.0
                                time.sleep(0.1)
                                continue
                            data = rec.record(numframes=frames)
                            arr = np.asarray(data)
                            if arr.ndim > 1:
                                arr = arr.mean(axis=1)
                            m_rms = self._compute_rms(arr)
                            self._mic_rms = m_rms
                            if m_rms > 0.0 and m_rms < max(0.012, self._mic_noise_floor * 2.2):
                                if self._mic_noise_floor == 0.0:
                                    self._mic_noise_floor = min(m_rms, 0.01)
                                else:
                                    self._mic_noise_floor = 0.9 * self._mic_noise_floor + 0.1 * min(m_rms, 0.012)
                except Exception as exc:
                    logger.debug("Physical mic monitor unavailable/retrying: %s", exc)
                    self._mic_rms = 0.0
                    time.sleep(1.5)

        threading.Thread(target=_monitor, name="LocalMicSelfVoiceGate", daemon=True).start()

    # ------------------------------------------------------------------ run
    def run(self) -> None:  # pragma: no cover - hardware-dependent
        """Main capture loop with automatic default-device switch detection."""
        logger.info("AudioCaptureWorker starting (rate=%dHz, frame=%.2fs)", self.sample_rate, self.frame_duration)
        self._start_mic_monitor()
        frames_per_block = max(256, int(self.sample_rate * self.frame_duration))
        last_device_check = time.monotonic()

        while not self._stop_event.is_set():
            mic = self.resolve_loopback_mic()
            if mic is None:
                if self.simulate_if_unavailable:
                    logger.warning("No audio device available. Running in simulated audio mode.")
                    self._is_simulated = True
                    self._run_simulated_loop()
                else:
                    logger.error("No audio device found and simulation disabled.")
                return

            active_mic_name = getattr(mic, "name", "")
            try:
                with mic.recorder(samplerate=self.sample_rate, channels=1) as recorder:
                    while not self._stop_event.is_set():
                        if self._paused.is_set():
                            time.sleep(0.1)
                            continue
                        # If auto-selecting default speaker, detect if user switched headphones/speakers
                        now = time.monotonic()
                        if not self.device_name and not self._speaking and (now - last_device_check) >= 4.0:
                            last_device_check = now
                            try:
                                cur_def = sc.default_speaker().name
                                if cur_def and cur_def != active_mic_name:
                                    logger.info("Default output device changed (%s -> %s); switching loopback capture.", active_mic_name, cur_def)
                                    break
                            except Exception:
                                pass
                        try:
                            data = recorder.record(numframes=frames_per_block)
                        except Exception as exc:
                            logger.warning("Audio record interrupted (%s); retrying loopback device...", exc)
                            time.sleep(0.2)
                            break
                        self._process_frame(np.asarray(data))
            except Exception as exc:
                logger.error("Audio capture loop error: %s", exc)
                time.sleep(0.5)
        logger.info("AudioCaptureWorker stopped")

    def _run_simulated_loop(self) -> None:
        """Idle loop when no real audio hardware is available."""
        while not self._stop_event.is_set():
            if self._paused.is_set():
                time.sleep(0.1)
                continue
            time.sleep(self.frame_duration)
            if self.on_rms:
                try:
                    self.on_rms(0.002)
                except Exception:
                    pass


# Backward-compatible alias.
AudioCaptureThread = AudioCaptureWorker


def list_audio_loopback_devices() -> list[str]:
    """Return names of all audio output devices that support loopback capture.

    These are speakers/headsets whose output can be captured for analyzing
    ongoing calls, videos, or any media playing through the device.
    """
    if sc is None:
        return []
    names: list[str] = []
    try:
        for mic in sc.all_microphones(include_loopback=True):
            if getattr(mic, "isloopback", False):
                names.append(mic.name)
    except Exception as exc:
        logger.warning("Failed to enumerate loopback devices: %s", exc)
    return names

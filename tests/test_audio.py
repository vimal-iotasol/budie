"""Audio loopback device verification script.

Lists all available speakers and their loopback channels, then opens the
default speaker's loopback microphone and prints live RMS volume levels for
~5 seconds. Use this to confirm system audio capture works before running
the full application.

Usage:
    python -m tests.test_audio
"""

from __future__ import annotations

import sys
import time

import numpy as np

try:
    import soundcard as sc
except ImportError:
    print("ERROR: soundcard is not installed. Run: pip install soundcard")
    sys.exit(1)


def list_devices() -> None:
    print("=== Speakers (output devices) ===")
    for speaker in sc.all_speakers():
        is_default = speaker.name == sc.default_speaker().name
        marker = " [DEFAULT]" if is_default else ""
        print(f"  {speaker.name}{marker}")

    print("\n=== Microphones (input devices) ===")
    for mic in sc.all_microphones(include_loopback=True):
        is_default = mic.name == sc.default_speaker().name
        marker = " [loopback of default speaker]" if is_default else ""
        print(f"  {mic.name}{marker}")


def monitor_loopback(duration: float = 5.0, sample_rate: int = 16000) -> None:
    print(f"\n=== Monitoring default speaker loopback for {duration}s ===")
    speaker = sc.default_speaker()
    print(f"Speaker: {speaker.name}")

    mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
    block = int(sample_rate * 0.25)  # 250ms blocks

    try:
        with mic.recorder(samplerate=sample_rate, channels=1) as recorder:
            start = time.monotonic()
            while time.monotonic() - start < duration:
                data = recorder.record(numframes=block)
                arr = np.asarray(data)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                rms = float(np.sqrt(np.mean(np.square(arr.astype(np.float64))))) if arr.size else 0.0
                bar = "#" * min(40, int(rms * 1000))
                print(f"  RMS={rms:.4f}  |{bar}")
    except Exception as exc:
        print(f"ERROR capturing loopback: {exc}")
        print("Hint: On Windows, ensure a speaker is set as the default output device.")
        sys.exit(1)

    print("\nLoopback capture OK — system audio is being captured.")


if __name__ == "__main__":
    list_devices()
    monitor_loopback()

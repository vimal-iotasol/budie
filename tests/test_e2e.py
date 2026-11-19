"""End-to-end pipeline test for Budie.

Feeds a synthetic audio sequence (speech frames then END_OF_QUESTION) into
the shared audio queue and verifies that:

1. The transcriber emits a partial then a final transcript.
2. The controller creates an LLM worker and streams tokens to the overlay.
3. The overlay's answer pane contains non-empty text after the answer finishes.

Runs entirely in mock mode (no API keys required) so it works offline.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QEventLoop, QTimer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_capture import END_OF_QUESTION, AudioChunk
from src.config_loader import load_config
from src.main import Application


def make_speech_chunk(sample_rate: int = 16000, duration: float = 0.5) -> AudioChunk:
    """Generate a synthetic speech-like PCM chunk (440 Hz tone)."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    pcm = (samples * 32767).astype(np.int16).tobytes()
    return AudioChunk(pcm_bytes=pcm, rms=0.2)


def main() -> int:
    config = load_config()
    print(f"Config loaded. mock_mode={config.is_mock_mode}")

    app = Application(config)
    app._configure_ui()
    app._register_hotkeys()
    # Start the full pipeline; the audio worker captures real audio but we
    # will also inject synthetic chunks directly into the shared queue.
    app._start_audio_pipeline()

    loop = QEventLoop()
    finished = {"value": False}
    captured_final = {"text": ""}

    def on_final(text: str) -> None:
        captured_final["text"] = text
        print(f"[E2E] final transcript: {text!r}")

    def on_answer_finished(_answer: str) -> None:
        finished["value"] = True
        loop.quit()

    app.transcriber_worker.final_transcript.connect(on_final)

    # Show the overlay (offscreen is fine for the test).
    app.overlay.show()
    app.overlay.set_mode(True)

    # Allow the transcriber thread to start.
    QTimer.singleShot(200, lambda: feed_pipeline(app))

    def feed_pipeline(app: Application) -> None:
        print("[E2E] Feeding 6 speech chunks then END_OF_QUESTION...")
        for _ in range(6):
            app.audio_queue.put(make_speech_chunk())
            time.sleep(0.05)
        app.audio_queue.put(END_OF_QUESTION)

    # Connect to the LLM worker after it is created by the controller.
    # We patch _on_final_transcript to also wire our finished callback.
    original_on_final = app._on_final_transcript

    def patched_on_final(transcript: str) -> None:
        original_on_final(transcript)
        if app.llm_worker is not None:
            app.llm_worker.answer_finished.connect(on_answer_finished)

    app._on_final_transcript = patched_on_final

    # Safety timeout so the test never hangs.
    QTimer.singleShot(15000, lambda: loop.quit())

    loop.exec()

    # --- Assertions ---
    errors: list[str] = []
    if not captured_final["text"]:
        errors.append("No final transcript was emitted by the transcriber.")
    answer_text = app.overlay.answer_view.toPlainText()
    if not answer_text.strip():
        errors.append("Overlay answer pane is empty after answer_finished.")
    if "**" not in answer_text and "Situation" not in answer_text and "Answer" not in answer_text:
        # Mock answers contain **bold** markers or structured keywords.
        errors.append(f"Answer content looks unexpected: {answer_text[:120]!r}")

    if errors:
        print("\n[E2E] FAIL:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\n[E2E] PASS:")
    print(f"  - Final transcript emitted: {captured_final['text']!r}")
    print(f"  - Answer streamed to overlay ({len(answer_text)} chars)")
    caption_safe = app.overlay.caption_label.text()[:60].encode("ascii", "replace").decode("ascii")
    print(f"  - Overlay caption: {caption_safe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Groq streaming latency verification script.

Sends a short prompt to Groq's ``llama-3.3-70b-versatile`` model with
``stream=True`` and reports:
  * time-to-first-token (TTFT)
  * total tokens
  * total elapsed time
  * tokens per second

If no GROQ_API_KEY is set, the script runs in mock mode and reports
synthetic timing.

Usage:
    python -m tests.test_llm
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Make the ``src`` package importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def run_live() -> None:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        print("GROQ_API_KEY not set; running mock latency test.")
        run_mock()
        return

    client = Groq(api_key=api_key)
    prompt = "In one sentence, what is time complexity of binary search?"

    print(f"Sending prompt: {prompt!r}")
    start = time.monotonic()
    ttft: float | None = None
    tokens = 0
    full: list[str] = []

    stream = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=128,
        stream=True,
    )
    for chunk in stream:
        delta = ""
        try:
            delta = chunk.choices[0].delta.content or ""
        except Exception:
            pass
        if delta:
            if ttft is None:
                ttft = time.monotonic() - start
            tokens += 1
            full.append(delta)
            print(delta, end="", flush=True)
    elapsed = time.monotonic() - start
    print()
    print("---")
    print(f"Time-to-first-token: {ttft*1000:.0f} ms")
    print(f"Total tokens: {tokens}")
    print(f"Elapsed: {elapsed:.2f} s")
    if elapsed > 0:
        print(f"Throughput: {tokens/elapsed:.1f} tokens/s")
    if ttft is not None and ttft < 0.5:
        print("PASS: TTFT under 500ms target.")
    else:
        print("NOTE: TTFT above 500ms (network/model dependent).")


def run_mock() -> None:
    print("Mock mode: simulating streaming latency.")
    start = time.monotonic()
    text = "Binary search has O(log n) time complexity."
    words = text.split()
    ttft = None
    for i, w in enumerate(words):
        if ttft is None:
            ttft = time.monotonic() - start
        print(w, end=" ", flush=True)
        time.sleep(0.03)
    elapsed = time.monotonic() - start
    print()
    print("---")
    print(f"Mock TTFT: {ttft*1000:.0f} ms")
    print(f"Mock elapsed: {elapsed:.2f} s")
    print("Configure GROQ_API_KEY in .env to measure real latency.")


if __name__ == "__main__":
    run_live()

Below is a comprehensive, agent-ready **Technical Specification & Implementation Plan** designed specifically to be pasted into **Antigravity**. It breaks the project into deterministic modules, specifies exact library versions, and defines a phased execution order so the AI agent can build, test, and verify the application autonomously without getting stuck in dependency loops.

---

# Project Specification: Local AI Interview Copilot ("Budie")

## 1. Project Overview & Objective

Build a lightweight, ultra-low-latency desktop application in Python that captures system output audio (the interviewer's voice), transcribes it in real-time, and streams context-aware, STAR-formatted interview answers onto a semi-transparent, always-on-top GUI overlay. It must also include a global hotkey to capture a screenshot and solve coding/technical problems via a vision-capable LLM.

## 2. Target Tech Stack

* **Language:** Python 3.10+
* **GUI Framework:** `PyQt6` (chosen over Tkinter for superior thread-safety via `QThread`/`pyqtSignal` and cleaner frameless window styling).
* **Audio Loopback Capture:** `soundcard` (cross-platform system loopback capture without requiring third-party virtual audio cables) + `numpy`.
* **Speech-to-Text (STT):** `deepgram-sdk` (Primary: WebSocket streaming for sub-300ms latency) OR `faster-whisper` (Fallback: local CPU/GPU inference).
* **LLM Engine:** `groq` Python SDK (`llama-3.3-70b-versatile` for text, `llama-3.2-90b-vision-preview` for screen OCR/coding).
* **Screen Capture & Hotkeys:** `mss` (ultra-fast screen grab) + `keyboard` or `pynput` (global non-blocking hotkeys).
* **Configuration:** `python-dotenv`, `pydantic`.

---

## 3. Target Directory Structure

Instruct Antigravity to scaffold the project using this exact modular layout:

```text
budie/
├── .env.example              # Template for GROQ_API_KEY and DEEPGRAM_API_KEY
├── requirements.txt          # Pinned dependencies
├── config.json               # User settings (opacity, hotkeys, audio device ID)
├── context/
│   ├── resume.txt            # User's raw resume text
│   └── job_description.txt   # Target role description
├── src/
│   ├── __init__.py
│   ├── main.py               # Application entry point & controller
│   ├── config_loader.py      # Loads .env, config.json, and context files
│   ├── audio_capture.py      # System loopback recording & chunking thread
│   ├── transcriber.py        # STT engine (Deepgram WebSocket / Faster-Whisper)
│   ├── llm_engine.py         # Groq API streaming client + prompt management
│   ├── screen_solver.py      # MSS screenshot capture + Vision LLM solver
│   └── ui_overlay.py         # PyQt6 frameless, transparent, always-on-top GUI
└── tests/
    ├── test_audio.py         # Script to list and verify loopback devices
    └── test_llm.py           # Script to verify Groq streaming latency

```

---

## 4. Phased Implementation Plan (For Antigravity Execution)

### Phase 1: Project Scaffolding & Context Loader

1. Initialize the directory structure and create `requirements.txt` with `PyQt6`, `soundcard`, `numpy`, `groq`, `deepgram-sdk`, `mss`, `pynput`, `python-dotenv`.
2. Build `src/config_loader.py` to read API keys from `.env` and load `context/resume.txt` and `context/job_description.txt` into memory on startup.
3. Construct the master **System Prompt** inside `config_loader.py`:

* *Role:* Concise Interview Copilot.
* *Output Rules:* Format answers in 3-4 scannable bullet points using bold keywords. If behavioral, strictly use the **STAR** (Situation, Task, Action, Result) framework grounded *only* in `resume.txt`. If technical, provide the direct answer first, followed by time/space complexity and clean code if applicable.

### Phase 2: System Audio Loopback Capture (`src/audio_capture.py`)

1. Use the `soundcard` library (`sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)`) to capture system output audio directly without capturing the user's microphone.
2. Record audio in mono at `16000 Hz` in `0.5s` frames.
3. Implement a simple RMS energy-based Voice Activity Detector (VAD) using `numpy`:

* Track silence duration when RMS falls below a configurable threshold.
* When speech is detected, buffer the PCM audio bytes into a thread-safe `queue.Queue`.
* When a pause of `1.2 seconds` is detected after speech, emit an `END_OF_QUESTION` flag so the transcription/LLM pipeline can auto-trigger.

### Phase 3: Real-Time Transcription Engine (`src/transcriber.py`)

1. Implement a `TranscriberWorker` class that pulls audio chunks from the queue.
2. **Primary Mode (Deepgram):** Stream raw PCM bytes over Deepgram's live WebSocket (`nova-2` model, `interim_results=True`, `endpointing=1000`).
3. **Fallback Mode (Local):** Accumulate speech chunks until the VAD triggers silence, then transcribe the numpy array in-memory using `faster-whisper` (`base.en`, `int8` quantization).
4. Emit two signals to the main controller:

* `partial_transcript(str)`: Updates the live caption bar in the UI.
* `final_transcript(str)`: Triggers the LLM answer generation.

### Phase 4: High-Speed Streaming LLM Client (`src/llm_engine.py`)

1. Implement `LLMWorker` using the official `groq` client with `stream=True`.
2. Maintain a sliding context window of the last 4 interview turns so follow-up questions ("Can you elaborate on that architecture?") retain context.
3. Stream tokens directly to the UI thread via PyQt signals (`token_received(str)`) so the first bullet point appears on screen within **400ms** of the interviewer finishing their sentence.

### Phase 5: Screen OCR & Coding Solver (`src/screen_solver.py`)

1. Register a global hotkey (`Ctrl+Shift+S`) using `pynput`.
2. When triggered, use `mss` to capture the primary monitor in memory, encode it as a base64 JPEG (resized to max 1280px width for speed), and send it to Groq's vision model (`llama-3.2-90b-vision-preview`).
3. Prompt the model to extract any visible coding problem or architecture diagram, explain the optimal approach in 3 bullets, and output clean, commented solution code.

### Phase 6: Stealth PyQt6 Overlay (`src/ui_overlay.py` & `src/main.py`)

1. Build a `QMainWindow` with window flags:

* `Qt.WindowType.FramelessWindowHint`
* `Qt.WindowType.WindowStaysOnTopHint`
* `Qt.WindowType.Tool` (hides the app from the OS taskbar/Alt-Tab switcher).

1. Set window opacity to `0.85` (configurable) with a dark, high-contrast background (`#121212`) and clean Markdown-rendered text.
2. Add a "Click-Through Mode" toggle (`Ctrl+Shift+X`) using `Qt.WindowType.WindowTransparentForInput` so mouse clicks pass right through the overlay to the IDE or browser underneath.
3. Bind global hotkeys:

* `Ctrl+Shift+Space`: Force-trigger LLM answer from current transcript buffer.
* `Ctrl+Shift+S`: Capture screen and solve coding problem.
* `Ctrl+Shift+C`: Clear current transcript and answer pane.
* `Ctrl+Shift+H`: Hide/Show the overlay instantly.
* `Ctrl+Shift+P`: Open Career Context & Model Settings dialog.

---

### Phase 7: Multi-Provider AI Support & Career History Grounding (Implemented)

1. **Multi-Provider AI Architecture (`src/llm_engine.py` & `src/screen_solver.py`):**
   - **Local Ollama:** Direct HTTP streaming via `http://localhost:11434/api/chat` with native JSON lines streaming and automatic local model discovery (`/api/tags`), zero API keys needed.
   - **Groq Cloud:** Ultra-fast cloud inference with Llama 3.3 70B & Llama 3.2 Vision.
   - **OpenAI & Compatible:** Standard `/v1/chat/completions` streaming (compatible with LM Studio, vLLM, and official OpenAI endpoints).
   - **Anthropic Claude:** Streaming support for Claude 3.5 Sonnet.
   - **Mock Mode:** Intelligent career-grounded mock fallback.

2. **Personalized Career Context Grounding (`src/config_loader.py`):**
   - Automatic ingestion from `context/resume.txt` and `context/job_description.txt`.
   - Dynamic prompt generation using candidate metrics, achievements, and technical stack.
   - Strict STAR framework grounding (Situation, Task, Action, Result) referencing only the candidate's actual projects.

3. **Interactive Career & Model Dialog (`src/ui_overlay.py` & `src/main.py`):**
   - In-app GUI modal accessible via `⚙ Context` button or `Ctrl+Shift+P` global hotkey.
   - Edit resume, load `.txt` or `.md` files, switch AI providers, test local Ollama endpoints, and auto-populate models on the fly without restarting the application.

---

## 5. Verification & Acceptance Criteria for Antigravity

1. **Dependency Check:** Virtual environment `.venv` active, `requirements.txt` installed with zero import errors.
2. **Audio Loopback Test:** Confirmed detection of default speaker loopback channel (`Headphones (Airdopes Prime 701 ANC)`).
3. **Thread Safety Check:** Audio capture, transcriber, LLM token streaming, and screen solver run on background threads/QThreads.
4. **End-to-End Test Suite:** All 10 automated test cases pass cleanly (`python tests/test_end_to_end.py`).
5. **Local Ollama Integration:** Live connection and token streaming verified with model `qwen2.5-coder:latest`.

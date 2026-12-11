# Budie

> **Stealth, Low-Latency Tactical Glass HUD Copilot for Live Interview Calls, Ongoing Media, Manual Queries & Screen Assessments.**  
> *Grounded in your career history and local knowledge base (`.md`, `.txt`, `.pdf`, `.docx`), powered by private local models (**Ollama**) or cloud AI (**NVIDIA NIM**, **Groq**, **OpenRouter**, **OpenAI**, **Anthropic**, **OpenCode**, **Ornith**) with automatic provider failover and synchronized Light / Dark themes.*

---

## Interface Screenshots

Budie provides three dedicated, synchronized **Light / Dark Tactical Glass** windows:

### 1. Live Stealth HUD (`OverlayWindow`)
*Always-on-top, screen-share-excluded (`WDA_EXCLUDEFROMCAPTURE`) overlay with live speech waveform, full-width answer cards, syntax-highlighted code blocks, quick mode pills (`Call` / `Screen`, `Short | Deep`, `Follow-up`), and spotlight manual input.*

![Budie Live Tactical Glass HUD](docs/screenshots/hud_overlay.png)

### 2. Settings & Context Studio (`CareerContextDialog`)
*Configure AI providers, local Ollama endpoints, Career Profiles & Knowledge Base documents, speaker loopback device / RMS sensitivity, and target assessment window options.*

![Budie Settings Window](docs/screenshots/settings_dialog.png)

### 3. Conversation History & Study Sheet Explorer (`ConversationHistoryDialog`)
*Full-text search across every SQLite-persisted session, card-formatted Q&A review, session reload back into the live HUD, Markdown copy, and one-click Study Sheet export.*

![Budie Conversation History Window](docs/screenshots/history_dialog.png)

---

## What Budie Serves

Budie is engineered for high-pressure live scenarios where you need fast, grounded answers without breaking focus or triggering screen-share/browser alerts:

1. **Live Technical & Behavioral Interviews**: Listens directly to your speaker/headphone loopback audio (interviewer's voice on Zoom, Microsoft Teams, Google Meet, Webex, or browser videos), filters out your own microphone voice, and streams spoken-first **STAR** or architectural answers in real time.
2. **Interactive Follow-Ups & Manual Lookups**: Type or paste constraints directly into the spotlight manual bar (`Ctrl+Shift+K`) or click **Follow-up** on any card to continue the conversation seamlessly.
3. **Online Tests, Quizzes & Coding Assessments**: Periodically scans a targeted browser or test window (`Ctrl+Shift+S`), cleans multi-column/bilingual UI noise, detects when a new question appears, and solves Single-Choice MCQs, Multi-Select checkboxes, Short Answers, Topic Briefs, and Coding challenges.
4. **Post-Session Review & Study Preparation**: Stores every session in local SQLite (`data/conversation_history.sqlite3`), supports instant keyword search across all saved turns, reloads past sessions into the HUD, and exports structured **Markdown Study Sheets**.

---

## What Budie Supports & Core Capabilities

- **Gated Call Audio & Self-Voice Suppression**: System loopback capture starts **paused** (`Call` OFF) so background videos never trigger unwanted responses until you enable **`Call`** (`Ctrl+Shift+M`). Physical mic RMS gating plus agent echo filtering prevent your own spoken words from triggering interviewer queries.
- **Anti-Cutoff Speech Continuity**: Adaptive VAD (`1.3s` silence window, `22s` max utterance guard, softened syllable hysteresis, and multi-clause continuation merging) avoids cutting off speakers mid-sentence during brief breaths, plus instant manual **`Flush`** (`Ctrl+Shift+Space`).
- **Hybrid Speech-to-Text (CUDA GPU + CPU + Cloud)**: Auto-selects **Deepgram Nova-2** WebSocket streaming when `DEEPGRAM_API_KEY` is configured, or local **`faster-whisper`** (auto-detecting CUDA `float16` with `cpu` `int8` fallback) dynamically primed with key terms from your resume and target job description.
- **Multi-Provider LLM Streaming & Auto-Failover**: Supports **NVIDIA NIM**, **Groq**, **OpenRouter** (`:free` & paid), **OpenCode / Hugging Face**, **OpenAI / LM Studio / vLLM**, **Anthropic**, **Ornith**, and local **Ollama** (`http://localhost:11434`). If a primary provider fails before output starts (in either live calls or screen solving), Budie automatically fails over through configured backup providers and grounded offline synthesis.
- **Document-First Local Knowledge Base**: Indexes Markdown docs (`knowledge.docs_dir`) plus `.md`, `.txt`, `.pdf`, and `.docx` files uploaded via **Settings → Resume → Add KB Doc** into SQLite FTS5 with technical acronym expansion (`BR`, `SI`, `CS`, `ATF`, `CMDB`, `ITSM`, `ACL`, `SLA`, `SSO`, etc.) and prioritizes local documentation across all AI providers.
- **Tactical Glass HUD (Light-First + Obsidian Dark Toggle)**: Crisp Light Glass default (`#F8FAFC`) paired with 1-click **Light / Dark** switching (`#0D0F16` Obsidian Dark) synced live across the **Overlay HUD**, **Settings**, and **History** windows. Edge-to-edge full-width cards (`TurnCardWidget`) auto-reflow cleanly on window resize, keep scroll pinned while tokens stream, render isolated code cards with **Copy Code**, and expose **`Short | Deep`**, **`Follow-up`**, **`A- | A+`**, **`Copy Last`**, and **`Clear`** (`Ctrl+Shift+C`).
- **Targeted Window OCR & Change-Aware Screen Solver**: Uses **`pytesseract`** (`image_to_data` topological column sorting when Tesseract-OCR is installed, preserving crisp word spacing) with high-res **`rapidocr-onnxruntime`** fallback, removes secondary bilingual quiz text after `/` while keeping technical compounds (`TCP/IP`, `CI/CD`, `client/server`, `Read/Write`), deduplicates unchanged screens via `IntelligentAssessmentAgent`, and caches revisited questions for instant restoration.
- **OS-Level Stealth & Focus Isolation**: Applies Win32 `WDA_EXCLUDEFROMCAPTURE` (invisible in Zoom, Teams, Meet, OBS, and screenshots on Windows 10 `2004+` / Win 11), `WS_EX_NOACTIVATE` + `WindowDoesNotAcceptFocus` (zero browser `onblur` tab-switch warnings), `WS_EX_TOOLWINDOW` (hidden from Taskbar and Alt+Tab), topmost enforcement, and hardware Click-Through (`Ctrl+Shift+X`).
- **Career Profiles & Guided Cross-Platform Setup**: Save and switch multiple Resume + Target Job presets (`context/profiles.json`), load `.pdf`/`.docx`/`.txt`/`.md` files asynchronously via browse or drag-and-drop, and verify/install dependencies on any new machine using **`setup_budie.py`**.

---

## Architecture & Pipeline Flow

```mermaid
flowchart TD
    subgraph AudioEngine [1. Gated Loopback Audio & Self-Voice Filter]
        Speaker[Speakers / Meeting Audio] -->|soundcard loopback| LoopbackWorker[AudioCaptureWorker]
        LocalMic[Physical Mic] -->|Sidetone RMS Gate| LoopbackWorker
        AnalyzeCallToggle[Call ON/OFF Gate] --> LoopbackWorker
        LoopbackWorker -->|RMS VAD + 1.3s Continuity| AudioQueue[(Thread-Safe Audio Queue)]
    end

    subgraph STTEngine [2. Hybrid Speech-to-Text Engine]
        AudioQueue --> STTWorker[TranscriberWorker]
        ResumeJD[Resume + JD Keywords] -->|Dynamic Domain Prompt| STTWorker
        STTWorker -.->|Cloud WebSocket| Deepgram[Deepgram Nova-2]
        STTWorker -.->|Local CUDA/CPU| Whisper[Faster-Whisper]
        Deepgram --> IntentGate[Agent Intent & Continuation Gate]
        Whisper --> IntentGate
    end

    subgraph KnowledgeAndAI [3. Document Search & Auto-Failover LLM]
        IntentGate --> QueryDispatcher[Application Controller]
        ManualInput[Manual Spotlight Input Ctrl+Shift+K] --> QueryDispatcher
        QueryDispatcher --> DocSearch[DocumentRetriever FTS5 + Acronyms]
        DocSearch --> LLMWorker[LLMWorker + Failover Chain]
        LLMWorker -.->|Primary / Backup Cloud| CloudLLMs[NVIDIA / Groq / OpenRouter / OpenAI / Anthropic]
        LLMWorker -.->|Local Private| Ollama[Ollama]
    end

    subgraph HUDAndDB [4. Tactical Glass HUD, Screen Solver & SQLite Memory]
        LLMWorker -->|Jump-Free Card Stream| Overlay[OverlayWindow]
        ScreenGrab[MSS Target Window + Tesseract/RapidOCR] -->|Ctrl+Shift+S| ScreenSolver[ScreenSolverWorker]
        ScreenSolver --> Overlay
        Overlay --> DB[(ConversationStore SQLite)]
        DB --> HistoryDialog[History Search & Study Sheet Export]
    end
```

---

## Prerequisites & System Requirements (Windows, macOS, Linux)

| Requirement | Windows 10/11 *(Primary)* | macOS | Linux *(Ubuntu/Debian)* | Why It Is Needed |
| :--- | :--- | :--- | :--- | :--- |
| **Python Runtime** | Python **`3.10`–`3.12`** (check *Add to PATH* + *tcl/tk*) | Python `3.10`–`3.12` (`brew install python@3.11 python-tk@3.11`) | `sudo apt install python3.11 python3.11-venv python3-tk` | Core runtime & stdlib setup GUI |
| **OS & Audio Loopback** | Windows 10 `2004+` (Build `19041+`) / Win 11 · Native WASAPI loopback | `brew install blackhole-2ch portaudio` + Multi-Output Device | `sudo apt install portaudio19-dev pipewire-pulse libxcb-cursor0` (`*.monitor` sink) | Capture call audio & Win32 screen-share stealth |
| **Tesseract-OCR** *(Recommended)* | `winget install -e --id UB-Mannheim.TesseractOCR` | `brew install tesseract` | `sudo apt install -y tesseract-ocr` | Crisp word spacing & multi-column web quiz OCR |
| **RAM & Disk** | ≥ 6 GB RAM (8 GB+ recommended), ≥ 2 GB free disk | Same | Same | PyQt6, OCR ONNX models & Whisper cache |
| **NVIDIA GPU / CUDA** *(Optional)* | NVIDIA Driver + CUDA 11/12 (auto-detected) | Apple Silicon / CPU `int8` | NVIDIA CUDA or CPU `int8` | Accelerates `faster-whisper` (`float16`) & Ollama |
| **AI Model Access** | API key in `.env` **or** local [Ollama](https://ollama.com) | Same | Same | Streaming interview & exam reasoning |

---

## Quick Installation on Any Machine

### Option 1: Interactive Compatibility & Setup Wizard (`setup_budie.py`) — *Recommended*

Runs using **only Python's built-in standard library** before `.venv` or `PyQt6` exist:

```bash
# Open the Tactical Glass Compatibility Inspector & One-Click Installer UI
python setup_budie.py
```

Or run directly from the terminal on any OS:

```bash
# Auto-detect OS, Python, GPU/CUDA, Tesseract, Audio, .venv & package status
python setup_budie.py --check

# Create .venv, upgrade pip, install all libraries, initialize .env/context stubs & verify
python setup_budie.py --install --with-tesseract
```

On Windows, double-clicking **`Install_Budie.bat`** automatically invokes `setup_budie.py --install --with-tesseract` and creates **`Budie`** Desktop and Start Menu shortcuts.

### Option 2: Manual Virtual Environment Setup

```bash
# 1. Clone and enter project directory
git clone <your-repo-url>
cd budie

# 2. Create & activate isolated environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install all required & optional packages
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Initialize API key configuration (.env)
cp .env.example .env      # Windows PowerShell: copy .env.example .env

# 5. Launch Budie
python src/main.py
```

*(See [SETUP_GUIDE.md](file:///d:/Learning/budie/SETUP_GUIDE.md) for OS-specific audio routing, BlackHole macOS setup, NVIDIA/Groq/Ollama configuration, and troubleshooting.)*

---

## Complete Library Manifest (`requirements.txt`)

| Library & Minimum Version | Required? | Purpose |
| :--- | :---: | :--- |
| `PyQt6>=6.6.0` | Required | Stealth HUD overlay, card feed (`TurnCardWidget`), Settings & History dialogs, SVG icons |
| `soundcard>=0.4.3` | Required | Hardware loopback audio capture (`include_loopback=True`) & mic RMS sidetone sampling |
| `numpy>=1.26.0` | Required | Audio DSP, DC/rumble removal, AGC normalization & RMS VAD calculations |
| `httpx>=0.27.0` | Required | Streaming HTTP/SSE client across NVIDIA, Groq, OpenRouter, OpenAI, Anthropic & Ollama |
| `pydantic>=2.5.0` | Required | Schema validation for `config.json` |
| `python-dotenv>=1.0.0` | Required | Loads local API secrets cleanly from `.env` |
| `mss>=9.0.1` | Required | High-speed window & monitor capture |
| `Pillow>=10.0.0` | Required | High-resolution `LANCZOS` scaling, contrast inversion & JPEG encoding |
| `pynput>=1.7.6` | Required | Global keyboard hotkeys (`Ctrl+Shift+*`) |
| `faster-whisper>=1.0.0` | Recommended | 100% offline speech recognition (`float16` on CUDA, `int8` on CPU) |
| `pytesseract>=0.3.10` | Recommended | Structured `image_to_data` OCR bridge for exact word spacing on web quizzes |
| `rapidocr-onnxruntime>=1.3.0` | Recommended | Pure-Python ONNX OCR fallback when Tesseract binary is absent |
| `pypdf>=4.0.0` | Optional | Extracts text from `.pdf` resumes, job descriptions & Knowledge Base files |
| `python-docx>=1.0.0` | Optional | Extracts paragraphs and tables from `.docx` documents |
| `groq>=0.11.0` | Optional | Groq SDK client fallback |
| `deepgram-sdk>=3.0.0` | Optional | Sub-300ms real-time cloud STT (`nova-2`) |
| `openai>=1.0.0` | Optional | Native OpenAI SDK fallback (`httpx` works standalone if omitted) |

---

## Controls & Global Hotkeys

| Overlay Control / Hotkey | Action | Behavior |
| :--- | :--- | :--- |
| **`Call`** / `Ctrl+Shift+M` | Toggle Live Call Audio | Starts **OFF** so background browser media never triggers unwanted answers. Toggle ON for calls. |
| **`Screen`** / `Ctrl+Shift+S` | Toggle Screen / Quiz Solver | Captures targeted browser/assessment window every 4s with change detection to solve MCQs/code/briefs. |
| **`Flush`** / `Ctrl+Shift+Space` | Force Answer Now | Immediately flushes buffered speech (or live caption) without waiting the `1.3s` silence threshold. |
| `Ctrl+Shift+K` | Focus Spotlight Input | Temporarily clears click-through if active and focuses the bottom manual question input bar. |
| **`Short \| Deep`** / **`Follow-up`** | Depth & Context Pills | Switch quick-speak concise bullets vs deep explanation; anchor next prompt onto active Q&A turn. |
| **`A- \| A+`** / **`Copy Last`** | Zoom & Clipboard | Resize HUD typography (`10px–22px`) or copy the latest answer directly. |
| **Moon / Sun SVG** | Toggle Light / Dark Theme | Switches **Light Tactical Glass** (`#F8FAFC`) ↔ **Obsidian Dark** (`#0D0F16`) across HUD, Settings & History. |
| **Pointer SVG** / `Ctrl+Shift+X` / `Esc` | Toggle Click-Through | Passes all clicks through HUD to windows underneath; hover title bar or press `Esc` / `Ctrl+Shift+X` to restore. |
| **Shield SVG** | Screen-Share Stealth | Toggles Win32 `WDA_EXCLUDEFROMCAPTURE` display affinity on/off. |
| **Trash SVG** / `Ctrl+Shift+C` | Clear Feed | Clears active HUD cards and opens a fresh DB session while preserving prior sessions in SQLite. |
| **History SVG** | Saved Sessions & Study Export | Full-text search across stored sessions, reload into HUD, copy Markdown, or export Study Sheets. |
| **Settings SVG** / `Ctrl+Shift+P` | Providers, Context & Devices | Configure AI models, API keys, career profiles, KB docs, audio loopback device, VAD & target window. |
| `Ctrl+Shift+H` | Show / Hide Overlay | Toggles visibility of the main HUD cleanly. |

---

## Local Knowledge Base & Grounding

- **Resume & Job Description**: Paste or drag-and-drop `.pdf`, `.docx`, `.txt`, or `.md` files inside **Settings → Resume / Target Job**, and save multiple presets via **Career Profiles**.
- **Document-First Search**: Place domain documentation in your configured `knowledge.docs_dir` or click **`Add KB Doc`** in **Settings → Resume**. Budie builds a local SQLite FTS5 index and retrieves relevant context **first across all AI providers**:
  ```powershell
  .\.venv\Scripts\python.exe -m src.document_retriever
  ```

---

## Project Directory Structure

```text
budie/
├── setup_budie.py              # Zero-dependency cross-platform compatibility scanner & GUI/CLI installer
├── Install_Budie.bat           # Windows 1-click installer & Desktop shortcut creator
├── Budie.bat / Budie.vbs / Budie.pyw / run.bat   # Launchers
├── .env.example                # API key template (NVIDIA, Groq, OpenRouter, OpenAI, Anthropic, Deepgram)
├── requirements.txt            # Full Python dependency manifest
├── config.json                 # UI theme, hotkeys, VAD timings, LLM models & knowledge settings
├── SETUP_GUIDE.md              # Step-by-step installation, OS audio/OCR setup & troubleshooting guide
├── context/                    # resume.txt, job_description.txt, profiles.json
├── docs/screenshots/           # UI screenshots for HUD Overlay, Settings & History windows
├── data/                       # conversation_history.sqlite3 & local FTS5 index DBs
├── src/
│   ├── main.py                 # Application controller, hotkeys, failover wiring & two-way theme sync
│   ├── config_loader.py        # Config loader, career profiles, failover specs & adaptive prompt builder
│   ├── audio_capture.py        # Loopback VAD, self-voice mic sidetone suppression & flush trigger
│   ├── transcriber.py          # Deepgram + Faster-Whisper (CUDA/CPU), dynamic prompts & clause guards
│   ├── document_retriever.py   # SQLite FTS5 retriever, acronym expansion & MD/TXT/PDF/DOCX ingestion
│   ├── llm_engine.py           # Multi-provider streaming engine + automatic provider failover chain
│   ├── screen_solver.py        # Target window grab, Tesseract/RapidOCR sorting, bilingual cleanup & solver
│   ├── intelligent_agent.py    # Visual diffing, session cache, question intent & echo filtering
│   ├── conversation_store.py   # SQLite Q&A session store, search & Study Sheet Markdown export
│   ├── ui_overlay.py           # Tactical Glass HUD, TurnCardWidget feed, Settings & History windows
│   ├── window_utils.py         # Win32 window enumeration, bounds & display affinity helpers
│   ├── stealth_window.py       # Low-level Win32 anti-detection utilities
│   └── hotkey_manager.py       # Global hotkey manager utilities
└── tests/
    ├── test_document_retriever.py  # FTS5 indexing, ranking & provider grounding tests
    ├── test_setup_budie.py         # System compatibility scanner, installer & GUI smoke tests
    └── test_end_to_end.py          # Full end-to-end suite (stealth, VAD, OCR, failover, HUD & persistence)
```

---

## Automated Verification

Run the complete test suite (`test_document_retriever` + `test_setup_budie` + `test_end_to_end`):

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests -v
```

*(Note: `test_08` live Ollama generation skips gracefully when no local Ollama server is running on `http://localhost:11434`.)*

---

## Privacy Note

When using local **Ollama** + local **Faster-Whisper** + local SQLite FTS5 & `ConversationStore`, audio streams, screenshots, career profiles, and Q&A transcripts stay strictly on your own machine.

# Budie

> **Stealth Tactical Glass HUD Copilot for Live Interview Calls, Manual Queries & Screen Assessments.**  
> *Grounded in your career history and local knowledge base (`ServiceNowDocs`, PDF, DOCX, TXT, MD), with local models (Ollama), fast cloud providers (NVIDIA NIM, Groq, OpenRouter, OpenAI, Anthropic), automatic provider failover, and Light / Dark HUD themes.*

---

## Highlights

- **Guided Cross-Platform Setup & Compatibility Inspector (`setup_budie.py`)**: Run `python setup_budie.py` on any new Windows, macOS, or Linux machine to auto-detect OS compatibility, Python version, RAM/disk, NVIDIA GPU/CUDA, Tesseract-OCR, audio loopback readiness, `.venv`, and packages — and install everything with one click.
- **Tactical Glass HUD (Light-First + Obsidian Dark Toggle)**: Clean high-contrast cards (`#F8FAFC` Light default ↔ `#0D0F16` Obsidian Dark) across the main HUD, **Settings**, and **History** windows, with crisp inline SVG icons and isolated code cards with 1-click **Copy Code**.
- **Gated Call Audio & Self-Voice Suppression**: Loopback capture starts **paused** (`Call` OFF) so background videos never trigger answers until you toggle **`Call`** (`Ctrl+Shift+M`). Physical mic RMS gating + echo suppression keep your own voice out of interviewer prompts.
- **Anti-Cutoff Speech Continuity**: Adaptive VAD (`1.3s` silence window, `22s` max utterance boundary, continuation merging) avoids cutting off long spoken questions mid-thought.
- **Manual Question Bar & Quick Controls**: Ask directly via the bottom spotlight input (`Ctrl+Shift+K`), flush buffered call speech immediately (`Flush` / `Ctrl+Shift+Space`), toggle **`Short | Deep`**, arm **`Follow-up`**, zoom text (`A- | A+`), and **`Copy Last`**.
- **Document-First Knowledge Base**: Searches `ServiceNowDocs/markdown` (plus `.md`, `.txt`, `.pdf`, `.docx` files indexed via Settings) with SQLite FTS5 + acronym expansion (`BR`, `SI`, `CS`, `ATF`, `CMDB`, `ITSM`, `ACL`, etc.) first across all AI providers.
- **Persistent Conversation Cards & Study Sheet Export**: Saves every Q&A session in SQLite (`data/conversation_history.sqlite3`), reloads prior sessions into the HUD, clears the active view (`Ctrl+Shift+C`), and exports Markdown **Study Sheets**.
- **Accurate Browser Quiz Screen Solver (`Ctrl+Shift+S`)**: Uses structured **Tesseract-OCR** word-spaced topological sorting (with high-res `RapidOCR` fallback) to isolate bilingual/multicolumn questions cleanly, deduplicate unchanged screens (`IntelligentAssessmentAgent`), and solve single/multi-select MCQs, short answers, briefs, and code challenges.
- **Stealth & Anti-Focus-Steal Overlay**: Win32 `WDA_EXCLUDEFROMCAPTURE` hides Budie from Zoom/Teams/Meet/screenshots; `WS_EX_NOACTIVATE` + `WS_EX_TOOLWINDOW` prevent browser blur alerts and hide Budie from Alt+Tab/Taskbar; hardware Click-Through (`Ctrl+Shift+X`).

---

## Prerequisites & System Requirements

| Requirement | Windows 10/11 (Primary) | macOS | Linux | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Python** | Python `3.10`–`3.12` (with `tkinter` + `venv`) | Python `3.10`–`3.12` (`brew install python@3.11`) | Python `3.10`–`3.12` (`python3-venv`, `python3-tk`) | Core runtime |
| **OS Build / Audio** | Windows 10 `2004+` (Build `19041+`) / Win 11 · Native WASAPI loopback | `brew install blackhole-2ch` + Multi-Output Device | PipeWire / PulseAudio (`*.monitor`) + `portaudio19-dev` + `libxcb-cursor0` | Stealth affinity & speaker loopback |
| **Tesseract-OCR** *(Recommended)* | `winget install -e --id UB-Mannheim.TesseractOCR` | `brew install tesseract` | `sudo apt install -y tesseract-ocr` | Crisp word spacing on browser quiz OCR |
| **GPU / CUDA** *(Optional)* | NVIDIA Driver + CUDA runtime (auto-detected) | Apple Silicon / CPU `int8` | NVIDIA CUDA or CPU `int8` | Faster local `faster-whisper` & Ollama |
| **AI Backend** *(Pick ≥ 1)* | **Cloud API Key** in `.env` (Groq / NVIDIA / OpenRouter / OpenAI / Anthropic) **or** local [Ollama](https://ollama.com) | Same | Same | LLM reasoning & screen solving |

---

## Quick Installation (Any New Machine)

### Option 1: Interactive Compatibility & Setup Wizard (Recommended)

Runs on **Python standard library only** before `.venv` or third-party dependencies are installed:

```powershell
# Launch the Tactical Glass Compatibility & Installer UI
python setup_budie.py
```

Or use terminal/unattended flags:

```powershell
# Inspect system compatibility & missing prerequisites
python setup_budie.py --check

# Automatically create .venv, upgrade pip, install requirements.txt, create .env/context stubs & verify
python setup_budie.py --install --with-tesseract
```

On Windows, double-clicking **`Install_Budie.bat`** also creates `.venv`, installs dependencies via `setup_budie.py`, and creates Desktop & Start Menu shortcuts (`Budie`).

### Option 2: Manual Virtual Environment Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install Python dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure environment & career stubs
cp .env.example .env    # Windows PowerShell: copy .env.example .env

# 4. Run Budie
python src/main.py
```

*(See [SETUP_GUIDE.md](file:///d:/Learning/budie/SETUP_GUIDE.md) for the complete library table, audio routing per OS, API key setup, and troubleshooting.)*

---

## Libraries Installed (`requirements.txt`)

| Library | Role |
| :--- | :--- |
| `PyQt6>=6.6.0` | Stealth HUD overlay, Settings & History windows, SVG icon rendering |
| `soundcard>=0.4.3`, `numpy>=1.26.0` | Hardware loopback audio capture, RMS VAD & voice preprocessing |
| `faster-whisper>=1.0.0`, `deepgram-sdk>=3.0.0` | Local Whisper (CUDA `float16` / CPU `int8`) and Deepgram Nova-2 streaming STT |
| `mss>=9.0.1`, `Pillow>=10.0.0`, `pytesseract>=0.3.10`, `rapidocr-onnxruntime>=1.3.0` | High-speed window capture, image optimization & multi-column OCR |
| `httpx>=0.27.0`, `groq>=0.11.0`, `openai>=1.0.0` | Streaming clients for NVIDIA NIM, Groq, OpenRouter, OpenAI, Anthropic, Ornith & Ollama |
| `pydantic>=2.5.0`, `python-dotenv>=1.0.0` | Validated `config.json` & `.env` secret management |
| `pypdf>=4.0.0`, `python-docx>=1.0.0` | Resume, Job Description & Knowledge Base file extraction (`.pdf`, `.docx`) |
| `pynput>=1.7.6` | Global hotkeys (`Ctrl+Shift+*`) |

---

## Controls & Global Hotkeys

| Overlay Control / Hotkey | Action |
| :--- | :--- |
| **`Call`** / `Ctrl+Shift+M` | Toggle live speaker loopback call analysis (starts **OFF**) |
| **`Screen`** / `Ctrl+Shift+S` | Toggle targeted screen/quiz solver (every 4s with change detection) |
| **`Flush`** / `Ctrl+Shift+Space` | Immediately flush buffered call speech & generate answer |
| `Ctrl+Shift+K` | Unlock Click-Through if active and focus bottom manual question input |
| **`Short \| Deep`** / **`Follow-up`** | Switch concise vs detailed answers; anchor next turn as follow-up |
| **`A- \| A+`** / **`Copy Last`** | Scale HUD font size (`10px–22px`) or copy latest answer |
| **Moon / Sun SVG** | Toggle **Light Tactical Glass** (`#F8FAFC`) ↔ **Obsidian Dark** (`#0D0F16`) across all windows |
| **Pointer SVG** / `Ctrl+Shift+X` / `Esc` | Toggle Click-Through pass-through mode |
| **Shield SVG** | Toggle `WDA_EXCLUDEFROMCAPTURE` screen-share invisibility |
| **Trash SVG** / `Ctrl+Shift+C` | Clear active card feed & start a new DB session |
| **History SVG** / **Settings SVG** (`Ctrl+Shift+P`) | Search DB sessions / export Study Sheets · Manage AI providers, resumes & windows |
| `Ctrl+Shift+H` | Show / Hide Budie overlay |

---

## Project Directory Structure

```text
budie/
├── setup_budie.py              # Zero-dependency cross-platform compatibility scanner & GUI/CLI installer
├── Install_Budie.bat           # Windows 1-click installer & Desktop shortcut creator
├── Budie.bat / Budie.vbs / Budie.pyw / run.bat   # Launchers
├── .env.example                # API key template (NVIDIA, Groq, OpenRouter, OpenAI, Anthropic, Deepgram)
├── requirements.txt            # Python package manifest
├── config.json                 # UI theme, hotkeys, VAD timings, LLM models & KB settings
├── SETUP_GUIDE.md              # Step-by-step installation, OS audio/OCR setup & troubleshooting guide
├── UI_UX_DESIGN_SPEC.md        # Tactical Glass HUD visual design specification
├── context/                    # resume.txt, job_description.txt, profiles.json
├── ServiceNowDocs/markdown/    # Optional domain knowledge base docs
├── data/                       # conversation_history.sqlite3 & servicenow_docs.sqlite3
├── src/
│   ├── main.py                 # Application controller, hotkeys, failover wiring & two-way theme sync
│   ├── config_loader.py        # Config, career profiles, failover specs & prompt builder
│   ├── audio_capture.py        # Loopback VAD, self-voice sidetone suppression & flush trigger
│   ├── transcriber.py          # Deepgram + Faster-Whisper (CUDA/CPU), dynamic prompts & clause guards
│   ├── document_retriever.py   # SQLite FTS5 retriever, acronym expansion & MD/TXT/PDF/DOCX ingestion
│   ├── llm_engine.py           # Multi-provider streaming engine + automatic provider failover chain
│   ├── screen_solver.py        # Window grab, Tesseract/RapidOCR sorting, bilingual cleanup & solver
│   ├── intelligent_agent.py    # Visual diffing, session cache, question intent & echo filtering
│   ├── conversation_store.py   # SQLite Q&A persistence, search & Study Sheet Markdown export
│   ├── ui_overlay.py           # Tactical Glass HUD, TurnCardWidget feed, Settings & History dialogs
│   ├── window_utils.py         # Win32 window enumeration, bounds & display affinity helpers
│   └── stealth_window.py       # Low-level Win32 anti-detection utilities
└── tests/
    ├── test_document_retriever.py
    └── test_end_to_end.py
```

---

## Automated Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests -v
```

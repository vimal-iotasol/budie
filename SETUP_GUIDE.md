# Budie — Complete Setup, Compatibility & Configuration Guide

This guide covers everything needed to install and run **Budie** on a brand-new **Windows**, **macOS**, or **Linux** machine — including system-level prerequisites, Python libraries, audio loopback routing, Tesseract OCR for crisp quiz extraction, AI providers, and troubleshooting.

---

## Table of Contents

1. [System Requirements & Prerequisites](#1-system-requirements--prerequisites)
2. [Guided Compatibility & One-File Installer (`setup_budie.py`)](#2-guided-compatibility--one-file-installer-setup_budiepy)
3. [Manual Installation by Operating System](#3-manual-installation-by-operating-system)
4. [Required & Optional Python Libraries](#4-required--optional-python-libraries)
5. [Audio Loopback Setup (Calls & Meetings)](#5-audio-loopback-setup-calls--meetings)
6. [OCR Setup (Browser Quiz & Assessment Solver)](#6-ocr-setup-browser-quiz--assessment-solver)
7. [AI Providers & Failover Setup](#7-ai-providers--failover-setup)
8. [Speech-to-Text (STT) Setup](#8-speech-to-text-stt-setup)
9. [Resume, Job Description & Knowledge Base Grounding](#9-resume-job-description--knowledge-base-grounding)
10. [Tactical Glass HUD, Themes & Hotkeys](#10-tactical-glass-hud-themes--hotkeys)
11. [Stealth & Assessment Anti-Detection](#11-stealth--assessment-anti-detection)
12. [Troubleshooting Checklist](#12-troubleshooting-checklist)

---

## 1. System Requirements & Prerequisites

| Component | Minimum | Recommended | Notes |
| :--- | :--- | :--- | :--- |
| **OS** | Windows 10 (build 19041+), macOS 12+, Ubuntu 22.04+ | **Windows 11 x64** | Win 10 `2004+` / Win 11 gives full `WDA_EXCLUDEFROMCAPTURE` stealth & native WASAPI loopback |
| **Python** | **3.10** | **3.11 x64** | Must include `venv` and `tkinter` (checked on Windows Python installer; `python3-tk` on Linux) |
| **RAM** | 6 GB | 8–16 GB+ | Higher RAM helps local Faster-Whisper or local Ollama models |
| **Disk Free** | 2 GB | 4 GB+ | Virtual environment + PyQt6 + ONNX/Whisper model caches |
| **Tesseract-OCR** | Optional (`RapidOCR` fallback built in) | **Installed (v5.x)** | Strongly recommended on Windows/macOS/Linux for clean word spaces on web quizzes |
| **GPU / CUDA** | None needed | NVIDIA GPU + CUDA 11/12 | Optional: enables CUDA `float16` for Faster-Whisper (automatically falls back to CPU `int8`) |

---

## 2. Guided Compatibility & One-File Installer (`setup_budie.py`)

Budie ships with **`setup_budie.py`**, a zero-dependency Python installer & diagnostic app built solely with the Python standard library (`tkinter` + stdlib). It works **before** creating a `.venv` or installing `PyQt6`.

### Launch the Compatibility & Installer UI
```bash
python setup_budie.py
```

What the UI does automatically:
1. **Scans your machine** across 10 checks (`OS & Build stealth support`, `Python runtime`, `RAM & Disk`, `NVIDIA CUDA GPU`, `.venv status`, `Core Python Libraries`, `AI/STT/Document Libraries`, `Tesseract-OCR binary`, `.env / Ollama readiness`, and `Local Knowledge Base`).
2. **Shows `READY` / `OPTIONAL` / `MISSING` badges** with exact per-OS remediation commands in the **Prerequisites & Libraries Guide** tab.
3. **One-click `"Install / Repair All Dependencies"`** creates `.venv`, upgrades `pip`, installs `requirements.txt`, initializes `.env` from `.env.example` (if missing) plus `context/resume.txt` & `context/job_description.txt`, optionally installs **Tesseract-OCR** via `winget` on Windows, verifies core imports, and unlocks **`Launch Budie`**.

### Terminal / Unattended CLI Options
```bash
# Print compatibility check table to stdout
python setup_budie.py --check

# Export full compatibility report as JSON
python setup_budie.py --json

# Unattended install (.venv + pip requirements + .env/context + optional Tesseract on Windows)
python setup_budie.py --install --with-tesseract
```

On Windows you can also double-click **`Install_Budie.bat`**, which runs `setup_budie.py --install --with-tesseract` and creates Desktop & Start Menu shortcuts (`Budie`).

---

## 3. Manual Installation by Operating System

### Windows 10 / 11
1. Install **Python 3.11 (64-bit)** from [python.org/downloads](https://www.python.org/downloads/) — check **"Add Python to PATH"** and **"tcl/tk"**. Or via `winget`:
   ```powershell
   winget install -e --id Python.Python.3.11
   winget install -e --id UB-Mannheim.TesseractOCR
   ```
2. Set up the environment:
   ```powershell
   git clone <repo-url>
   cd budie
   python -m venv .venv
   .\.venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   copy .env.example .env
   .\.venv\Scripts\python.exe src\main.py
   ```
3. **Quick Launchers**: Double-click **`Budie.vbs`** (windowless), **`Budie.bat`**, or the **`Budie`** Desktop shortcut.

### macOS (Intel & Apple Silicon)
1. Install Homebrew prerequisites:
   ```bash
   brew install python@3.11 python-tk@3.11 tesseract portaudio blackhole-2ch
   ```
2. Set up virtual environment & run:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   cp .env.example .env
   python src/main.py
   ```
3. Grant **Accessibility** (for `pynput` hotkeys) and **Screen Recording** (for `mss` screen capture) permissions to your Terminal/IDE under **System Settings → Privacy & Security**.

### Linux (Ubuntu / Debian)
1. Install system runtime headers & Tesseract:
   ```bash
   sudo apt update
   sudo apt install -y python3.11 python3.11-venv python3-tk portaudio19-dev tesseract-ocr libxcb-cursor0 pipewire-pulse
   ```
   *(If `pyaudio` / `soundcard` audio headers are missing on older distros, `libasound2-dev` + `pulseaudio-utils` may also be needed.)*
2. Set up virtual environment & run:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   cp .env.example .env
   python src/main.py
   ```

---

## 4. Required & Optional Python Libraries

Every package listed in [requirements.txt](file:///d:/Learning/budie/requirements.txt):

| Package | Required | Purpose |
| :--- | :---: | :--- |
| `PyQt6>=6.6.0` | **Yes** | Overlay HUD, card feed (`TurnCardWidget`), Settings & History windows, SVG icon rendering |
| `soundcard>=0.4.3` | **Yes** | Hardware speaker loopback capture (`include_loopback=True`) & physical mic sidetone monitoring |
| `numpy>=1.26.0` | **Yes** | Audio RMS energy VAD, DC offset & rumble filtering, AGC normalization |
| `httpx>=0.27.0` | **Yes** | Async/streaming HTTP client for NVIDIA NIM, OpenRouter, Groq, OpenAI, Anthropic, Ollama |
| `pydantic>=2.5.0` | **Yes** | Typed configuration (`config.json`) validation |
| `python-dotenv>=1.0.0` | **Yes** | Loads `.env` API keys locally without hardcoding secrets |
| `mss>=9.0.1` | **Yes** | Low-latency window & monitor screenshot capture |
| `Pillow>=10.0.0` | **Yes** | Image scaling (`LANCZOS`), grayscale contrast & JPEG base64 encoding |
| `pynput>=1.7.6` | **Yes** | Global hotkeys (`Ctrl+Shift+M/S/K/P/X/H/C/Space`) |
| `faster-whisper>=1.0.0` | Recommended | 100% offline speech recognition (CUDA `float16` or CPU `int8`) |
| `pytesseract>=0.3.10` | Recommended | Python wrapper for `Tesseract-OCR` (delivers exact word spacing on web quizzes) |
| `rapidocr-onnxruntime>=1.3.0` | Recommended | Pure-Python ONNX OCR fallback when Tesseract binary is absent |
| `pypdf>=4.0.0` | Optional | Extracts text from `.pdf` resumes, JDs & Knowledge Base documents |
| `python-docx>=1.0.0` | Optional | Extracts paragraphs & tables from `.docx` files |
| `groq>=0.11.0` | Optional | Native Groq SDK helper |
| `deepgram-sdk>=3.0.0` | Optional | Sub-300ms streaming cloud STT via Deepgram Nova-2 |
| `openai>=1.0.0` | Optional | Official OpenAI SDK (falls back cleanly to `httpx` if absent) |

---

## 5. Audio Loopback Setup (Calls & Meetings)

Budie records the **speaker/headphone output** (what the interviewer says in Zoom, Meet, Teams, or YouTube), while simultaneously sampling your physical microphone (`AudioCaptureWorker`) to suppress self-voice bleed.

- **Windows**: Works out of the box via WASAPI loopback. Ensure your call audio plays through your default Windows speaker/headset, or select it explicitly in **Settings (`Ctrl+Shift+P`) → Audio → Refresh Devices**.
- **macOS**: Install `blackhole-2ch`, open **Audio MIDI Setup**, create a **Multi-Output Device** combining your Headphones + `BlackHole 2ch`, set it as system output, and pick `BlackHole 2ch` in Budie's Audio tab.
- **Linux**: PulseAudio / PipeWire automatically exposes `*.monitor` output sinks; `soundcard` reads the active monitor sink automatically.

Quick diagnostic:
```bash
python tests/test_audio.py
```

**Important:** **`Call` starts OFF by default** so background browser videos never trigger answers unintentionally. Click **`Call`** (or press `Ctrl+Shift+M`) when joining your live call.

---

## 6. OCR Setup (Browser Quiz & Assessment Solver)

For live online assessments (`Screen` / `Ctrl+Shift+S`):
1. Budie prefers **Tesseract-OCR** (`pytesseract.image_to_data` upscaled cleanly + `sort_ocr_boxes_topologically`) whenever the binary is detected, preserving spaces between words and separating multi-column quiz sidebars cleanly.
2. If Tesseract is not installed, Budie falls back automatically to **`rapidocr-onnxruntime`**.
3. If your assessment shows a second language after `/` (such as MyGov bilingual English/Hindi quizzes), Budie automatically removes trailing translation fragments while preserving technical slashes (`TCP/IP`, `CI/CD`, `client/server`, `Read/Write`).

Verify Tesseract detection:
```powershell
python setup_budie.py --check
```

---

## 7. AI Providers & Failover Setup

Configure your active AI provider in **Settings (`Ctrl+Shift+P`) → AI Provider**, or edit `.env` + `config.json`:

| Provider | Best For | Env Variable | Notes |
| :--- | :--- | :--- | :--- |
| **NVIDIA NIM** | High-capability Vision + Reasoning (`nemotron-3.5-super-vl-120b-a12b`) | `NVIDIA_API_KEY` | Keys at [build.nvidia.com](https://build.nvidia.com/) |
| **Groq** | Sub-350ms fast answers (`llama-3.3-70b-versatile`) | `GROQ_API_KEY` | Free tier at [console.groq.com/keys](https://console.groq.com/keys) |
| **OpenRouter** | Free cloud models (`:free` suffix) | `OPENROUTER_API_KEY` | Keys at [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Ollama** | 100% private offline inference | *(None)* | Install [ollama.com](https://ollama.com) → `ollama pull qwen2.5-coder:latest` |
| **OpenAI / Custom** | GPT-4o or LM Studio / vLLM (`base_url`) | `OPENAI_API_KEY` | Compatible with any `/v1/chat/completions` server |
| **Anthropic** | Claude 3.5 Sonnet / Haiku | `ANTHROPIC_API_KEY` | High reasoning accuracy |
| **Ornith** | Custom ngrok / local GPU OpenAI-compatible server | *(Optional)* | Configurable Base URL |

### Automatic Provider Failover
Both live-call answering (`LLMWorker`) and screen assessment solving (`ScreenSolverWorker`) consult `AppConfig.get_fallback_providers()`: if your primary provider errors (HTTP 401/403/429 or timeout), Budie automatically fails over across any other configured providers with keys (or local Ollama if running) before falling back to career/doc grounded synthesis.

---

## 8. Speech-to-Text (STT) Setup

Select `transcriber.mode` in `config.json`:
- **`auto`** *(default)*: Uses Deepgram Nova-2 if `DEEPGRAM_API_KEY` is set in `.env`; otherwise uses local **`faster-whisper`**.
- **`whisper`**: Fully offline (`faster-whisper`). Auto-detects NVIDIA CUDA (`float16`) if available, otherwise runs CPU `int8`. Dynamic technical keywords from your resume & job description are injected as Whisper's initial prompt.
- **`deepgram`**: Ultra-low-latency streaming via `DEEPGRAM_API_KEY`.

---

## 9. Resume, Job Description & Knowledge Base Grounding

1. Open **Settings** (`Ctrl+Shift+P`).
2. **Resume & Target Job tabs**: Paste text or click **Load File (PDF/DOCX/TXT)** (or drag & drop a file directly into the editor). Use **Career Profiles** to save and swap presets.
3. **Knowledge Base (`docs` folder + custom files)**:
   - Any Markdown docs under your configured local `knowledge.docs_dir` folder (plus `.pdf`, `.docx`, `.txt`, or `.md` files uploaded via **Settings → Resume → Add KB Doc**) auto-enable FTS5 retrieval, which is searched **first** on live call & manual queries.
   - Click **Add KB Doc** inside **Settings → Resume** to index individual `.md`, `.txt`, `.pdf`, or `.docx` runbooks cleanly.
   - Rebuild the index manually anytime:
     ```bash
     python -m src.document_retriever
     ```

---

## 10. Tactical Glass HUD, Themes & Hotkeys

- **1-Click Light / Dark Theme**: Click the **Moon / Sun SVG icon** in the top bar (synchronized live across the **Overlay HUD**, **Settings**, and **History** windows; persisted in `config.json` → `ui.theme`).
- **Card Feed (`TurnCardWidget`)**: Each Q&A turn appears in its own full-width card with `#N` index, source badge (`Call` / `Manual` / `Screen`), timestamp, per-card **Follow-up** & **Copy** actions, and isolated code blocks with **Copy Code**. Cards resize smoothly edge-to-edge without cropping or scroll-jumping while streaming.

### Hotkeys Reference

| Hotkey | Action |
| :--- | :--- |
| `Ctrl+Shift+M` | Toggle live `Call` audio analysis ON / OFF |
| `Ctrl+Shift+S` | Toggle `Screen` assessment capture ON / OFF |
| `Ctrl+Shift+Space` | Immediately `Flush` buffered call speech & generate answer |
| `Ctrl+Shift+K` | Clear click-through if active & focus manual question input |
| `Ctrl+Shift+X` / `Esc` | Toggle Click-Through mode |
| `Ctrl+Shift+C` | Clear active conversation cards (keeps SQLite DB archive) |
| `Ctrl+Shift+P` | Open Settings (Providers, Resume, Profiles, Audio, Window) |
| `Ctrl+Shift+H` | Show / Hide Budie overlay |

---

## 11. Stealth & Assessment Anti-Detection

- **Screen Share Exclusion (Windows 10 build 19041+ / Windows 11)**: `WDA_EXCLUDEFROMCAPTURE` keeps Budie invisible in Zoom, Microsoft Teams, Google Meet, OBS, and Snipping Tool.
- **Zero Focus Stealing**: `WS_EX_NOACTIVATE` + `WindowDoesNotAcceptFocus` ensure clicking HUD controls (and toggling `Screen`) never triggers browser `window.onblur` tab-switch alerts; typing in the bottom manual bar activates focus only while you type and restores `WS_EX_NOACTIVATE` when submitted or blurred.
- **Taskbar & Alt+Tab Exclusion**: `WS_EX_TOOLWINDOW` hides Budie from the taskbar and Alt+Tab switcher.

---

## 12. Troubleshooting Checklist

- **OCR drops spaces between words or captures mojibake on quiz portals**: Ensure **Tesseract-OCR** is installed (`python setup_budie.py --check`). On Windows run `winget install -e --id UB-Mannheim.TesseractOCR`, then restart Budie.
- **AI provider returns key/auth errors (e.g. HTTP 401/403)**: Open `.env` or Settings (`Ctrl+Shift+P`) and verify your active key (`NVIDIA_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`), or add a backup key/Ollama so Budie's auto-failover chain catches errors seamlessly.
- **No loopback audio detected**: Run `python tests/test_audio.py`, verify `Call` is toggled **ON** (`Ctrl+Shift+M`), and check that your meeting audio plays through the selected playback device (Windows WASAPI / macOS BlackHole Multi-Output / Linux PipeWire monitor).
- **Cut off mid-sentence during interviews**: Keep `audio.silence_duration` around `1.2s–1.4s` in Settings → Audio, or press `Ctrl+Shift+Space` whenever you want an instant answer without waiting for silence.
- **Verification test suite**:
  ```bash
  .\.venv\Scripts\python.exe -m unittest discover tests -v
  ```

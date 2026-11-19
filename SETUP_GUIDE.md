# Budie — Setup & Configuration Guide

This guide walks you through installing Budie, configuring audio capture for live calls/videos, setting up AI providers (local Ollama or cloud), and tailoring it to your resume.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation](#2-installation)
3. [Audio Capture Setup (Calls & Media)](#3-audio-capture-setup-calls--media)
4. [AI Provider Configuration](#4-ai-provider-configuration)
5. [Speech-to-Text (STT) Setup](#5-speech-to-text-stt-setup)
6. [Resume & Job Description Grounding](#6-resume--job-description-grounding)
7. [Hotkeys & UI Customization](#7-hotkeys--ui-customization)
8. [Target Window Capture & Questionnaire Solving](#8-target-window-capture--questionnaire-solving)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

| Requirement | Notes |
| :--- | :--- |
| **Python 3.10+** | Python 3.11 recommended |
| **OS** | Windows 10/11 (primary), macOS, or Linux |
| **Speakers / Headphones** | Any audio output device for loopback capture |
| **Ollama (optional)** | For 100% private, offline local models |

> **Why loopback?** Budie captures the audio *playing through your speakers or headphones* (the interviewer's side of a call/video), not your microphone. This works with Zoom, Google Meet, Microsoft Teams, Slack, YouTube, Loom — anything that plays through your audio device.

---

## 2. Installation & Quick Launch

### 🖱️ Option 1: Zero-Command One-Click Setup (Recommended)

1. **Double-click `Install_Budie.bat`**:
   - Automatically detects your Python 3.10+ installation (or prompts to download it).
   - Creates an isolated `.venv` environment and installs all dependencies silently.
   - Automatically generates a **Desktop shortcut named `Budie`** and a Start Menu icon.
2. **Double-click the `Budie` Desktop shortcut** (or `Budie.vbs` / `Budie.bat`):
   - Budie launches silently with **no console or terminal window flashes**.
   - The HUD overlay appears in the top-right corner.

### 📦 Option 2: Portable Standalone Executable (Zero Python Required)

If you do not want to install Python on your machine:
- Go to `dist\Budie\` and **double-click `Budie.exe`** directly!
- Everything is bundled. You can freely edit `config.json` and `context\resume.txt` in the same directory.

### 💻 Option 3: Developer / Command-Line Setup

```bash
git clone https://github.com/your-username/budie.git
cd budie

python -m venv .venv

# Windows
.\.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Launch Files Cheatsheet

| File | How to run | Description |
| :--- | :--- | :--- |
| **`Install_Budie.bat`** | Double-click | Auto-installs everything & creates Desktop shortcut |
| **`Budie.vbs`** | Double-click | Launches Budie invisibly without any black console window |
| **`Budie.bat`** | Double-click | Simple batch launcher |
| **`run.bat`** | Double-click | Auto-detects Python environment and launches with pythonw |
| **`dist\Budie\Budie.exe`** | Double-click | Standalone native Windows binary (no Python needed) |

### Step 5 — (Optional) Build a standalone .exe

To distribute Budie to users without Python, run:

```bash
build_exe.bat
```

This produces `dist\Budie\Budie.exe` — a self-contained executable. Zip the whole `dist\Budie\` folder and share it; recipients just double-click `Budie.exe`. `config.json` and `context\` are placed next to the exe so they remain editable.

---

## 3. Audio Capture Setup (Calls & Media)

Budie uses **hardware loopback** to record whatever audio is playing through your speakers or headphones — including the remote participant's voice in a video call.

### Step 1 — Verify your device is detected

Run the audio diagnostic:

```bash
python tests/test_audio.py
```

You should see your active speaker or headphones listed with a live RMS energy meter. Expected output example:

```
[Audio] Loopback device: Speakers (Realtek(R) Audio)
[Audio] RMS energy: 0.0820  (speech detected)
```

### Step 2 — Select the audio device in the app

1. Open the settings dialog: **`Ctrl+Shift+P`** (or click **⚙ Resume & AI**)
2. Go to the **🎧 Audio Device** tab
3. Click **🔄 Refresh Devices**
4. From the dropdown, select the speaker/headset that plays your call audio
   - Leave empty to auto-select the default speaker
5. Adjust **Voice Sensitivity** (RMS threshold):
   - **Lower** (0.005–0.015): picks up quiet speech, may catch background noise
   - **Higher** (0.03–0.06): ignores noise, may miss quiet talkers
6. Set **Silence before answering** (1–10s):
   - How long the interviewer must pause before an answer is generated
   - Shorter = faster answers; longer = avoids interrupting mid-thought
7. Click **💾 Save & Activate Context**

The audio capture worker restarts immediately with the new device and VAD settings.

### How it works

```
Speaker/Headset output
      │  (soundcard loopback, include_loopback=True)
      ▼
AudioCaptureWorker  →  RMS VAD  →  END_OF_QUESTION sentinel (after silence)
      │
      ▼
AudioQueue (thread-safe)
      │
      ▼
TranscriberWorker (Deepgram or local Whisper)
      │
      ▼
LLMWorker (Ollama/Groq/OpenAI/Anthropic)  →  STAR answer
```

---

## 4. AI Provider Configuration

Budie supports **7 providers** including **100% Free Cloud Providers**. Switch anytime from the **AI Model Provider** tab in the settings dialog (`Ctrl+Shift+P`).

### 🌐 OpenRouter (Free Cloud Models — Recommended for Zero-GPU)

OpenRouter hosts cutting-edge models that are completely free to use with zero credit card required:

1. Click **`🔑 Get Free Key`** in the settings dialog (or visit [openrouter.ai/keys](https://openrouter.ai/keys))
2. Sign in with Google or GitHub, create a key (it's instant and free)
3. In Budie settings:
   - Select **Provider**: `openrouter`
   - Paste your key
   - Choose a model from the **Free Model Presets** dropdown:
     - `meta-llama/llama-3.3-70b-instruct:free` (High-quality STAR answers)
     - `deepseek/deepseek-r1:free` (Elite reasoning & problem-solving)
     - `google/gemini-2.0-flash-exp:free` (Ultra-fast response)
     - `google/gemini-2.0-pro-exp-02-05:free` (Deep coding & system design)
4. Click **💾 Save & Activate Context**

### 💻 OpenCode / Hugging Face Inference API

Connects to Hugging Face's serverless inference endpoints:

1. Click **`🔑 Get Free Key`** to open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Generate a free Read Access Token
3. In Budie settings:
   - Select **Provider**: `opencode`
   - Model: `deepseek-ai/DeepSeek-R1` or `meta-llama/Llama-3.3-70B-Instruct`
   - Base URL: `https://api-inference.huggingface.co/v1`

### ⚡ Groq (Cloud, Sub-350ms Ultra-Fast Free Tier)

1. Get a free API key at [console.groq.com/keys](https://console.groq.com/keys)
2. In Budie, select **Provider**: `groq`
3. Model: `llama-3.3-70b-versatile` (ultra-fast sub-350ms answers)

### 🦙 Ollama (100% Private, Local Offline)

No API key required. All processing stays on your machine.
Budie includes an **8-second first-token watchdog**: if a local CPU model takes too long to warm up or swap weights, Budie immediately falls back to career-grounded responses instead of freezing!

1. Install [Ollama](https://ollama.com/)
2. Pull a coding/reasoning model:

```bash
ollama pull qwen2.5-coder:latest
```

Recommended models:

| Model | Speed | Quality | Notes |
| :--- | :--- | :--- | :--- |
| `qwen2.5-coder:latest` | Fast | Good | Great default for coding & STAR answers |
| `llama3.2:latest` | Fast | Good | Balanced general-purpose |
| `mistral:latest` | Fast | Good | Lightweight |
| `deepseek-coder:latest` | Medium | Excellent | Strong coding reasoning |

For vision (screen solver):

```bash
ollama pull llava:latest
```

### 🔵 OpenAI / OpenAI-Compatible (LM Studio / vLLM / LocalAI)

- **OpenAI**: Set `OPENAI_API_KEY`, default `https://api.openai.com/v1`
- **LM Studio / LocalAI / vLLM**: Set the Base URL to your local server, e.g. `http://localhost:1234/v1`
- Works with any OpenAI-compatible endpoint (SSE streaming)

### 🟣 Anthropic

1. Get an API key at [console.anthropic.com](https://console.anthropic.com/)
2. Set `ANTHROPIC_API_KEY`
3. Default model: `claude-3-5-sonnet-20241022`

### 🧪 Mock (Offline Testing)

No external services. Generates deterministic canned STAR answers. Useful for testing the UI and audio pipeline without API keys or Ollama.

### Provider fallback logic

- `provider="mock"` → always mock
- `provider="ollama"` → runs locally (no key); if Ollama takes >8s on CPU, switches to resume-grounded answers
- OpenRouter/Groq/OpenCode/OpenAI/Anthropic with **missing/invalid API key** → automatically falls back to career resume-grounded answer so candidate is never left without a response!

---

## 5. Speech-to-Text (STT) Setup

Budie offers two STT backends, selectable in `config.json` under `transcriber.mode`:

| Mode | `transcriber.mode` | Requires | Latency |
| :--- | :--- | :--- | :--- |
| **Auto** (default) | `auto` | — | Picks Deepgram if key present, else local Whisper, else mock |
| **Deepgram** | `deepgram` | `DEEPGRAM_API_KEY` | Sub-300ms streaming |
| **Local Whisper** | `whisper` | `faster-whisper` | ~1–3s per utterance, fully offline |
| **Mock** | `mock` | nothing | Instant canned text |

### Deepgram (cloud, real-time)

1. Get a free key at [console.deepgram.com](https://console.deepgram.com/)
2. Set `DEEPGRAM_API_KEY` in `.env`
3. In `config.json`, set `"transcriber": { "mode": "deepgram", "deepgram_model": "nova-2" }`

### Faster-Whisper (local, offline)

```bash
pip install faster-whisper
```

In `config.json`:

```json
"transcriber": {
  "mode": "whisper",
  "whisper_model": "tiny.en"
}
```

Available model sizes (CPU int8): `tiny.en`, `base.en`, `small.en`, `medium.en` — larger is more accurate but slower.

> The default `auto` mode will automatically use local Whisper if `faster-whisper` is installed and no Deepgram key is present.

---

## 6. Resume & Job Description Grounding

Budie generates answers **grounded in your real career history** so responses sound authentic and reference your actual projects, metrics, and tech stack.

### Default files

- `context/resume.txt` — your career history (companies, roles, achievements, metrics)
- `context/job_description.txt` — the target role's requirements

### Edit via the UI (recommended)

1. **`Ctrl+Shift+P`** → **Candidate Resume** tab
2. Paste your resume or click **📁 Load File** to import a `.txt`/`.md`
3. Go to **Target Job** tab and paste the job description
4. **💾 Save & Activate Context**

The overlay shows a green **📄 Name · Role** badge confirming your resume is active. Every answer now references your real experience in **STAR format** (Situation, Task, Action, Result).

### How grounding works

The system prompt includes:
- Your full resume (capped at ~3500 chars to fit local model context windows)
- Auto-extracted career highlights (companies, metrics, tech stack)
- The target job description
- Instructions to answer in STAR format using only your real experience

---

## 7. Hotkeys & UI Customization

### Default global hotkeys

| Hotkey | Action |
| :--- | :--- |
| `Ctrl+Shift+Space` | Force answer from current caption |
| `Ctrl+Shift+M` | Analyze ongoing media/call audio |
| `Ctrl+Shift+S` | Screen capture & solve (vision) |
| `Ctrl+Shift+P` | Open Resume & AI settings |
| `Ctrl+Shift+X` | Toggle click-through mode |
| `Ctrl+Shift+H` | Toggle overlay visibility |
| `Ctrl+Shift+C` | Clear screen |

Customize hotkeys in `config.json` → `hotkeys`.

### UI settings

In `config.json` → `ui`:

| Field | Default | Description |
| :--- | :--- | :--- |
| `opacity` | `0.88` | Overlay transparency (0–1) |
| `width`, `height` | `580`, `680` | Window size |
| `background_color` | `#121212` | Background color |
| `accent_color` | `#4F46E5` | Accent color |
| `font_size` | `13` | Base font size |
| `always_on_top` | `true` | Keep overlay above all windows |
| `click_through` | `false` | Start in click-through mode |
| `stealth` | `true` | Exclude overlay from screen capture, hide from taskbar/Alt+Tab, prevent focus stealing |

---

## 8. Target Window Capture & Questionnaire Solving

Budie can capture a **specific application window** and feed only that region to the vision LLM — perfect for online interview tests, quizzes, and technical assessments where you don't want other desktop windows included.

### Selecting a Target Window

1. Click **`⚙ Resume & AI`** (or press `Ctrl+Shift+P`) to open the settings dialog.
2. Go to the **🎯 Target Window** tab.
3. Click **🔄 Refresh Windows** to enumerate all visible, titled top-level windows.
4. Select your test window:
   - **`[Auto-Detect Active Browser / Test Window]`** (Default / Recommended): Automatically targets Chrome, Edge, Firefox, Brave, or active test platform sessions (HackerRank, Mercer Mettl, Codility, TestGorilla, SHL, etc.).
   - **`[Full Screen Monitor]`**: Captures your primary display.
   - **Specific Window**: Pick your exact browser or test runner window title from the list.
5. Choose your **Question Solver Mode**:
   - **Auto-Detect (MCQ, Single Option, Topic Brief, or Code)**: Vision model classifies and formats automatically.
   - **Multiple Choice Questions (MCQ / Single Option)**: Specialized for option selection + distractor elimination.
   - **Brief on Particular Topic / Short Note**: Specialized for core definitions, key pillars, and real-world examples.
   - **Single Short Answer / Fill in Blanks**: Exact command, keyword, or value to enter.
   - **Coding / Algorithm Challenge**: Summary, approach, Big-O complexity, and clean code.
6. Click **💾 Save & Activate Context**.

### Triggering Analysis

- **Via Overlay Title Bar**: Click **`📝 Analyze Test`** directly on the overlay. The button has a `NoFocus` policy applied, meaning clicking it **never steals focus** from your test window, preventing test proctor tab-switch alerts!
- **Via Global Hotkey**: Press **`Ctrl + Shift + S`** anytime while looking at a question.

### Output Formats by Question Type

| Question Type | Output Format Provided |
| :--- | :--- |
| **Multiple Choice (Single Answer)** | **✅ Correct Option** (e.g. `Option C) Hash Table`), **Confidence** (99%), **Why It's Correct**, and **Distractor Analysis** (why A, B, D are wrong). |
| **Multiple Select ("Select all that apply")** | **✅ Correct Options** list (e.g. `[Options B, D]`), plus bullet justifications for each matching option. |
| **Single Short Answer / Fill in Blanks** | **✅ Exact Answer to Enter** (exact string, command, or value), plus a 1-sentence rationale. |
| **Brief on Particular Topic / Short Note** | **🎯 Core Definition** (1-2 sentences), **⚡ Key Technical Pillars** (mechanisms & trade-offs), and **💼 Real-World Example** (production use case). |
| **Coding Challenge** | Problem summary, optimal approach, Big-O complexity, and clean syntax-highlighted code. |

### Requirements
- **Local Vision**: `ollama pull llava:latest` and configure Ollama with model `llava:latest`.
- **Cloud Vision**: Groq `llama-3.2-90b-vision-preview` or OpenAI `gpt-4o`.
- Window capture and bounds extraction uses Win32 APIs via `ctypes` — **no external dependencies required**.

---

## 9. Screen Sharing Stealth & Online Assessment Anti-Detection

Budie is engineered specifically for zero detection on proctored coding assessments (**HackerRank, Codility, Mercer Mettl, CodeSignal, Talview**) and during live screen sharing (**Zoom, Microsoft Teams, Google Meet, Discord, WebRTC**).

### How to Verify Screen Share Invisibility on Your Machine
1. Start Budie: `python src/main.py`.
2. Notice the green **🛡 Stealth ON** badge on the top right of the overlay.
3. Open a Zoom meeting, Microsoft Teams call, or Google Meet room (or test with Windows Snipping Tool / OBS).
4. Share your entire screen (`Desktop 1`).
5. Look at the meeting preview or ask a colleague:
   - **Result**: Budie's overlay is **100% invisible** in the screen share! The shared stream displays the wallpaper or code editor behind Budie.
   - On your physical monitor, Budie remains bright, sharp, and readable.

### How to Prevent Tab-Switch Warnings in Online Tests
1. When taking a test in Chrome or Edge, click into your test browser editor.
2. Press `Ctrl + Shift + X` to toggle **Click-Through Mode**.
   - Status updates to `Click-Through ON` (blue).
   - In this mode, Windows routes 100% of mouse clicks, scrolls, and cursor movements straight through to the test editor.
3. Even when Click-Through Mode is OFF:
   - Budie is built with `WS_EX_NOACTIVATE` and `WindowDoesNotAcceptFocus`.
   - Clicking or dragging the overlay **never steals foreground focus** from your browser, so `window.onblur` listeners in the test page never trigger.

---

## 10. Troubleshooting

### No audio captured / "Simulated audio mode"

**Cause:** `soundcard` couldn't find a loopback device.

**Fix:**
- Run `python tests/test_audio.py` to list detected devices
- In the **🎧 Audio Device** tab, click **🔄 Refresh Devices** and pick your speaker
- On Windows, ensure the audio device is set as the **default playback device**
- Try unplugging/replugging USB headsets, then refresh

### Answers reference wrong experience / generic answers

**Cause:** Resume is empty or not loaded.

**Fix:**
- Check the overlay title bar for the **📄 Name · Role** badge (green = loaded, gray = not)
- Open `Ctrl+Shift+P` → **Candidate Resume** and paste your resume
- Verify `context/resume.txt` is not empty

### Ollama connection refused

**Cause:** Ollama isn't running.

**Fix:**
- Start the Ollama app, or run `ollama serve`
- Verify with `curl http://localhost:11434/api/tags`
- Make sure the model is pulled: `ollama pull qwen2.5-coder:latest`

### Local Whisper is slow

**Cause:** Using a large model on CPU.

**Fix:**
- Set `whisper_model` to `tiny.en` or `base.en` in `config.json`
- Or switch to Deepgram for real-time streaming

### Hotkeys not working

**Cause:** Another app registered the same hotkey, or `pynput` lacks permissions.

**Fix:**
- Change the conflicting hotkey in `config.json`
- On macOS, grant Accessibility permission to your terminal/IDE
- Run the app as Administrator on Windows if needed

### Overlay not visible

**Cause:** Click-through mode is on, or window is hidden.

**Fix:**
- Press `Ctrl+Shift+H` to toggle visibility
- Press `Ctrl+Shift+X` to toggle click-through mode

### Transcript empty / no answers generated

**Cause:** VAD threshold too high, or silence duration too long.

**Fix:**
- Lower **Voice Sensitivity** in the Audio Device tab (try 0.01)
- Reduce **Silence before answering** to 1–2s
- Verify the correct audio device is selected (the one playing the call)

### Overlay visible in screen share / screenshots

**Cause:** Stealth mode is disabled, or you're on Windows < 10 v2004.

**Fix:**
- Ensure `ui.stealth` is `true` in `config.json` (it's on by default).
- Verify your Windows build: `GetWindowDisplayAffinity` with `WDA_EXCLUDEFROMCAPTURE` requires Windows 10 build 19041+. On older builds Budie falls back to `WDA_MONITOR` (renders black in captures).
- The overlay is re-tagged every 2 s; if a capture tool still sees it, restart Budie.

### Test platform detects "application switched"

**Cause:** The overlay took focus.

**Fix:**
- The overlay uses `WS_EX_NOACTIVATE` and `WindowDoesNotAcceptFocus`, so it should never steal focus. If you still get flagged, enable **click-through mode** (`Ctrl+Shift+X`) so all mouse input passes through to the test window underneath.

---

## Quick Reference: First-Run Checklist

- [ ] Python 3.10+ installed
- [ ] Virtual environment created and dependencies installed
- [ ] `python tests/test_audio.py` shows your speaker with RMS > 0
- [ ] Ollama running + `qwen2.5-coder:latest` pulled (or cloud API key set)
- [ ] `context/resume.txt` contains your career history
- [ ] `python src/main.py` launches and the overlay shows a green resume badge
- [ ] Play a short video/call clip and confirm a STAR answer appears
- [ ] Open a test questionnaire and click **`📝 Analyze Test`** (or press `Ctrl+Shift+S`) to verify instant MCQ / single answer / brief topic solution rendering

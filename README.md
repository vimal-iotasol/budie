# Budie 🎙️
> **Ultra-Low Latency, Stealth AI Copilot for Live Interview Calls, Ongoing Media & Technical Problem Solving.**  
> *Grounded exclusively in your career history with support for 100% private local models (Ollama) and high-speed cloud providers.*

---

## 🌟 Highlights

- **🖱️ Zero-Command One-Click Run**: Double-click `Install_Budie.bat` to auto-install everything and create a desktop shortcut. Double-click `Budie` anytime to start the app—no terminal or command line required!
- **🔊 Ongoing Media & Call Audio Analysis**: Captures system audio from speakers, headphones, or any connected device (Zoom, Google Meet, Microsoft Teams, Slack huddles, YouTube, Loom videos) via hardware loopback—no virtual audio cable drivers needed.
- **💼 Candidate Resume Grounding**: Evaluates questions against **your actual career history** (`context/resume.txt`), generating personalized, metrics-driven responses following the **STAR framework** (Situation, Task, Action, Result).
- **🌐 Free Cloud AI Providers (OpenRouter, OpenCode, Groq)**: Built-in support for **100% free cloud models** on **OpenRouter** (e.g. `meta-llama/llama-3.3-70b-instruct:free`, `deepseek/deepseek-r1:free`, `google/gemini-2.0-flash-exp:free`), **OpenCode / HuggingFace**, and **Groq** (`llama-3.3-70b-versatile` under 350ms). One-click `🔑 Get Free Key` button in Settings opens free key portals directly.
- **🦙 100% Private Local Models (Ollama)**: Works out of the box with local models like `qwen2.5-coder:latest`, `llama3.2`, `mistral`, and `deepseek-coder` at `http://localhost:11434` with **zero API keys required** and zero data sent to external servers. Auto-watchdog prevents hangs if local CPU models take time.
- **🎙 Hybrid Speech-to-Text (STT)**: Sub-300ms live streaming via **Deepgram Nova-2** WebSocket OR **100% offline local transcription** via **Faster-Whisper** (`tiny.en` / `base.en` CPU int8).
- **🖥️ Screen OCR & Problem Solver**: Instant algorithmic, system-architecture, and **interview-questionnaire** solver (`Ctrl+Shift+S`) via vision models (`llama-3.2-90b-vision-preview` or Ollama `llava`). Target a **specific application window** (e.g., the test/quiz browser window) so only that region is captured and analyzed — supports multiple-choice, single-answer, and brief-topic questions.
- **🥷 Frameless Stealth Overlay**: Semi-transparent, always-on-top PyQt6 HUD hidden from the Windows taskbar and Alt+Tab switcher (`Qt.WindowType.Tool`), featuring single-key click-through mode (`Ctrl+Shift+X`).
- **👻 Anti-Detection & Screen-Sharing Invisibility**: The overlay is excluded from screen capture and screen sharing via `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` — it stays visible to you but appears black/absent in screenshots, Zoom/Teams sharing, and proctoring tools. It never steals focus (`WS_EX_NOACTIVATE`) so it won't trigger "application switched" detection, and it re-asserts always-on-top automatically.

---

## 🏗️ Architecture & Pipeline Flow

```mermaid
flowchart TD
    subgraph AudioEngine [1. System Audio Loopback]
        Speaker[Speakers / Headphones / Meeting Audio] -->|soundcard loopback| LoopbackWorker[AudioCaptureWorker]
        LoopbackWorker -->|RMS Energy VAD| AudioQueue[(Thread-safe Audio Queue)]
        LoopbackWorker -->|Rolling 60s Speech Buffer| SpeechMem[(Speech Memory)]
    end

    subgraph STTEngine [2. Speech-to-Text Engine]
        AudioQueue --> STTWorker[TranscriberWorker]
        STTWorker -.->|Cloud WebSocket| Deepgram[Deepgram Nova-2]
        STTWorker -.->|Offline Local| Whisper[Faster-Whisper CPU int8]
        Deepgram --> FinalText[Question Transcript]
        Whisper --> FinalText
    end

    subgraph LLMEngine [3. Career-Grounded AI Engine]
        FinalText --> LLMWorker[LLMWorker]
        ResumeContext[context/resume.txt + job_description.txt] --> PromptBuilder[STAR Grounding Prompt]
        PromptBuilder --> LLMWorker
        LLMWorker -.->|Local HTTP Stream| Ollama[Local Ollama: qwen2.5-coder]
        LLMWorker -.->|Cloud Stream| Groq[Groq Llama 3.3]
        LLMWorker -.->|Cloud Stream| OpenAI[OpenAI / vLLM / LM Studio]
        LLMWorker -.->|Cloud Stream| Anthropic[Anthropic Claude 3.5]
    end

    subgraph UIOverlay [4. Stealth PyQt6 Overlay HUD]
        LLMWorker -->|Live Token Stream| HUD[Always-on-top Frameless Overlay]
        ScreenCapture[MSS Primary Screen Grab] -->|Ctrl+Shift+S| VisionSolver[ScreenSolverWorker]
        VisionSolver --> HUD
    end
```

---

## ⌨️ Global Hotkeys & Interactive Feature Toggles Cheatsheet

| Overlay Button / Hotkey | Feature Toggle Action | Description & Toggle Behavior |
| :--- | :--- | :--- |
| **`📝 Analyze Test`** / `Ctrl+Shift+S` | **Toggle Test Analysis (ON / OFF)** | **Click to Activate / Deactivate**: Auto-detects active browser/test window, reads screen via OCR every 4s to detect changes, topologically extracts questions/options, and solves MCQs, single answers, topic briefs, or code. |
| **`🎧 Analyze Call`** / `Ctrl+Shift+M` | **Toggle Call Audio (ON / OFF)** | **Click to Activate / Deactivate**: Pauses and resumes loopback audio capture so call/speaker audio is only analyzed when desired. Runs immediate analysis on speech when toggled ON. |
| **`🖱️ Click-Thru`** / `Ctrl+Shift+X` / `Esc` | **Toggle Click-Through (ON / OFF)** | **Click to Activate / Deactivate**: Content area passes clicks 100% through to background apps. **To disable**: simply hover over the top header bar and click `🖱️ Click-Thru (ON)`, or press **`Ctrl+Shift+X`** / **`Esc`**. |
| **`🛡 Stealth ON`** | **Toggle Stealth Protection** | **Click to Activate / Deactivate**: Toggles OS screen-share exclusion (`WDA_EXCLUDEFROMCAPTURE`) on/off directly from the HUD. |
| `Ctrl + Shift + Space` | **Force Answer** | Triggers an immediate STAR answer from the current speech caption. |
| **`⚙ Resume & AI`** / `Ctrl+Shift+P` | **Settings & Context** | Opens dialog to target specific windows, edit resume, or select AI models. |
| `Ctrl + Shift + H` | **Toggle Visibility** | Instantly hides or shows the overlay window. |
| `Ctrl + Shift + C` | **Clear Screen** | Clears transcript captions and answer display. |

---

## 🚀 Zero-Command Quick Start (Double-Click & Run)

### 🖱️ Option A: Install & Run in 1-Click (No Commands!)
1. **Double-click `Install_Budie.bat`**:
   - Auto-detects Python (or guides you to download it if missing).
   - Sets up an isolated virtual environment (`.venv`) and installs all dependencies automatically.
   - Creates a **Desktop shortcut named `Budie`** and a Start Menu entry.
2. **Double-click the `Budie` icon on your Desktop** (or `Budie.vbs` / `Budie.bat`):
   - Budie launches silently with **zero terminal windows**.
   - The stealth HUD appears in the top-right corner, ready for calls, ongoing media, or screen tests!

### 📦 Option B: Standalone Portable Executable (No Python Required)
If you do not want to install Python on your machine:
- Open `dist\Budie\` and **double-click `Budie.exe`** directly!
- Everything (PyQt6, models engine, loopback audio, OCR) is self-contained. `config.json` and `context\` are directly editable right next to `Budie.exe`.

### 💻 Option C: Terminal / Developer Setup
```bash
git clone https://github.com/your-username/budie.git
cd budie
python -m venv .venv
.\.venv\Scripts\activate       # On Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

---

## 🌐 Free AI Providers (Zero Cost Setup)

Budie now natively supports high-speed **100% Free Cloud AI** so you don't need paid API keys or expensive local GPUs:

| Provider | Recommended Free Model | How to get a free key | Latency |
| :--- | :--- | :--- | :--- |
| **OpenRouter (Free)** | `meta-llama/llama-3.3-70b-instruct:free`<br>`deepseek/deepseek-r1:free`<br>`google/gemini-2.0-flash-exp:free`<br>`google/gemini-2.0-pro-exp-02-05:free` | 1. Go to [openrouter.ai/keys](https://openrouter.ai/keys)<br>2. Sign up with Google/GitHub and click **Create Key** (free)<br>3. Or in Budie, press `Ctrl+Shift+P` and click **`🔑 Get Free Key`**! | ~400ms – 1.2s |
| **OpenCode / Hugging Face** | `deepseek-ai/DeepSeek-R1`<br>`meta-llama/Llama-3.3-70B-Instruct` | Free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) | ~600ms – 1.5s |
| **Groq (Free Tier)** | `llama-3.3-70b-versatile` | Free key at [console.groq.com/keys](https://console.groq.com/keys) | **<350ms (Ultra-Fast)** |
| **Ollama (Local Offline)** | `qwen2.5-coder:latest`<br>`llama3.2:latest` | Install [ollama.com](https://ollama.com) & run `ollama pull qwen2.5-coder:latest` | Zero network (Offline) |

> 💡 **Quick Setup via GUI**: Press **`Ctrl+Shift+P`** (or click **⚙ Resume & AI**) inside Budie, choose **OpenRouter** or **Groq**, select one of the free models from the dropdown preset, paste your key, and click **💾 Save & Activate Context**.

---

## 🎧 Context-Aware Audio Answering & How It Works

## 📚 Local ServiceNow Documentation (Optional)

Budie can retrieve relevant passages from `ServiceNowDocs/markdown` and add them to local Ollama chat prompts. Retrieval uses a local SQLite FTS5 index, requires no additional Python packages, and does not run or send documents anywhere at application startup. The index command is incremental; unchanged files are skipped, changed files are refreshed, and deleted files are removed from the index.

1. Make sure Ollama is installed and your local text model is available. For example: `ollama pull qwen2.5-coder:latest`.
2. From the project directory, build the index explicitly:

   ```powershell
   .\.venv\Scripts\python.exe -m src.document_retriever
   ```

   The default index is written to `data/servicenow_docs.sqlite3`. To use another Markdown folder or index location, pass `--docs-dir` and `--index-path`.
3. Add this optional top-level section to `config.json` and set the provider to Ollama in Budie's AI settings:

   ```json
   "knowledge": {
     "enabled": true,
     "docs_dir": "ServiceNowDocs/markdown",
     "index_path": "data/servicenow_docs.sqlite3",
     "top_k": 5,
     "max_context_chars": 10000
   }
   ```

   Paths are relative to the project directory (or the directory containing `Budie.exe`). Restart Budie after changing the setting. With `enabled` omitted or `false`, the current prompt flow is unchanged. Retrieved documentation is only attached to Ollama requests; cloud providers and screenshot solving do not receive it. For a packaged build, create the index before running `build_exe.bat`; the build script copies an existing index next to `Budie.exe`. The 404 MB source documentation corpus is not bundled.

### Why Interview Speech Answering Stalled Previously & How It's Fixed:
1. **Instant Answer Progress**: The moment your interviewer finishes a question or pause, the HUD immediately updates with:
   `"⏳ Analyzing question & matching candidate career context..."` so you know an answer is actively being generated.
2. **Watchdog Protection (No Infinite Waiting)**: If a local model or remote network server takes longer than 8 seconds to return a token, Budie triggers an automatic fallback, delivering a comprehensive career-grounded STAR response based on your resume rather than leaving you hanging on a blank screen.
3. **Filler-Word & Pause Filtering**: Interviewer breaths, coughs, or short conversational tokens like *"uh"*, *"yeah"*, or *"okay"* during an answer no longer abort generation mid-flight.
4. **Header & Context Preservation**: The interviewer's exact transcribed question is permanently anchored at the top of the HUD (`Q: <question>`), followed by candidate career highlights and STAR talking points.

- `config.json` and `context\` are placed next to `Budie.exe` so they can be edited.
- The executable uses `console=False`, so no terminal window appears.
- Stealth features (screen-capture exclusion, no taskbar, no focus steal) work out of the box.

> **Build requirement:** `build_exe.bat` needs Python 3.10+ on the build machine. The resulting `.exe` runs on any Windows 10/11 PC without Python.

---

## 🎯 Target Window Capture & Online Test Questionnaire Solver

Budie captures and analyzes **the active test or questionnaire window** (instead of full-screen clutter) to reliably extract and solve questions during online assessments, hiring tests, and technical exams.

### 🧠 How Question Detection & Solving Works:
1. **Automatic Active Test Window Detection**:
   - Budie detects your active foreground browser (Chrome, Edge, Firefox, Brave) or test platform (**HackerRank, Codility, Mercer Mettl, TestGorilla, CodeSignal, HireVue, SHL, Glider, LeetCode**).
   - Automatically crops out top browser tabs and address bars (top ~75px) so only the questionnaire content is captured.
2. **Topological OCR Sorting**:
   - Pure-Python RapidOCR results are topologically clustered and ordered (left-to-right, top-to-bottom) so multiline question stems and option choices are never jumbled or scrambled.
3. **Exam Noise & Proctoring Stripper**:
   - Strips out exam chrome (*"Time Remaining"*, *"Flag for review"*, *"Next"*, *"Submit exam"*, *"Calculator"*, *"Question 12 of 60"*, *"Proctoring"*).
4. **Universal Option Recognition**:
   - Recognizes choices formatted as `A)`, `B.`, `[C]`, `(D)`, `Option E:`, `1.`, `2)`, radio bullets (`○ A`, `● B`), etc.
5. **Real-time Question Header**:
   - The HUD immediately anchors `Test Q: <extracted question text>` so you can verify in real-time that Budie is solving your exact exam question.

### Supported Question Types

| Type | Example | Output Format |
| :--- | :--- | :--- |
| **Multiple Choice (Single)** | "Which data structure is used for B-tree leaf nodes?" | **Option Letter & Text** + High Confidence % + Rationale + Distractor Elimination |
| **Multiple Select** | "Select all HTTP methods that are idempotent" | **All matching option letters** + breakdown of each choice |
| **Single Word / Short Answer** | "Command to recursively change Linux directory permissions" | Exact string or command `chmod -R 755` + technical justification |
| **Brief on a Particular Topic** | "Explain React Fiber architecture in brief" | 🎯 Core Definition + ⚡ Key Technical Pillars + 💼 Real-World Production Example |
| **Coding / Algorithm Challenge** | LeetCode / HackerRank problem | Problem Summary + Time/Space Complexity + Clean optimal solution code |

---

## 🛡️ Anti-Detection & Screen-Sharing Invisibility

Budie is built from the ground up to operate completely undetected during technical interviews, screen-sharing sessions, and online proctored assessments (such as **HackerRank, Codility, Mercer Mettl, CodeSignal, HireVue**, and browser-based test portals).

### 1. Zero Tab-Switching / Focus-Loss Protection (`window.onblur`)
Online assessment platforms track window changes using JavaScript listeners (`window.onblur`, `window.onfocusout`, `document.visibilitychange`). If an application steals focus or changes the Windows active foreground window, the platform immediately records an *“Application switched / Navigated away from test”* warning.

Budie completely eliminates this:
- **`WS_EX_NOACTIVATE` (0x08000000)**: Win32 Extended Window Style instructs Windows DWM that clicking, dragging, or updating the overlay will **never activate the window** or trigger `WM_KILLFOCUS` on the test browser.
- **`WindowDoesNotAcceptFocus` & `WA_ShowWithoutActivating`**: PyQt6 attributes ensure the window never participates in keyboard focus cycles or requests activation when streaming tokens or captions.
- **`NoFocus` Interactive Widgets**: All overlay buttons (Analyze Call, Settings, Close) have their Qt focus policy set to `NoFocus`. Clicking them never steals active focus from your code editor or browser.
- **Hardware Click-Through Mode (`Ctrl + Shift + X`)**: Applies Win32 `WS_EX_TRANSPARENT` + `WS_EX_LAYERED`. In this mode, all mouse clicks, scrolls, and cursor movements pass 100% directly through to whatever application or test is underneath, as if Budie were completely intangible air.

### 2. 100% Invisibility on Screen Sharing & Screenshots
When sharing your screen during an interview or when proctoring software captures screenshots of your monitor:
- **`SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` (0x00000011)**: Supported on Windows 10 (v2004+) and Windows 11.
- **Excluded from All Screen-Capture APIs**: Hardware-level exclusion from Windows Desktop Duplication API (DDA), GDI `BitBlt`, and Windows Graphics Capture (WGC).
- **Invisible in Meeting & Proctoring Software**:
  - **Zoom** screen share: **Budie does not appear at all.**
  - **Microsoft Teams** screen share: **Budie does not appear at all.**
  - **Google Meet & WebRTC (`getDisplayMedia`)**: **Budie does not appear at all.**
  - **Discord & OBS**: **Budie does not appear at all.**
  - **Proctoring Screenshot Tools** (Mettl, Proctorio, Talview, HackerRank proctor, CoCubes): Captures only the wallpaper, IDE, or browser behind Budie without any trace of the overlay.
- **Physical Monitor Display**: The overlay remains **100% visible, sharp, and readable** to you on your physical monitor.
- **Settings Dialog Protection**: Even the Career Context & AI Settings dialog (`Ctrl + Shift + P`) has `WDA_EXCLUDEFROMCAPTURE` applied automatically, keeping you fully protected even if settings are open.

### 3. Always-on-Top Z-Order Locking
- Re-asserts `HWND_TOPMOST` with `SWP_NOACTIVATE` every 2.0 seconds.
- Even if an aggressive online test platform switches to full-screen (F11 / HTML5 `requestFullscreen`), Budie stays safely visible above it without ever stealing focus.

### 4. Windows Taskbar & Alt+Tab Isolation
- Configured with `WS_EX_TOOLWINDOW` and `Qt.WindowType.Tool`.
- Budie **never appears in the Windows Taskbar** and **never appears in the Alt+Tab switcher**, leaving zero visual traces.

| Feature | Win32 / Qt Implementation | Protection Provided |
| :--- | :--- | :--- |
| **Screen Share Invisibility** | `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` | 100% invisible to Zoom, Teams, Meet, WebRTC, Discord, screenshots |
| **No Focus Stealing** | `WS_EX_NOACTIVATE` + `WindowDoesNotAcceptFocus` | Prevents `window.onblur` tab-switch warnings on test platforms |
| **Hardware Click-Through** | `WS_EX_TRANSPARENT` (`Ctrl+Shift+X`) | Mouse clicks pass directly through to browser/test underneath |
| **Taskbar Isolation** | `WS_EX_TOOLWINDOW` + `Qt.WindowType.Tool` | Hidden from Windows Taskbar and Alt+Tab |
| **Always-on-Top Lock** | `SetWindowPos(HWND_TOPMOST, SWP_NOACTIVATE)` | Remains visible even over aggressive fullscreen test windows |

---

## 📝 Application Window Targeting & Test Questionnaire Solver

Online assessments on platforms like **HackerRank, Mercer Mettl, Codility, TestGorilla, CodeSignal, SHL, iMocha, Glider AI, and HireVue** often feature timed multiple-choice questions, fill-in-the-blanks, or requests for brief technical explanations. Budie features a purpose-built window reader and question solver engine:

### 1. Specific Application Window Targeting
- **Window Isolation**: Instead of capturing other monitors or clutter on your desktop, select your specific test browser window (Chrome, Edge, Firefox, Brave) from the settings dialog (`Ctrl + Shift + P` → **🎯 Target Window**).
- **Auto-Browser & Test Platform Detection**: Select `[Auto-Detect Active Browser / Test Window]` (default). Budie will automatically locate the foreground browser running the assessment!
- **Bounding Box Crop**: Budie queries Win32 `GetWindowRect` to crop the screenshot precisely to the test window's dimensions.

### 2. Specialized Answer Engine & Structured Output
Budie formats solutions specifically for rapid reading under exam time limits:

1. **Multiple Choice Questions (MCQ) — Single Option Selection:**
   - **✅ Correct Option**: Highlighted boldly (e.g. `Option C) Hash Table`).
   - **Confidence**: High (98%+).
   - **Why It's Correct**: Direct 1-2 sentence technical justification.
   - **Distractor Analysis**: 1 line per remaining choice explaining why options A, B, or D are incorrect distractors.
2. **Multiple Select Questions (Choose All That Apply):**
   - **✅ Correct Options**: Clear bracketed list (e.g. `[Options B, D]`).
   - **Option-by-Option Breakdown**: Bullet explanations for why matching choices are valid and why unselected options do not apply.
3. **Single Short Answer / Fill-in-the-Blanks / Linux Commands / SQL Values:**
   - **✅ Exact Answer to Enter**: The precise command, formula, or string to type into the input box.
   - **Rationale**: 1-sentence technical explanation.
4. **Brief on a Particular Topic / Short Note:**
   - **🎯 Core Definition**: Crisp 1-2 sentence definition.
   - **⚡ Key Technical Pillars**: 3-4 structured bullet points covering internal mechanisms, architecture, and trade-offs.
   - **💼 Real-World Example**: A concrete production scenario demonstrating seniority.
5. **Coding / Algorithm Challenge:**
   - **Problem Summary & Constraints**
   - **Optimal Approach & Big-O Complexity** (Time & Space)
   - **Production-Ready Clean Solution Code**

### 3. One-Click Trigger & Hotkey
- **Overlay Button**: Click **`📝 Analyze Test`** directly on the overlay title bar. It has `NoFocus` policy applied so clicking it will **never steal focus** from the test window!
- **Global Hotkey**: Press **`Ctrl + Shift + S`** anytime while looking at a question.

---

## 📁 Project Directory Structure

```text
budie/
├── .env.example              # Template for API keys (Deepgram, Groq, OpenAI, Anthropic)
├── requirements.txt          # Core dependencies (PyQt6, soundcard, numpy, groq, faster-whisper, etc.)
├── config.json               # Application configuration (hotkeys, models, UI colors, audio device)
├── run.bat                   # 🖱️ Double-click launcher (auto-installs deps, no console window)
├── Budie.pyw                 # 🖱️ No-console launcher (pythonw)
├── build_exe.bat             # Build a standalone Budie.exe for distribution
├── budie.spec                # PyInstaller spec for the standalone exe
├── README.md                 # Project documentation
├── SETUP_GUIDE.md            # In-depth setup, audio tuning & provider guide
├── context/
│   ├── resume.txt            # Your candidate career history & metrics
│   └── job_description.txt   # Target role requirements & expectations
├── src/
│   ├── __init__.py
│   ├── main.py               # Main application controller & hotkey bridge
│   ├── config_loader.py      # Configuration, career parser & system prompt builder
│   ├── audio_capture.py      # Speaker loopback recorder & RMS energy VAD
│   ├── transcriber.py        # Speech-to-text (Deepgram WebSocket + Faster-Whisper local)
│   ├── llm_engine.py         # Multi-provider streaming engine (Ollama, Groq, OpenAI, Anthropic)
│   ├── screen_solver.py      # Screen capture + Vision problem solver (MCQ / coding / brief)
│   ├── window_utils.py       # Win32 window enumeration, bounds & extended styles
│   ├── stealth_window.py     # OS-level screen-share stealth (WDA) & focus protection
│   └── ui_overlay.py         # PyQt6 frameless stealth overlay & Settings Dialog
└── tests/
    ├── test_audio.py         # Diagnostic utility to list audio loopback devices & test RMS
    ├── test_llm.py           # Provider latency & token streaming test
    └── test_end_to_end.py    # 14-test automated end-to-end verification suite
```

---

## 🛠️ Testing & Automated Verification

Run the complete 14-stage automated test suite:
```bash
python tests/test_end_to_end.py
```

Tests verify:
1. `test_01`: Configuration loader & candidate resume career grounding
2. `test_02`: Audio capture & RMS energy VAD lifecycle
3. `test_03`: Transcriber worker pipeline
4. `test_04`: LLM streaming engine & STAR output formatting
5. `test_05`: Screen solver & base64 image optimization
6. `test_06`: UI overlay stealth properties & click-through toggling
7. `test_07`: Full application dry run integration
8. `test_08`: Local Ollama integration, model discovery (`/api/tags`), and live generation
9. `test_09`: Dynamic career context updates & provider switching
10. `test_10`: `CareerContextDialog` UI population & signal emission
11. `test_11`: Audio device listing & ongoing media audio analysis
12. `test_12`: PDF & DOCX async document extraction & drop widget
13. `test_13`: OS-level screen share stealth exclusion (`WDA_EXCLUDEFROMCAPTURE`) & focus isolation (`WS_EX_NOACTIVATE`)
14. `test_14`: Target window capture, auto-browser detection, MCQ distractor elimination, topic brief generation, and `[Analyze Test]` button verification

---

## 🔒 Privacy & Stealth Disclaimer

Budie is designed for personal preparation, technical learning, and interview practice. It runs with OS-level transparency flags (`Qt.WindowType.Tool`) and local processing modes (Ollama + local Whisper) to ensure your career data, screen, and audio streams never leave your local workstation when running in offline mode.

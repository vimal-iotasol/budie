"""Budie — Cross-Platform System Compatibility Scanner & Guided Installer.

Zero-dependency (Python stdlib-only) interactive setup application that works on any
new Windows, macOS, or Linux machine BEFORE virtual environments or PyQt6 are installed.

Usage:
    python setup_budie.py             # Launch Tactical Glass GUI Setup & Compatibility Wizard
    python setup_budie.py --check     # Print system compatibility report in terminal
    python setup_budie.py --json      # Emit machine-readable JSON diagnostic report
    python setup_budie.py --install   # Unattended setup: create .venv, install libs, create .env & verify
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional


ROOT_DIR = Path(__file__).resolve().parent

CORE_REQUIREMENTS: list[tuple[str, str, str, bool]] = [
    # (import_name, pip_package, purpose, required)
    ("PyQt6", "PyQt6>=6.6.0", "Stealth HUD overlay, Settings & History dialogs", True),
    ("soundcard", "soundcard>=0.4.3", "System speaker loopback audio capture", True),
    ("numpy", "numpy>=1.26.0", "Audio DSP, RMS VAD & waveform normalization", True),
    ("httpx", "httpx>=0.27.0", "Streaming HTTP client for AI providers", True),
    ("pydantic", "pydantic>=2.5.0", "Validated config & failover schemas", True),
    ("dotenv", "python-dotenv>=1.0.0", "Local .env API key management", True),
    ("mss", "mss>=9.0.1", "High-speed screen & target window capture", True),
    ("PIL", "Pillow>=10.0.0", "Image scaling, contrast & base64 encoding", True),
    ("pynput", "pynput>=1.7.6", "Global hotkeys & mouse coordination", True),
    ("faster_whisper", "faster-whisper>=1.0.0", "Offline CUDA/CPU speech recognition", False),
    ("pytesseract", "pytesseract>=0.3.10", "Python bridge to Tesseract-OCR (crisp word spacing)", False),
    ("rapidocr_onnxruntime", "rapidocr-onnxruntime>=1.3.0", "Pure-Python ONNX OCR fallback engine", False),
    ("pypdf", "pypdf>=4.0.0", "PDF resume, JD & knowledge doc parsing", False),
    ("docx", "python-docx>=1.0.0", "DOCX resume, JD & knowledge doc parsing", False),
    ("groq", "groq>=0.11.0", "Groq ultra-fast inference client", False),
    ("deepgram", "deepgram-sdk>=3.0.0", "Deepgram Nova-2 streaming STT client", False),
    ("openai", "openai>=1.0.0", "OpenAI-compatible client fallback", False),
]


@dataclass
class CheckResult:
    """Single compatibility or prerequisite check outcome."""

    key: str
    name: str
    status: str  # "ready" | "warn" | "missing"
    summary: str
    detail: str
    remediation: str = ""
    install_cmd: str = ""


@dataclass
class SystemReport:
    """Full host system compatibility and Budie installation report."""

    os_name: str
    os_release: str
    arch: str
    python_version: str
    python_ok: bool
    venv_exists: bool
    venv_python: str
    ram_gb: float
    disk_free_gb: float
    has_nvidia_gpu: bool
    gpu_name: str
    tesseract_path: str
    ollama_online: bool
    env_exists: bool
    docs_present: bool
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ready_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "ready")

    @property
    def missing_required_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "missing" and "Required" in c.detail)


def _get_venv_python(root_dir: Path = ROOT_DIR) -> Path:
    if os.name == "nt":
        return root_dir / ".venv" / "Scripts" / "python.exe"
    return root_dir / ".venv" / "bin" / "python"


def find_tesseract_binary() -> str:
    """Locate Tesseract-OCR executable across PATH and OS standard directories."""
    env_p = os.getenv("TESSERACT_PATH", "").strip()
    if env_p and os.path.isfile(env_p):
        return env_p
    which_p = shutil.which("tesseract")
    if which_p:
        return which_p
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        os.path.expandvars(r"%USERPROFILE%\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return ""


def _detect_ram_gb() -> float:
    try:
        if os.name == "nt":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif Path("/proc/meminfo").is_file():
            raw = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"MemTotal:\s+(\d+)\s+kB", raw)
            if m:
                return round(int(m.group(1)) / (1024 ** 2), 1)
        elif sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            return round(int(out) / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def _detect_nvidia_gpu() -> tuple[bool, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, ""
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        return bool(first), first
    except Exception:
        return False, ""


def _check_ollama_running() -> bool:
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _probe_python_packages(py_exe: Path) -> dict[str, bool]:
    """Check which libraries are importable in the target Python interpreter."""
    mod_names = [m for m, _, _, _ in CORE_REQUIREMENTS]
    if py_exe.resolve() == Path(sys.executable).resolve():
        return {m: (importlib.util.find_spec(m) is not None) for m in mod_names}
    if not py_exe.is_file():
        return {m: False for m in mod_names}
    code = (
        "import importlib.util, json, sys; "
        f"mods={mod_names!r}; "
        "print(json.dumps({m: (importlib.util.find_spec(m) is not None) for m in mods}))"
    )
    try:
        out = subprocess.check_output([str(py_exe), "-c", code], text=True, timeout=8, stderr=subprocess.DEVNULL)
        return dict(json.loads(out.strip()))
    except Exception:
        return {m: False for m in mod_names}


def _windows_build_number() -> int:
    if os.name != "nt":
        return 0
    try:
        return int(sys.getwindowsversion().build)
    except Exception:
        return 0


def detect_system_capabilities(root_dir: Path = ROOT_DIR) -> SystemReport:
    """Inspect OS, Python, GPU/CUDA, Tesseract, Audio Loopback, .venv & Python libraries."""
    os_name = platform.system()
    os_release = platform.release()
    arch = platform.machine() or "unknown"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    python_ok = sys.version_info >= (3, 10)

    venv_py = _get_venv_python(root_dir)
    venv_exists = venv_py.is_file()
    active_py = venv_py if venv_exists else Path(sys.executable)

    ram_gb = _detect_ram_gb()
    try:
        disk_free_gb = round(shutil.disk_usage(str(root_dir)).free / (1024 ** 3), 1)
    except Exception:
        disk_free_gb = 0.0

    has_gpu, gpu_name = _detect_nvidia_gpu()
    tess_path = find_tesseract_binary()
    ollama_ok = _check_ollama_running()
    env_exists = (root_dir / ".env").is_file()
    docs_present = (root_dir / "docs").is_dir() or (root_dir / "data" / "docs.sqlite3").is_file() or any(
        p.is_file() and "history" not in p.name for p in (root_dir / "data").glob("*.sqlite3")
    ) if (root_dir / "data").is_dir() else False

    pkg_map = _probe_python_packages(active_py)
    checks: list[CheckResult] = []

    # 1. OS & Stealth Screen-Share Compatibility
    if os_name == "Windows":
        win_build = _windows_build_number()
        stealth_ok = win_build >= 19041 or win_build == 0
        checks.append(CheckResult(
            key="os",
            name=f"Operating System (Windows {os_release} · Build {win_build or 'N/A'})",
            status="ready" if stealth_ok else "warn",
            summary="Full WASAPI loopback + WDA_EXCLUDEFROMCAPTURE stealth supported" if stealth_ok else "Windows 10 build < 19041 (partial WDA_MONITOR stealth)",
            detail=f"Required · {arch} · Native Win32 focus isolation & capture exclusion",
            remediation="" if stealth_ok else "Upgrade to Windows 10 2004+ (build 19041) or Windows 11 for full screen-share invisibility.",
        ))
    elif os_name == "Darwin":
        bh_hint = "Install BlackHole 2ch and create a Multi-Output Device in Audio MIDI Setup for call loopback capture."
        checks.append(CheckResult(
            key="os",
            name=f"Operating System (macOS {os_release} · {arch})",
            status="warn",
            summary="Supported (requires BlackHole 2ch + Accessibility permission)",
            detail="Required · macOS runs HUD UI & Whisper/Cloud AI; BlackHole routes call audio",
            remediation=bh_hint + " Grant Accessibility permission for global hotkeys.",
            install_cmd="brew install blackhole-2ch tesseract",
        ))
    else:
        pa_ok = bool(shutil.which("pactl") or shutil.which("pw-cli"))
        checks.append(CheckResult(
            key="os",
            name=f"Operating System ({os_name} {os_release} · {arch})",
            status="ready" if pa_ok else "warn",
            summary="PulseAudio / PipeWire detected" if pa_ok else "Install PipeWire/PulseAudio & PortAudio dev headers",
            detail="Required · Monitor sink provides loopback call capture",
            remediation="" if pa_ok else "Install PipeWire/PulseAudio, libportaudio2, and Qt xcb runtime libs.",
            install_cmd="sudo apt update && sudo apt install -y python3-venv python3-tk portaudio19-dev tesseract-ocr libxcb-cursor0",
        ))

    # 2. Python version
    py_cmd = "winget install -e --id Python.Python.3.11" if os_name == "Windows" else ("brew install python@3.11" if os_name == "Darwin" else "sudo apt install -y python3.11 python3.11-venv")
    checks.append(CheckResult(
        key="python",
        name=f"Python Runtime ({py_ver})",
        status="ready" if python_ok else "missing",
        summary="Compatible (Python 3.10+)" if python_ok else "Python 3.10 or newer is required",
        detail="Required · Target runtime: Python 3.10 – 3.12",
        remediation="" if python_ok else "Install Python 3.11 and verify 'Add Python to PATH' during setup.",
        install_cmd="" if python_ok else py_cmd,
    ))

    # 3. Hardware RAM & Disk
    hw_ok = (ram_gb == 0.0 or ram_gb >= 6.0) and (disk_free_gb == 0.0 or disk_free_gb >= 2.0)
    checks.append(CheckResult(
        key="hardware",
        name=f"Memory & Storage ({ram_gb or '?'} GB RAM · {disk_free_gb or '?'} GB free)",
        status="ready" if hw_ok else "warn",
        summary="Sufficient for PyQt6, OCR & local Whisper" if hw_ok else "Low RAM/disk — prefer Cloud STT/LLM or tiny.en Whisper",
        detail="Recommended >= 8 GB RAM, >= 3 GB disk space",
        remediation="" if hw_ok else "Set whisper_model to 'tiny.en' and use Groq / OpenRouter cloud providers.",
    ))

    # 4. GPU / CUDA
    checks.append(CheckResult(
        key="gpu",
        name="GPU Acceleration (NVIDIA CUDA)",
        status="ready" if has_gpu else "warn",
        summary=f"CUDA GPU detected: {gpu_name}" if has_gpu else "No NVIDIA GPU detected (using fast CPU int8 fallback)",
        detail="Optional · Speeds up Faster-Whisper transcription & local Ollama",
        remediation="" if has_gpu else "Not required: Budie runs Whisper cleanly in CPU int8 mode or via Deepgram/Groq cloud.",
    ))

    # 5. Virtual Environment
    checks.append(CheckResult(
        key="venv",
        name="Isolated Environment (.venv)",
        status="ready" if venv_exists else "missing",
        summary=f"Found: {venv_py}" if venv_exists else "Not created yet (click 'Install / Repair All' below)",
        detail="Required · Keeps Budie packages cleanly isolated from system Python",
        remediation="" if venv_exists else f"Run: {sys.executable} -m venv .venv",
        install_cmd=f'"{sys.executable}" -m venv "{root_dir / ".venv"}"',
    ))

    # 6. Core Required Libraries vs Optional Libraries
    missing_req = [pkg for mod, pkg, _, req in CORE_REQUIREMENTS if req and not pkg_map.get(mod, False)]
    missing_opt = [pkg for mod, pkg, _, req in CORE_REQUIREMENTS if not req and not pkg_map.get(mod, False)]
    req_status = "ready" if not missing_req else "missing"
    checks.append(CheckResult(
        key="pip_required",
        name="Core Python Libraries (PyQt6, Audio, Screen, HTTP)",
        status=req_status,
        summary="All core libraries installed" if not missing_req else f"Missing {len(missing_req)}: {', '.join(p.split('>=')[0] for p in missing_req)}",
        detail="Required · Needed to launch Budie HUD and capture audio/screen",
        remediation="" if not missing_req else "Click 'Install / Repair All' or run pip install -r requirements.txt inside .venv.",
        install_cmd=f'"{active_py}" -m pip install -r "{root_dir / "requirements.txt"}"',
    ))

    checks.append(CheckResult(
        key="pip_optional",
        name="AI, Speech & Document Libraries (Whisper, PDF, DOCX, OCR)",
        status="ready" if not missing_opt else "warn",
        summary="All optional engines installed" if not missing_opt else f"Missing {len(missing_opt)}: {', '.join(p.split('>=')[0] for p in missing_opt)}",
        detail="Recommended · Enables offline Whisper STT, RapidOCR fallback & PDF/DOCX parsing",
        remediation="" if not missing_opt else "Installed automatically by requirements.txt.",
    ))

    # 7. Tesseract-OCR Binary
    if os_name == "Windows":
        tess_cmd = "winget install -e --id UB-Mannheim.TesseractOCR"
    elif os_name == "Darwin":
        tess_cmd = "brew install tesseract"
    else:
        tess_cmd = "sudo apt install -y tesseract-ocr"
    checks.append(CheckResult(
        key="tesseract",
        name="Tesseract-OCR System Binary",
        status="ready" if tess_path else "warn",
        summary=f"Found: {tess_path}" if tess_path else "Not installed (RapidOCR fallback active, but Tesseract gives better word spacing)",
        detail="Recommended · Essential for crisp word spacing on bilingual quiz portals (e.g. MyGov)",
        remediation="" if tess_path else f"Install Tesseract-OCR via: {tess_cmd}",
        install_cmd="" if tess_path else tess_cmd,
    ))

    # 8. .env & Ollama readiness
    checks.append(CheckResult(
        key="env",
        name="API Keys File (.env) & Local Ollama",
        status="ready" if (env_exists or ollama_ok) else "warn",
        summary=(
            (".env configured" if env_exists else ".env missing (copy from .env.example)")
            + " · "
            + ("Ollama server running on :11434" if ollama_ok else "Ollama server not detected")
        ),
        detail="Optional · Configure NVIDIA, Groq, OpenRouter keys in .env or run local Ollama",
        remediation="" if env_exists else "Installer automatically creates .env from .env.example; edit keys via Settings (Ctrl+Shift+P).",
    ))

    # 9. Knowledge Base
    checks.append(CheckResult(
        key="knowledge",
        name="Local Knowledge Base (Indexed Custom Docs)",
        status="ready" if docs_present else "warn",
        summary="Indexed / local docs detected" if docs_present else "No local docs detected (add PDF/DOCX/MD files later via Settings)",
        detail="Optional · Document-first FTS5 search with technical acronym expansion",
        remediation="Click 'Add KB Doc' inside Budie Settings (Ctrl+Shift+P) or configure knowledge.docs_dir in config.json.",
    ))

    return SystemReport(
        os_name=os_name,
        os_release=os_release,
        arch=arch,
        python_version=py_ver,
        python_ok=python_ok,
        venv_exists=venv_exists,
        venv_python=str(venv_py),
        ram_gb=ram_gb,
        disk_free_gb=disk_free_gb,
        has_nvidia_gpu=has_gpu,
        gpu_name=gpu_name,
        tesseract_path=tess_path,
        ollama_online=ollama_ok,
        env_exists=env_exists,
        docs_present=docs_present,
        checks=checks,
    )


def build_install_commands(root_dir: Path = ROOT_DIR) -> list[tuple[str, list[str]]]:
    """Return ordered list of (step_label, argv) to create .venv and install Budie dependencies."""
    venv_dir = root_dir / ".venv"
    venv_py = _get_venv_python(root_dir)
    req_file = root_dir / "requirements.txt"
    steps: list[tuple[str, list[str]]] = []
    if not venv_py.is_file():
        steps.append(("Creating isolated Python environment (.venv)", [sys.executable, "-m", "venv", str(venv_dir)]))
    steps.append(("Upgrading pip, setuptools & wheel", [str(venv_py), "-m", "pip", "install", "--upgrade", "pip"]))
    steps.append(("Installing Budie requirements.txt", [str(venv_py), "-m", "pip", "install", "-r", str(req_file)]))
    return steps


def ensure_env_and_context_files(root_dir: Path = ROOT_DIR) -> list[str]:
    """Create .env and default context/ stubs safely if absent; never overwrite existing files."""
    created: list[str] = []
    env_example = root_dir / ".env.example"
    env_target = root_dir / ".env"
    if env_example.is_file() and not env_target.is_file():
        shutil.copyfile(env_example, env_target)
        created.append(".env")

    ctx_dir = root_dir / "context"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    resume_file = ctx_dir / "resume.txt"
    if not resume_file.is_file():
        resume_file.write_text(
            "Candidate Name: Update via Settings (Ctrl+Shift+P)\nRole: Senior Software Engineer\nExperience: Add your key projects, architecture decisions, and metrics here.\n",
            encoding="utf-8",
        )
        created.append("context/resume.txt")
    jd_file = ctx_dir / "job_description.txt"
    if not jd_file.is_file():
        jd_file.write_text(
            "Target Role: Paste target job requirements or load a PDF/DOCX file via Settings.\n",
            encoding="utf-8",
        )
        created.append("context/job_description.txt")
    return created


def run_unattended_install(
    root_dir: Path = ROOT_DIR,
    log_cb: Optional[Callable[[str], None]] = None,
    install_tesseract_win: bool = False,
) -> bool:
    """Execute full dependency setup cleanly and verify core imports."""
    log = log_cb or (lambda msg: print(msg, flush=True))

    created = ensure_env_and_context_files(root_dir)
    if created:
        log(f"[Init] Created initial config files: {', '.join(created)}")

    for label, cmd in build_install_commands(root_dir):
        log(f"\n==> {label}...")
        log(f"$ {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(root_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.rstrip()
            if clean:
                log(f"    {clean}")
        rc = proc.wait()
        if rc != 0:
            log(f"[ERROR] Step '{label}' failed with exit code {rc}.")
            return False

    if install_tesseract_win and os.name == "nt" and not find_tesseract_binary():
        winget = shutil.which("winget")
        if winget:
            log("\n==> Installing Tesseract-OCR via winget...")
            tcmd = [
                winget,
                "install",
                "-e",
                "--id",
                "UB-Mannheim.TesseractOCR",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ]
            subprocess.run(tcmd, check=False)

    # Create Windows shortcuts if Install_Budie helper script isn't used
    venv_py = _get_venv_python(root_dir)
    log("\n==> Running Post-Install Import Verification...")
    verify_code = (
        "import PyQt6, soundcard, numpy, httpx, pydantic, dotenv, mss, PIL, pynput; "
        "print('Core imports verified successfully.')"
    )
    res = subprocess.run([str(venv_py), "-c", verify_code], cwd=str(root_dir), capture_output=True, text=True)
    if res.returncode == 0:
        log(f"[OK] {res.stdout.strip()}")
        return True
    log(f"[ERROR] Verification failed: {res.stderr.strip()}")
    return False


def format_platform_guide(report: SystemReport) -> str:
    """Generate platform-specific setup & library documentation text."""
    lines = [
        f"DETECTED PLATFORM: {report.os_name} {report.os_release} ({report.arch}) · Python {report.python_version}",
        f"GPU / STT COMPUTE: {'NVIDIA CUDA GPU (' + report.gpu_name + ')' if report.has_nvidia_gpu else 'CPU int8 mode (Whisper tiny.en / base recommended)'}",
        "",
        "1. SYSTEM PREREQUISITES",
        "   - Python 3.10–3.12 (with tkinter & venv modules included)",
    ]
    if report.os_name == "Windows":
        lines.extend([
            "   - Windows 10 (build 19041 / 2004+) or Windows 11 for stealth WDA_EXCLUDEFROMCAPTURE",
            "   - Tesseract-OCR binary (recommended for crisp browser quiz OCR word spacing):",
            "       winget install -e --id UB-Mannheim.TesseractOCR",
            "   - Audio Loopback: Built-in Windows WASAPI loopback (no extra virtual cable required)",
        ])
    elif report.os_name == "Darwin":
        lines.extend([
            "   - Homebrew packages: brew install python@3.11 tesseract portaudio",
            "   - Virtual Audio Loopback (for Zoom/Meet/Teams speaker capture):",
            "       brew install blackhole-2ch",
            "       Create a Multi-Output Device in 'Audio MIDI Setup' combining Headphones + BlackHole 2ch",
            "   - Privacy & Security: Grant Screen Recording + Accessibility permissions to Terminal/IDE",
        ])
    else:
        lines.extend([
            "   - System libraries (Debian/Ubuntu):",
            "       sudo apt update && sudo apt install -y python3-venv python3-tk portaudio19-dev tesseract-ocr libxcb-cursor0 pipewire-pulse",
            "   - Audio Loopback: PulseAudio/PipeWire '*.monitor' sink is auto-detected by soundcard",
        ])

    lines.extend([
        "",
        "2. CORE & OPTIONAL PYTHON LIBRARIES (requirements.txt)",
    ])
    for _mod, pkg, desc, req in CORE_REQUIREMENTS:
        tag = "[REQUIRED]" if req else "[OPTIONAL]"
        lines.append(f"   - {pkg:<32} {tag}  {desc}")

    lines.extend([
        "",
        "3. AI PROVIDERS & KNOWLEDGE BASE SETUP",
        "   - Copy .env.example -> .env and enter at least one key (NVIDIA, Groq, OpenRouter, OpenAI, Anthropic)",
        "   - OR install Ollama locally (https://ollama.com) and run: ollama pull qwen2.5-coder:latest",
        "   - Click 'Add KB Doc' inside Settings (Ctrl+Shift+P) or set knowledge.docs_dir in config.json",
    ])
    return "\n".join(lines)


# =====================================================================
# Tactical Glass Light-First Setup GUI (Pure stdlib tkinter)
# =====================================================================

class BudieSetupGUI:
    """Interactive Compatibility Checker & One-Click Installer UI using Light Tactical Glass palette."""

    # Matches TACTICAL_THEMES["light"] from src/ui_overlay.py
    BG_APP = "#F8FAFC"
    BG_CARD = "#FFFFFF"
    BG_LOW = "#F1F5F9"
    BORDER = "#E2E8F0"
    INK = "#0F172A"
    INK_MUTED = "#475569"
    PRIMARY = "#4F46E5"
    PRIMARY_HOVER = "#4338CA"
    PRIMARY_SOFT = "#EEF2FF"
    PRIMARY_INK = "#3730A3"
    READY_BG = "#ECFDF5"
    READY_FG = "#065F46"
    WARN_BG = "#FFFBEB"
    WARN_FG = "#92400E"
    ERR_BG = "#FEF2F2"
    ERR_FG = "#991B1B"

    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import messagebox, scrolledtext, ttk

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox

        self.root = tk.Tk()
        self.root.title("Budie · System Compatibility & Guided Installer")
        self.root.geometry("920x680")
        self.root.minsize(760, 560)
        self.root.configure(bg=self.BG_APP)

        self._log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._installing = False
        self._scrolledtext_cls = scrolledtext.ScrolledText
        self._build_ui()
        self.refresh_scan()
        self._poll_log_queue()

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TNotebook", background=self.BG_APP, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=self.BG_LOW,
            foreground=self.INK_MUTED,
            padding=(14, 7),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.PRIMARY)],
            foreground=[("selected", "#FFFFFF")],
        )

        # Header Bar
        hdr = tk.Frame(self.root, bg=self.BG_CARD, highlightbackground=self.BORDER, highlightthickness=1)
        hdr.pack(fill="x", padx=16, pady=(14, 8))

        hdr_inner = tk.Frame(hdr, bg=self.BG_CARD)
        hdr_inner.pack(fill="x", padx=14, pady=10)

        tk.Label(hdr_inner, text="●", fg=self.PRIMARY, bg=self.BG_CARD, font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(
            hdr_inner,
            text="  Budie · Guided Setup & Compatibility Inspector",
            fg=self.INK,
            bg=self.BG_CARD,
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")

        self.lbl_summary_pill = tk.Label(
            hdr_inner,
            text="Scanning system...",
            bg=self.PRIMARY_SOFT,
            fg=self.PRIMARY_INK,
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.lbl_summary_pill.pack(side="right")

        # Tabs: Compatibility Matrix | Install Log & Output | OS Prerequisites Guide
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=6)

        # --- Tab 1: Compatibility Checklist ---
        tab_compat = tk.Frame(self.tabs, bg=self.BG_APP)
        self.tabs.add(tab_compat, text="  System Compatibility  ")

        canvas = tk.Canvas(tab_compat, bg=self.BG_APP, highlightthickness=0)
        sb = ttk.Scrollbar(tab_compat, orient="vertical", command=canvas.yview)
        self.cards_frame = tk.Frame(canvas, bg=self.BG_APP)
        self.cards_frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_win = canvas.create_window((0, 0), window=self.cards_frame, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(canvas_win, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True, padx=(2, 0), pady=4)
        sb.pack(side="right", fill="y", pady=4)

        # --- Tab 2: Live Installer Output ---
        tab_logs = tk.Frame(self.tabs, bg=self.BG_APP)
        self.tabs.add(tab_logs, text="  Installer Console  ")
        self.txt_log = self._scrolledtext_cls(
            tab_logs,
            wrap="word",
            bg="#0F172A",
            fg="#E2E8F0",
            font=("Consolas", 10),
            relief="flat",
            padx=10,
            pady=10,
        )
        self.txt_log.pack(fill="both", expand=True, padx=6, pady=6)

        # --- Tab 3: Complete Platform Setup Guide ---
        tab_guide = tk.Frame(self.tabs, bg=self.BG_APP)
        self.tabs.add(tab_guide, text="  Prerequisites & Libraries Guide  ")
        self.txt_guide = self._scrolledtext_cls(
            tab_guide,
            wrap="word",
            bg=self.BG_CARD,
            fg=self.INK,
            font=("Consolas", 9),
            relief="flat",
            padx=12,
            pady=12,
        )
        self.txt_guide.pack(fill="both", expand=True, padx=6, pady=6)

        # Options & Bottom Action Bar
        opts_row = tk.Frame(self.root, bg=self.BG_LOW, highlightbackground=self.BORDER, highlightthickness=1)
        opts_row.pack(fill="x", padx=16, pady=(4, 6))
        opts_inner = tk.Frame(opts_row, bg=self.BG_LOW)
        opts_inner.pack(fill="x", padx=12, pady=7)

        self.var_install_tess = tk.BooleanVar(value=(platform.system() == "Windows"))
        tk.Checkbutton(
            opts_inner,
            text="Also auto-install Tesseract-OCR on Windows (recommended for accurate browser quiz spacing)",
            variable=self.var_install_tess,
            bg=self.BG_LOW,
            fg=self.INK,
            selectcolor=self.BG_CARD,
            activebackground=self.BG_LOW,
            font=("Segoe UI", 9),
        ).pack(side="left")

        footer = tk.Frame(self.root, bg=self.BG_APP)
        footer.pack(fill="x", padx=16, pady=(2, 14))

        self.btn_rescan = tk.Button(
            footer,
            text="Re-Scan System",
            command=self.refresh_scan,
            bg=self.BG_CARD,
            fg=self.INK,
            activebackground=self.BG_LOW,
            relief="solid",
            bd=1,
            padx=14,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.btn_rescan.pack(side="left", padx=(0, 8))

        self.btn_install_tess = tk.Button(
            footer,
            text="Copy Tesseract Command",
            command=self._copy_tesseract_cmd,
            bg=self.BG_CARD,
            fg=self.INK,
            activebackground=self.BG_LOW,
            relief="solid",
            bd=1,
            padx=12,
            pady=7,
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        self.btn_install_tess.pack(side="left", padx=(0, 8))

        self.btn_launch = tk.Button(
            footer,
            text="Launch Budie",
            command=self._launch_budie,
            bg=self.READY_BG,
            fg=self.READY_FG,
            activebackground="#D1FAE5",
            relief="solid",
            bd=1,
            padx=14,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.btn_launch.pack(side="right", padx=(8, 0))

        self.btn_install = tk.Button(
            footer,
            text="Install / Repair All Dependencies",
            command=self._start_install,
            bg=self.PRIMARY,
            fg="#FFFFFF",
            activebackground=self.PRIMARY_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            padx=18,
            pady=8,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )
        self.btn_install.pack(side="right")

    def refresh_scan(self) -> None:
        report = detect_system_capabilities(ROOT_DIR)
        self._report = report

        total = len(report.checks)
        ready = report.ready_count
        if report.missing_required_count > 0:
            self.lbl_summary_pill.configure(
                text=f"{ready}/{total} Ready · Setup Needed",
                bg=self.WARN_BG,
                fg=self.WARN_FG,
            )
        else:
            self.lbl_summary_pill.configure(
                text=f"{ready}/{total} Checks Ready · System Compatible",
                bg=self.READY_BG,
                fg=self.READY_FG,
            )

        for w in self.cards_frame.winfo_children():
            w.destroy()

        tk = self.tk
        for chk in report.checks:
            card = tk.Frame(self.cards_frame, bg=self.BG_CARD, highlightbackground=self.BORDER, highlightthickness=1)
            card.pack(fill="x", padx=6, pady=4)

            top = tk.Frame(card, bg=self.BG_CARD)
            top.pack(fill="x", padx=12, pady=(8, 2))

            if chk.status == "ready":
                badge_txt, b_bg, b_fg = "READY", self.READY_BG, self.READY_FG
            elif chk.status == "warn":
                badge_txt, b_bg, b_fg = "OPTIONAL", self.WARN_BG, self.WARN_FG
            else:
                badge_txt, b_bg, b_fg = "MISSING", self.ERR_BG, self.ERR_FG

            tk.Label(
                top,
                text=badge_txt,
                bg=b_bg,
                fg=b_fg,
                font=("Consolas", 8, "bold"),
                padx=7,
                pady=2,
            ).pack(side="left", padx=(0, 8))
            tk.Label(top, text=chk.name, bg=self.BG_CARD, fg=self.INK, font=("Segoe UI", 10, "bold")).pack(side="left")

            tk.Label(
                card,
                text=chk.summary,
                bg=self.BG_CARD,
                fg=self.INK,
                font=("Segoe UI", 9),
                anchor="w",
                justify="left",
                wraplength=780,
            ).pack(fill="x", padx=12, pady=(2, 2))

            sub_txt = chk.detail + (f"  |  Fix: {chk.remediation}" if chk.remediation else "")
            tk.Label(
                card,
                text=sub_txt,
                bg=self.BG_CARD,
                fg=self.INK_MUTED,
                font=("Segoe UI", 8),
                anchor="w",
                justify="left",
                wraplength=780,
            ).pack(fill="x", padx=12, pady=(0, 8))

        self.txt_guide.configure(state="normal")
        self.txt_guide.delete("1.0", "end")
        self.txt_guide.insert("1.0", format_platform_guide(report))
        self.txt_guide.configure(state="disabled")

        self.btn_launch.configure(state="normal" if report.missing_required_count == 0 else "disabled")

    def _copy_tesseract_cmd(self) -> None:
        sys_name = platform.system()
        if sys_name == "Windows":
            cmd = "winget install -e --id UB-Mannheim.TesseractOCR"
        elif sys_name == "Darwin":
            cmd = "brew install tesseract"
        else:
            cmd = "sudo apt install -y tesseract-ocr"
        self.root.clipboard_clear()
        self.root.clipboard_append(cmd)
        self.messagebox.showinfo("Copied Command", f"Copied to clipboard:\n\n{cmd}")

    def _start_install(self) -> None:
        if self._installing:
            return
        self._installing = True
        self.btn_install.configure(state="disabled", text="Installing...")
        self.btn_rescan.configure(state="disabled")
        self.tabs.select(1)  # Switch to Installer Console tab
        self.txt_log.delete("1.0", "end")

        install_tess = bool(self.var_install_tess.get())

        def _worker() -> None:
            ok = run_unattended_install(
                ROOT_DIR,
                log_cb=lambda m: self._log_queue.put(("log", m)),
                install_tesseract_win=install_tess,
            )
            self._log_queue.put(("done", "1" if ok else "0"))

        threading.Thread(target=_worker, daemon=True).start()

    def _poll_log_queue(self) -> None:
        try:
            while True:
                kind, payload = self._log_queue.get_nowait()
                if kind == "log":
                    self.txt_log.insert("end", payload + "\n")
                    self.txt_log.see("end")
                elif kind == "done":
                    self._installing = False
                    self.btn_install.configure(state="normal", text="Install / Repair All Dependencies")
                    self.btn_rescan.configure(state="normal")
                    self.refresh_scan()
                    if payload == "1":
                        self.messagebox.showinfo(
                            "Setup Complete",
                            "Budie environment & dependencies installed successfully!\n\nClick 'Launch Budie' to start the overlay.",
                        )
                    else:
                        self.messagebox.showerror(
                            "Setup Incomplete",
                            "One or more installation steps failed. Check the Installer Console tab for details.",
                        )
        except queue.Empty:
            pass
        self.root.after(120, self._poll_log_queue)

    def _launch_budie(self) -> None:
        venv_py = _get_venv_python(ROOT_DIR)
        exe = str(venv_py if venv_py.is_file() else Path(sys.executable))
        if os.name == "nt":
            pyw = venv_py.parent / "pythonw.exe"
            if pyw.is_file():
                exe = str(pyw)
        subprocess.Popen([exe, str(ROOT_DIR / "src" / "main.py")], cwd=str(ROOT_DIR))
        self.root.destroy()

    def run(self) -> int:
        self.root.mainloop()
        return 0


def _print_cli_report(report: SystemReport) -> None:
    print(f"\nBudie System Compatibility Check ({report.os_name} {report.os_release} · {report.arch})")
    print("=" * 72)
    for chk in report.checks:
        tag = {"ready": "[READY]   ", "warn": "[WARN]    ", "missing": "[MISSING] "}.get(chk.status, "[INFO]    ")
        print(f"{tag}{chk.name}")
        print(f"          {chk.summary}")
        if chk.remediation:
            print(f"          Fix: {chk.remediation}")
    print("=" * 72)
    print(f"Summary: {report.ready_count}/{len(report.checks)} ready, {report.missing_required_count} required missing.\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Budie System Compatibility & Guided Installer")
    parser.add_argument("--check", action="store_true", help="Print compatibility check report in terminal")
    parser.add_argument("--json", action="store_true", help="Emit compatibility report as JSON")
    parser.add_argument("--install", action="store_true", help="Create .venv, install dependencies & create initial config files")
    parser.add_argument("--with-tesseract", action="store_true", help="Also attempt Tesseract-OCR winget install on Windows during --install")
    args = parser.parse_args(argv)

    if args.json:
        report = detect_system_capabilities(ROOT_DIR)
        print(json.dumps(asdict(report), indent=2))
        return 0

    if args.check:
        report = detect_system_capabilities(ROOT_DIR)
        _print_cli_report(report)
        return 0 if report.missing_required_count == 0 else 1

    if args.install:
        ok = run_unattended_install(ROOT_DIR, install_tesseract_win=args.with_tesseract)
        report = detect_system_capabilities(ROOT_DIR)
        _print_cli_report(report)
        return 0 if ok else 1

    try:
        gui = BudieSetupGUI()
        return gui.run()
    except Exception as exc:
        print(f"[INFO] GUI mode unavailable ({exc}); running terminal compatibility report...\n")
        report = detect_system_capabilities(ROOT_DIR)
        _print_cli_report(report)
        print("Run `python setup_budie.py --install` to set up .venv and all dependencies.")
        return 0 if report.missing_required_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

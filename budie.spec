# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Budie.

Build a standalone Windows distribution (one directory) so users can
double-click ``Budie.exe`` without installing Python.

Build with:  python -m PyInstaller budie.spec --clean
"""

from pathlib import Path

try:
    from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules
except Exception:  # pragma: no cover
    collect_all = None
    collect_data_files = None
    collect_submodules = None

block_cipher = None

ROOT = Path(SPECPATH).resolve()  # noqa: F821 (PyInstaller injects SPECPATH)

# Data files shipped alongside the frozen bundle.
datas = [
    (str(ROOT / "config.json"), "."),
    (str(ROOT / ".env.example"), "."),
    (str(ROOT / "context"), "context"),
]
binaries = []

# Hidden imports for libraries loaded lazily via try/except ImportError.
hiddenimports = [
    # Internal Budie modules (ensures lazy imports always bundle)
    "src.audio_capture",
    "src.config_loader",
    "src.conversation_store",
    "src.document_retriever",
    "src.hotkey_manager",
    "src.intelligent_agent",
    "src.llm_engine",
    "src.main",
    "src.screen_solver",
    "src.stealth_window",
    "src.transcriber",
    "src.ui_overlay",
    "src.window_utils",
    # Core networking, serialization & providers
    "groq",
    "openai",
    "anthropic",
    "deepgram",
    "httpx",
    "httpcore",
    "h11",
    "certifi",
    "dotenv",
    "pydantic",
    # Audio, Screen Capture & Input
    "mss",
    "PIL",
    "PIL.ImageGrab",
    "PIL.ImageOps",
    "PIL.ImageQt",
    "numpy",
    "soundcard",
    "soundcard.mediafoundation",
    "_cffi_backend",
    "pynput",
    "pynput.keyboard",
    "pynput.mouse",
    # Document extraction & SQLite FTS5
    "sqlite3",
    "pypdf",
    "docx",
    # Offline Speech-to-Text & OCR engines
    "faster_whisper",
    "ctranslate2",
    "tokenizers",
    "rapidocr_onnxruntime",
    "onnxruntime",
    "pytesseract",
    # PyQt6 UI & SVG icon renderer
    "PyQt6",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "PyQt6.QtSvg",
]

# Collect package assets/binaries required at runtime inside frozen EXE
if collect_data_files is not None:
    for pkg in ("certifi", "faster_whisper", "rapidocr_onnxruntime"):
        try:
            datas.extend(collect_data_files(pkg))
        except Exception:
            pass

if collect_submodules is not None:
    for pkg in ("deepgram", "pydantic", "PyQt6"):
        try:
            hiddenimports.extend(collect_submodules(pkg))
        except Exception:
            pass

if collect_all is not None:
    for pkg in ("ctranslate2", "onnxruntime"):
        try:
            p_datas, p_bins, p_mods = collect_all(pkg)
            datas.extend(p_datas)
            binaries.extend(p_bins)
            hiddenimports.extend(p_mods)
        except Exception:
            pass

# Deduplicate hiddenimports cleanly while preserving order
hiddenimports = list(dict.fromkeys(hiddenimports))

a = Analysis(
    ["src/main.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "pandas",
        "torch",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Budie",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Disable UPX to prevent corrupting Qt6 / ONNX / CTranslate2 DLLs
    console=False,  # No console window — GUI only
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Budie",
)

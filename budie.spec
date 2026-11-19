# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Budie.

Build a standalone Windows distribution (one directory) so users can
double-click ``Budie.exe`` without installing Python.

Build with:  python -m PyInstaller budie.spec --clean
"""

from pathlib import Path

block_cipher = None

ROOT = Path(SPECPATH).resolve()  # noqa: F821 (PyInstaller injects SPECPATH)

# Data files shipped next to the executable (config + career context).
datas = [
    (str(ROOT / "config.json"), "."),
    (str(ROOT / "context"), "context"),
]

# Hidden imports for libraries loaded lazily via try/except ImportError.
hiddenimports = [
    "groq",
    "openai",
    "anthropic",
    "httpx",
    "mss",
    "PIL",
    "PIL.ImageGrab",
    "PIL.ImageQt",
    "numpy",
    "soundcard",
    "sounddevice",
    "pypdf",
    "docx",
    "dotenv",
    "pydantic",
    "pynput",
    "pynput.keyboard",
    # faster-whisper and its heavy native deps
    "faster_whisper",
    "ctranslate2",
    "tokenizers",
    # OCR engine used for screenshot question detection
    "rapidocr_onnxruntime",
    "pytesseract",
    "cv2",
    # PyQt6 extras
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
]

a = Analysis(
    ["src/main.py"],
    pathex=[str(ROOT)],
    binaries=[],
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
    upx=True,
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
    upx=True,
    upx_exclude=[],
    name="Budie",
)

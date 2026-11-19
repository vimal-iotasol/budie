"""Budie no-console launcher.

Double-click this file (or associate ``.pyw`` with ``pythonw.exe``) to launch
the overlay without a console window. It also ensures the workspace root is on
``sys.path`` and installs missing dependencies on first run.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _deps_ok() -> bool:
    try:
        import PyQt6  # noqa: F401
        return True
    except ImportError:
        return False


def _install_deps() -> None:
    """Install requirements if the core dependency (PyQt6) is missing."""
    req = ROOT / "requirements.txt"
    if not req.exists():
        return
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-r", str(req)],
        cwd=str(ROOT),
    )


def main() -> int:
    if not _deps_ok():
        _install_deps()
    from src.main import main as _app_main  # noqa: WPS433

    return _app_main()


if __name__ == "__main__":
    sys.exit(main())

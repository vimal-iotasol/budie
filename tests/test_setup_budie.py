"""Tests for Budie's zero-dependency system compatibility scanner & guided installer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import setup_budie


class TestSetupBudie(unittest.TestCase):
    def test_detect_system_capabilities_and_guide(self) -> None:
        report = setup_budie.detect_system_capabilities(ROOT_DIR)
        self.assertTrue(report.os_name)
        self.assertTrue(report.python_ok, "Active test runtime must be Python 3.10+")
        keys = {c.key for c in report.checks}
        self.assertEqual(
            keys,
            {"os", "python", "hardware", "gpu", "venv", "pip_required", "pip_optional", "tesseract", "env", "knowledge"},
        )
        guide = setup_budie.format_platform_guide(report)
        self.assertIn("SYSTEM PREREQUISITES", guide)
        self.assertIn("PyQt6", guide)
        self.assertIn("faster-whisper", guide)

    def test_install_commands_and_env_stubs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / ".env.example").write_text("LLM_PROVIDER=ollama\n", encoding="utf-8")
            (tmp_root / "requirements.txt").write_text("PyQt6>=6.6.0\n", encoding="utf-8")

            created = setup_budie.ensure_env_and_context_files(tmp_root)
            self.assertIn(".env", created)
            self.assertIn("context/resume.txt", created)
            self.assertIn("context/job_description.txt", created)
            self.assertTrue((tmp_root / ".env").is_file())

            # Calling again must not overwrite existing user edits
            (tmp_root / ".env").write_text("LLM_PROVIDER=groq\n", encoding="utf-8")
            created_again = setup_budie.ensure_env_and_context_files(tmp_root)
            self.assertEqual(created_again, [])
            self.assertEqual((tmp_root / ".env").read_text(encoding="utf-8"), "LLM_PROVIDER=groq\n")

            cmds = setup_budie.build_install_commands(tmp_root)
            self.assertGreaterEqual(len(cmds), 2)
            self.assertIn("venv", cmds[0][1])
            self.assertIn("requirements.txt", cmds[-1][1][-1])

    def test_cli_json_and_gui_smoke(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT_DIR / "setup_budie.py"), "--json"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertIn("checks", data)
        self.assertGreaterEqual(len(data["checks"]), 8)

        # Verify Tactical Glass Setup GUI builds cleanly if tkinter is installed
        try:
            import tkinter  # noqa: F401
            gui = setup_budie.BudieSetupGUI()
            gui.root.update_idletasks()
            self.assertTrue(len(gui._report.checks) >= 8)
            gui.root.destroy()
        except Exception as exc:
            if "tkinter" in str(exc).lower() or "display" in str(exc).lower():
                self.skipTest(f"Tkinter GUI unavailable in environment: {exc}")
            raise


if __name__ == "__main__":
    unittest.main()

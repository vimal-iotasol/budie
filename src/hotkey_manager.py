"""Global hotkey listener using pynput with thread-safe PyQt6 signal emission.

Binds:
- Ctrl+Shift+Space: Force-trigger LLM answer from current transcript
- Ctrl+Shift+S: Capture screen and solve coding problem
- Ctrl+Shift+C: Clear transcripts and answer pane
- Ctrl+Shift+H: Toggle show/hide overlay
- Ctrl+Shift+X: Toggle click-through mode
"""

from __future__ import annotations

import logging
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

from src.config_loader import HotkeyConfig

logger = logging.getLogger(__name__)


class HotkeySignals(QObject):
    """Signals safely routed to Qt main event loop."""
    force_answer_triggered = pyqtSignal()
    screen_solve_triggered = pyqtSignal()
    clear_triggered = pyqtSignal()
    toggle_visibility_triggered = pyqtSignal()
    toggle_click_through_triggered = pyqtSignal()


class GlobalHotkeyManager:
    """Manages system-wide global hotkeys off the GUI thread."""

    def __init__(self, config: HotkeyConfig):
        self.config = config
        self.signals = HotkeySignals()
        self._listener = None
        self._is_active = False

    def start(self) -> bool:
        """Start global hotkey listener in background thread."""
        try:
            from pynput.keyboard import GlobalHotKeys

            hotkey_map = {
                self.config.force_answer: self.signals.force_answer_triggered.emit,
                self.config.screen_solve: self.signals.screen_solve_triggered.emit,
                self.config.clear: self.signals.clear_triggered.emit,
                self.config.toggle_visibility: self.signals.toggle_visibility_triggered.emit,
                self.config.toggle_click_through: self.signals.toggle_click_through_triggered.emit,
            }

            self._listener = GlobalHotKeys(hotkey_map)
            self._listener.start()
            self._is_active = True
            logger.info("Global hotkeys registered successfully:")
            for k in hotkey_map.keys():
                logger.info(f"  - {k}")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize global hotkeys: {e}")
            self._is_active = False
            return False

    def stop(self) -> None:
        """Stop hotkey listener."""
        if self._listener:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self._is_active = False

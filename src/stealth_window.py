"""Low-level Windows OS stealth and anti-tracking utilities for Budie.

Provides robust operating-system level protection against:
1. Online assessment & interview platform tab-switch / blur tracking:
   - Applies WS_EX_NOACTIVATE (0x08000000) so mouse clicks, drags, and rendering
     never steal foreground focus from the candidate's browser/IDE (preventing
     `window.onblur`, `document.onvisibilitychange`, and 'tab switch detected' warnings).
   - Configures Qt WindowDoesNotAcceptFocus and WA_ShowWithoutActivating.
   - Supports true hardware click-through (WS_EX_TRANSPARENT | WS_EX_LAYERED) passing
     all mouse clicks and scrolls directly through to the underlying assessment editor.
   - Isolates from the Windows Taskbar and Alt+Tab task switcher via WS_EX_TOOLWINDOW (0x00000080).

2. Screen sharing and screenshot detection (Zoom, Teams, Google Meet, WebRTC, Proctoring capture):
   - Sets SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE = 0x00000011).
   - Excludes the overlay from all Desktop Duplication API (DDA) streams, GDI BitBlt,
     Windows Graphics Capture (WGC), OBS, Zoom, Teams, Google Meet, Discord, and
     automated proctoring screenshot capture.
   - Renders the overlay strictly on the user's physical monitor, capturing the desktop
     or browser behind Budie seamlessly.

3. Always-on-top Z-order persistence:
   - Safely asserts HWND_TOPMOST with SWP_NOACTIVATE so aggressive fullscreen test
     windows never obscure Budie.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

logger = logging.getLogger(__name__)

# Win32 Constants
GWL_EXSTYLE = -20

# Extended Window Styles
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

# SetWindowPos Flags
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

# Window Display Affinity
WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011  # Windows 10 (2004+) & Windows 11


def is_windows() -> bool:
    """Return True if running on Microsoft Windows."""
    return sys.platform.startswith("win")


def _get_user32():
    """Retrieve user32 dll on Windows with configured function prototypes."""
    if not is_windows():
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    # GetWindowLongPtrW / SetWindowLongPtrW for 64-bit safe pointer handling
    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)

    get_long.restype = ctypes.c_ssize_t
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]

    set_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]

    user32.SetWindowPos.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]

    if hasattr(user32, "SetWindowDisplayAffinity"):
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]

    return user32, get_long, set_long


def enable_screen_share_stealth(hwnd: int) -> bool:
    """Exclude the window from screen sharing, screen recordings, and screenshots.

    Uses Windows 10 (2004+) / Windows 11 ``WDA_EXCLUDEFROMCAPTURE``. The window
    remains completely visible on the user's physical display, but is 100% invisible
    to Zoom, Microsoft Teams, Google Meet, WebRTC `getDisplayMedia`, Discord, OBS,
    and online proctoring screenshot tools.
    """
    if not is_windows() or not hwnd:
        return False

    try:
        dlls = _get_user32()
        if not dlls:
            return False
        user32, _, _ = dlls

        if not hasattr(user32, "SetWindowDisplayAffinity"):
            logger.warning("SetWindowDisplayAffinity not available on this Windows version")
            return False

        # Attempt modern WDA_EXCLUDEFROMCAPTURE (Win10 build 19041+ / Win11)
        res = user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        if res:
            logger.info("Screen share stealth active (WDA_EXCLUDEFROMCAPTURE applied to hwnd=%s)", hwnd)
            return True

        # Fallback to WDA_MONITOR if on legacy Windows 10 build
        res_fallback = user32.SetWindowDisplayAffinity(hwnd, WDA_MONITOR)
        if res_fallback:
            logger.info("Screen share stealth active (WDA_MONITOR applied to hwnd=%s)", hwnd)
            return True

        logger.warning("SetWindowDisplayAffinity returned 0 for hwnd=%s", hwnd)
        return False
    except Exception as exc:
        logger.warning("Failed to set screen share stealth: %s", exc)
        return False


def disable_screen_share_stealth(hwnd: int) -> bool:
    """Restore normal window capture affinity (visible in screen shares)."""
    if not is_windows() or not hwnd:
        return False

    try:
        dlls = _get_user32()
        if not dlls:
            return False
        user32, _, _ = dlls
        if hasattr(user32, "SetWindowDisplayAffinity"):
            return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_NONE))
        return False
    except Exception as exc:
        logger.warning("Failed to reset screen share stealth: %s", exc)
        return False


def apply_stealth_window_styles(hwnd: int, click_through: bool = False) -> bool:
    """Apply Win32 extended window styles for focus isolation and taskbar stealth.

    - WS_EX_NOACTIVATE: Window never steals focus when clicked or moved.
    - WS_EX_TOOLWINDOW: Hidden from Windows Taskbar and Alt+Tab switcher.
    - WS_EX_TOPMOST: Stays above normal application windows.
    - WS_EX_TRANSPARENT: (When click_through=True) All mouse events pass to browser underneath.
    """
    if not is_windows() or not hwnd:
        return False

    try:
        from ctypes import wintypes
        dlls = _get_user32()
        if not dlls:
            return False
        user32, get_long, set_long = dlls

        current_ex = get_long(hwnd, GWL_EXSTYLE)
        new_ex = current_ex | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST

        if click_through:
            new_ex |= (WS_EX_TRANSPARENT | WS_EX_LAYERED)
        else:
            new_ex &= ~WS_EX_TRANSPARENT

        set_long(hwnd, GWL_EXSTYLE, new_ex)

        # Trigger frame change to apply updated styles immediately without taking focus
        user32.SetWindowPos(
            hwnd,
            wintypes.HWND(0),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE,
        )
        logger.debug("Applied stealth window styles (hwnd=%s, click_through=%s, ex=%s)", hwnd, click_through, hex(new_ex))
        return True
    except Exception as exc:
        logger.warning("Failed to apply stealth window styles: %s", exc)
        return False


def ensure_window_topmost(hwnd: int) -> bool:
    """Re-assert HWND_TOPMOST position without stealing focus or activating."""
    if not is_windows() or not hwnd:
        return False

    try:
        from ctypes import wintypes
        dlls = _get_user32()
        if not dlls:
            return False
        user32, _, _ = dlls

        return bool(
            user32.SetWindowPos(
                hwnd,
                wintypes.HWND(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        )
    except Exception as exc:
        logger.debug("Failed to ensure topmost window: %s", exc)
        return False


def get_foreground_window() -> int:
    """Get the HWND of the currently active foreground window."""
    if not is_windows():
        return 0
    try:
        dlls = _get_user32()
        if not dlls:
            return 0
        user32, _, _ = dlls
        return int(user32.GetForegroundWindow())
    except Exception:
        return 0


def restore_foreground_window(hwnd: int) -> bool:
    """Restore foreground focus to a specified window (e.g. candidate's browser)."""
    if not is_windows() or not hwnd:
        return False
    try:
        dlls = _get_user32()
        if not dlls:
            return False
        user32, _, _ = dlls
        return bool(user32.SetForegroundWindow(hwnd))
    except Exception:
        return False

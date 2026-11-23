"""Window enumeration and capture-region helpers.

On Windows, uses the Win32 ``user32`` API via :mod:`ctypes` to list visible
top-level windows and their bounding rectangles, so Budie can capture a
*specific* application window (e.g. an online test platform) instead of the
whole screen.

On non-Windows platforms the functions return empty results so callers can fall
back to full-screen capture.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class WindowInfo:
    """A visible top-level window."""

    hwnd: int
    title: str
    rect: tuple[int, int, int, int]  # (left, top, right, bottom)

    @property
    def width(self) -> int:
        return max(0, self.rect[2] - self.rect[0])

    @property
    def height(self) -> int:
        return max(0, self.rect[3] - self.rect[1])

    def to_tuple(self) -> tuple[int, int, int, int]:
        """Return (x, y, width, height) for screen capture."""
        return (self.rect[0], self.rect[1], self.width, self.height)


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def list_visible_windows() -> list[WindowInfo]:
    """Return visible top-level windows with non-empty titles and valid bounds.

    Windows that are minimized, have no title, or are system windows are
    filtered out.
    """
    if not _is_windows():
        return []

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    windows: list[WindowInfo] = []
    seen_hwnds: set[int] = set()

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def enum_callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        if hwnd in seen_hwnds:
            return True

        # Skip Budie's own stealth overlay so it never appears in the
        # target-window picker.
        try:
            if user32.GetPropW(hwnd, _STEALTH_PROP):
                return True
        except Exception:
            pass

        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True

        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True

        # Skip minimized / zero-size windows.
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width < 50 or height < 50:
            return True

        seen_hwnds.add(hwnd)
        windows.append(
            WindowInfo(
                hwnd=hwnd,
                title=title,
                rect=(rect.left, rect.top, rect.right, rect.bottom),
            )
        )
        return True

    try:
        user32.EnumWindows(enum_callback, 0)
    except Exception as exc:
        logger.warning(f"EnumWindows failed: {exc}")

    return windows


KNOWN_TEST_AND_BROWSER_KEYWORDS = (
    # Online assessment, questionnaire & test platforms
    "skillcertpro",
    "servicenow",
    "hackerrank",
    "codility",
    "mettl",
    "testgorilla",
    "codesignal",
    "hirevue",
    "shl",
    "imocha",
    "glider",
    "leetcode",
    "assessment",
    "exam",
    "quiz",
    "mygov",
    "viksit",
    "nta",
    "upsc",
    "ssc",
    "questionnaire",
    "test",
    "interview",
    # Major browsers hosting online assessments
    "chrome",
    "edge",
    "firefox",
    "brave",
    "opera",
    "vivaldi",
)


def get_foreground_test_window() -> WindowInfo | None:
    """Return the currently focused/active window if it's a candidate test window."""
    if not _is_windows():
        return None
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd or not user32.IsWindowVisible(hwnd):
        return None
    try:
        if user32.GetPropW(hwnd, _STEALTH_PROP):
            return None
    except Exception:
        pass
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return None
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.strip()
    if not title:
        return None
    # Skip Windows desktop / taskbar / explorer shells
    if title.lower() in ("program manager", "windows input experience", "task switching"):
        return None
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width < 300 or height < 200:
        return None
    return WindowInfo(hwnd=hwnd, title=title, rect=(rect.left, rect.top, rect.right, rect.bottom))


def find_test_or_browser_window() -> WindowInfo | None:
    """Find the best matching visible window running an online test or browser.

    Checks the foreground window first, then traverses visible windows in Z-order
    (top-to-bottom) so the active browser or assessment right in front of the user
    is selected first.
    """
    # 1. Foreground window check: If the candidate has their test window in focus
    fg = get_foreground_test_window()
    if fg is not None:
        title_lower = fg.title.lower()
        for kw in KNOWN_TEST_AND_BROWSER_KEYWORDS:
            if kw in title_lower:
                return fg

    windows = list_visible_windows()
    if not windows:
        return fg

    # 2. Priority: traverse windows in Z-order (topmost active browser/test window first)
    for w in windows:
        title_lower = w.title.lower()
        if any(kw in title_lower for kw in KNOWN_TEST_AND_BROWSER_KEYWORDS):
            return w

    # 3. Fallback to any valid foreground application or first top-level window
    return fg or (windows[0] if windows else None)


_DYNAMIC_TITLE_PATTERNS = (
    re.compile(r"-\s*page\s+\d+\s+of\s+\d+", re.IGNORECASE),
    re.compile(r"page\s+\d+\s*(?:of\s*\d+)?", re.IGNORECASE),
    re.compile(r"pg\.?\s*\d+", re.IGNORECASE),
    re.compile(r"question\s+\d+\s*(?:of\s*\d+)?", re.IGNORECASE),
    re.compile(r"q\.?\s*\d+", re.IGNORECASE),
    re.compile(r"\(\d+\s*/\s*\d+\)", re.IGNORECASE),
    re.compile(r"\b\d+\s+of\s+\d+\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", re.IGNORECASE),
    re.compile(r"^\(\d+\)\s*", re.IGNORECASE),
)

_TITLE_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "page",
    "pages", "portal", "home", "online", "system", "dashboard"
}


def clean_window_title(title: str) -> str:
    """Normalize window title by stripping dynamic page numbers, timers, and badges."""
    t = (title or "").lower()
    for pat in _DYNAMIC_TITLE_PATTERNS:
        t = pat.sub(" ", t)
    # Normalize punctuation & whitespace
    t = re.sub(r"[\-\–\—\|\•\·\:\_]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def window_title_similarity(needle: str, candidate: str) -> float:
    """Calculate match score between requested title and a visible window title (0.0 to 1.0)."""
    n_lower = (needle or "").lower().strip()
    c_lower = (candidate or "").lower().strip()
    if not n_lower or not c_lower:
        return 0.0

    # 1. Exact match
    if n_lower == c_lower:
        return 1.0

    # 2. Substring match (either direction)
    if n_lower in c_lower or c_lower in n_lower:
        return 0.9

    # 3. Dynamic-cleaned match (page numbers / timers stripped)
    clean_n = clean_window_title(needle)
    clean_c = clean_window_title(candidate)
    if clean_n and clean_c:
        if clean_n == clean_c:
            return 0.88
        if clean_n in clean_c or clean_c in clean_n:
            return 0.82

    # 4. Token overlap
    tokens_n = set(re.findall(r"\b[a-z0-9]{3,}\b", clean_n))
    tokens_c = set(re.findall(r"\b[a-z0-9]{3,}\b", clean_c))
    if not tokens_n or not tokens_c:
        return 0.0

    meaningful_n = tokens_n - _TITLE_STOPWORDS
    meaningful_c = tokens_c - _TITLE_STOPWORDS
    if not meaningful_n:
        meaningful_n = tokens_n
    if not meaningful_c:
        meaningful_c = tokens_c

    intersection = meaningful_n & meaningful_c
    score = 0.0
    if intersection:
        score = len(intersection) / len(meaningful_n)
        if len(intersection) >= 2 and score >= 0.35:
            score = max(score, 0.72)

    # 5. Browser window tab transition & Quiz portal heuristics:
    # If both needle and candidate belong to the same browser (Chrome, Edge, Firefox, Brave, etc.)
    # and either both involve quizzes/tests/exams/assessments or needle was a portal in that browser:
    test_kw = (
        "quiz", "exam", "test", "assessment", "questionnaire",
        "mygov", "viksit", "servicenow", "hackerrank", "codility"
    )
    n_has_test = any(k in n_lower for k in test_kw)
    c_has_test = any(k in c_lower for k in test_kw)

    browsers = (
        "google chrome", "chrome", "microsoft edge", "edge",
        "mozilla firefox", "firefox", "brave", "opera", "vivaldi"
    )
    n_b = next((b for b in browsers if b in n_lower), None)
    c_b = next((b for b in browsers if b in c_lower), None)
    if n_b and c_b and (n_b in c_b or c_b in n_b):
        if n_has_test and c_has_test:
            score = max(score, 0.85)
        elif n_has_test or c_has_test:
            score = max(score, 0.70)
    elif n_has_test and c_has_test and (intersection or "mygov" in n_lower or "mygov" in c_lower):
        score = max(score, 0.65)

    return score


def find_window_by_title(title_substring: str, fallback_to_active: bool = False) -> WindowInfo | None:
    """Find the visible window that best matches ``title_substring``.

    Special values:
    - ``"[auto-detect active browser / test window]"``, ``"auto_browser"``, ``"auto"``:
      automatically finds any active browser or assessment test window.
    - ``""`` or ``"[full screen monitor]"``: returns ``None`` (signals full-screen capture).
    - Otherwise performs intelligent multi-level matching:
      1. Direct case-insensitive substring
      2. Dynamic page-agnostic & token similarity matching (resolving changed test pages/tabs)
      3. Never snaps to random active foreground windows when a manual window is configured
         unless ``fallback_to_active=True`` is explicitly requested.
    """
    if not title_substring:
        return find_test_or_browser_window() if fallback_to_active else None
    needle = title_substring.strip()
    needle_lower = needle.lower()
    if needle_lower in ("[full screen monitor]", "[fullscreen]", "fullscreen", "full screen", "full", ""):
        return None
    if needle_lower in (
        "[auto-detect active browser / test window]",
        "auto_browser",
        "auto-browser",
        "auto",
        "browser",
        "test",
    ):
        return find_test_or_browser_window()

    windows = list_visible_windows()
    if not windows:
        return find_test_or_browser_window() if fallback_to_active else None

    # Priority 1: Direct substring search
    for w in windows:
        if needle_lower in w.title.lower():
            return w

    # Priority 2: Intelligent similarity matching (handling test page transitions e.g. Page 5 -> Page 6)
    best_score = 0.0
    best_window: WindowInfo | None = None
    for w in windows:
        score = window_title_similarity(needle, w.title)
        if score > best_score:
            best_score = score
            best_window = w

    if best_window is not None and best_score >= 0.45:
        logger.info(
            "find_window_by_title matched configured %r with visible window %r (score=%.2f)",
            needle, best_window.title, best_score,
        )
        return best_window

    # Priority 3: Browser tab heuristic: If needle was configured for a specific browser
    # (e.g. Google Chrome, Edge, etc.) and that specific tab navigated to a quiz/exam/test page,
    # find any visible window of that same browser running an assessment/quiz.
    browsers = (
        "google chrome", "chrome", "microsoft edge", "edge",
        "mozilla firefox", "firefox", "brave", "opera", "vivaldi"
    )
    needle_browser = next((b for b in browsers if b in needle_lower), None)
    if needle_browser and windows:
        for w in windows:
            w_lower = w.title.lower()
            if needle_browser in w_lower and any(
                kw in w_lower for kw in ("quiz", "exam", "test", "assessment", "mygov", "viksit", "questionnaire")
            ):
                logger.info(
                    "find_window_by_title matched browser window %r via quiz tab heuristic for needle %r",
                    w.title, needle,
                )
                return w

    # Priority 4: Fallback only if caller explicitly requested fallback_to_active=True
    if fallback_to_active:
        return find_test_or_browser_window()

    return None


def get_window_bounds(title_substring: str) -> tuple[int, int, int, int] | None:
    """Return (x, y, width, height) of the matching window, or ``None``."""
    win = find_window_by_title(title_substring)
    if win is None:
        return None
    return win.to_tuple()


# ---------------------------------------------------------------------------
# Stealth / anti-detection helpers
# ---------------------------------------------------------------------------
# These make the overlay invisible to screen capture / screen sharing, hidden
# from the taskbar and Alt+Tab, unable to steal focus, and always on top.

# Window display affinity values (Win32).
WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011  # Windows 10 v2004+ (build 19041)

# Extended window styles.
GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000

# SetWindowPos constants.
HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_NOZORDER = 0x0004
SWP_FRAMECHANGED = 0x0020

# Window property used to tag Budie's own overlay so list_visible_windows can
# skip it.
_STEALTH_PROP = "BudieStealthOverlay"


def _get_user32():
    if not _is_windows():
        return None
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    if not hasattr(user32, "_budie_configured"):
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
        user32._budie_configured = True
    return user32


def _get_window_long_ptr():
    user32 = _get_user32()
    if user32 is None:
        return None, None
    import ctypes
    from ctypes import wintypes
    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
    get_long.restype = ctypes.c_ssize_t
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    set_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    return get_long, set_long


def _windows_build() -> int:
    """Return the Windows build number, or 0 if unavailable."""
    if not _is_windows():
        return 0
    try:
        import sys
        return sys.getwindowsversion().build
    except Exception:
        return 0


def supports_exclude_from_capture() -> bool:
    """Return True if the OS supports WDA_EXCLUDEFROMCAPTURE (Win10 2004+)."""
    return _windows_build() >= 19041


def set_window_display_affinity(hwnd: int, affinity: int = WDA_EXCLUDEFROMCAPTURE) -> bool:
    """Exclude the window from screen capture / screen sharing.

    On Windows 10 v2004+ uses ``WDA_EXCLUDEFROMCAPTURE`` (window is completely
    absent from screenshots and screen sharing). On older builds falls back to
    ``WDA_MONITOR`` (window renders black in captures).

    Returns True on success.
    """
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        from ctypes import wintypes
        if hasattr(user32, "SetWindowDisplayAffinity"):
            user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
            user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            res = user32.SetWindowDisplayAffinity(int(hwnd), affinity)
            if res:
                return True
            if affinity == WDA_EXCLUDEFROMCAPTURE:
                return bool(user32.SetWindowDisplayAffinity(int(hwnd), WDA_MONITOR))
        return False
    except Exception as exc:
        logger.warning("SetWindowDisplayAffinity failed: %s", exc)
        return False


def add_extended_styles(hwnd: int, *styles: int) -> bool:
    """Add the given extended window styles to ``hwnd`` and apply immediately."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        from ctypes import wintypes
        get_long, set_long = _get_window_long_ptr()
        if not get_long or not set_long:
            return False
        current = get_long(int(hwnd), GWL_EXSTYLE)
        combined = current
        for s in styles:
            combined |= s
        if combined != current:
            set_long(int(hwnd), GWL_EXSTYLE, combined)
            user32.SetWindowPos(
                int(hwnd),
                wintypes.HWND(0),
                0, 0, 0, 0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE,
            )
        return True
    except Exception as exc:
        logger.warning("add_extended_styles failed: %s", exc)
        return False


def remove_extended_styles(hwnd: int, *styles: int) -> bool:
    """Remove the given extended window styles from ``hwnd`` and apply immediately."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        from ctypes import wintypes
        get_long, set_long = _get_window_long_ptr()
        if not get_long or not set_long:
            return False
        current = get_long(int(hwnd), GWL_EXSTYLE)
        combined = current
        for s in styles:
            combined &= ~s
        if combined != current:
            set_long(int(hwnd), GWL_EXSTYLE, combined)
            user32.SetWindowPos(
                int(hwnd),
                wintypes.HWND(0),
                0, 0, 0, 0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE,
            )
        return True
    except Exception as exc:
        logger.warning("remove_extended_styles failed: %s", exc)
        return False


def set_window_click_through(hwnd: int, enabled: bool) -> bool:
    """Enable or disable true hardware click-through on Windows.

    When enabled, all mouse clicks, scrolls, and movements pass 100% directly
    through to whatever application or test is underneath.
    """
    if enabled:
        return add_extended_styles(hwnd, WS_EX_TRANSPARENT, WS_EX_LAYERED)
    else:
        return remove_extended_styles(hwnd, WS_EX_TRANSPARENT)


def enforce_topmost(hwnd: int) -> bool:
    """Force the window to stay on top of all other windows without activating it."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        from ctypes import wintypes
        return bool(
            user32.SetWindowPos(
                int(hwnd),
                wintypes.HWND(HWND_TOPMOST),
                0, 0, 0, 0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        )
    except Exception as exc:
        logger.warning("SetWindowPos(TOPMOST) failed: %s", exc)
        return False


def tag_stealth_overlay(hwnd: int) -> None:
    """Tag the window so Budie's own window lister skips it."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return
    try:
        user32.SetPropW(int(hwnd), _STEALTH_PROP, 1)
    except Exception as exc:
        logger.warning("SetPropW failed: %s", exc)


def is_stealth_overlay(hwnd: int) -> bool:
    """Return True if the window is Budie's own tagged overlay."""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return False
    try:
        return bool(user32.GetPropW(int(hwnd), _STEALTH_PROP))
    except Exception:
        return False


def apply_stealth_window(hwnd: int, click_through: bool = False) -> bool:
    """Apply all stealth features to the overlay window.

    - Excludes the window from screen capture / screen sharing (Zoom, Teams, Meet, Discord, WebRTC).
    - Hides it from the taskbar and Alt+Tab (WS_EX_TOOLWINDOW).
    - Prevents it from stealing focus or triggering tab-switch warnings (WS_EX_NOACTIVATE).
    - Sets hardware click-through if requested (WS_EX_TRANSPARENT | WS_EX_LAYERED).
    - Forces it to always stay on top without stealing focus.
    - Tags it so our own window picker skips it.

    Returns True if at least the display-affinity call succeeded.
    """
    if not hwnd or not _is_windows():
        return False
    tag_stealth_overlay(hwnd)
    add_extended_styles(hwnd, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE, WS_EX_TOPMOST)
    set_window_click_through(hwnd, click_through)
    affinity_ok = set_window_display_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
    enforce_topmost(hwnd)
    return affinity_ok

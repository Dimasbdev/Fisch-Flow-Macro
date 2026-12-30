"""
Windows (Win32) platform backend for FischFlow:
- Per-monitor DPI awareness and display scaling detection
- EnumWindows / GetClientRect / GetClassNameW Roblox window & fullscreen detection
- GetForegroundWindow active focus detection
- Native Win32 SendInput mouse & keyboard backend
- Layered click-through overlay window hints
"""

from pynput.mouse import Button, Controller as MouseController
from pynput.keyboard import Key, KeyCode, Controller as KeyboardController

_WIN32_SPECIAL_VKS = {
    "shift": 0xA0,
    "shift_l": 0xA0,
    "shift_r": 0xA1,
    "ctrl": 0xA2,
    "ctrl_l": 0xA2,
    "ctrl_r": 0xA3,
    "alt": 0xA4,
    "alt_l": 0xA4,
    "alt_r": 0xA5,
    "alt_gr": 0xA5,
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "esc": 0x1B,
    "caps_lock": 0x14,
    "backspace": 0x08,
    "page_up": 0x21,
    "page_down": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    **{f"f{n}": 0x6F + n for n in range(1, 13)},
}

_WIN32_OEM_VKS = {
    ";": 0xBA,
    "=": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}

_WIN32_EXTENDED_VKS = {0xA3, 0xA5, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}

try:
    import ctypes
    from ctypes import wintypes
    _HAS_CTYPES = True
except Exception:
    _HAS_CTYPES = False

from . import common

_HAS_WIN32 = bool(common.IS_WINDOWS and _HAS_CTYPES)

if _HAS_CTYPES:
    class _WIN32_MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_int32),
            ("dy", ctypes.c_int32),
            ("mouseData", ctypes.c_uint32),
            ("dwFlags", ctypes.c_uint32),
            ("time", ctypes.c_uint32),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _WIN32_KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_uint16),
            ("wScan", ctypes.c_uint16),
            ("dwFlags", ctypes.c_uint32),
            ("time", ctypes.c_uint32),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _WIN32_HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", ctypes.c_uint32),
            ("wParamL", ctypes.c_uint16),
            ("wParamH", ctypes.c_uint16),
        ]

    class _WIN32_INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _WIN32_MOUSEINPUT),
            ("ki", _WIN32_KEYBDINPUT),
            ("hi", _WIN32_HARDWAREINPUT),
        ]

    class _WIN32_INPUT(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_uint32),
            ("union", _WIN32_INPUT_UNION),
        ]


def enable_windows_dpi_awareness() -> bool:
    """Ensure process is DPI-aware on Windows so coordinates are physical pixels."""
    if not _HAS_WIN32:
        return False
    try:
        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return True
        shcore = getattr(ctypes.windll, "shcore", None)
        if shcore and hasattr(shcore, "SetProcessDpiAwareness"):
            shcore.SetProcessDpiAwareness(2)
            return True
        if hasattr(user32, "SetProcessDPIAware"):
            user32.SetProcessDPIAware()
            return True
    except Exception:
        pass
    return False


def detect_roblox_window_windows():
    if not _HAS_WIN32:
        return None
    user32 = ctypes.windll.user32
    found = []

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", RECT),
            ("rcWork", RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        cls_buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls_buf, 256)
        prio = common._classify_window_candidate(cls_buf.value, title)
        if prio > 0:
            rc = RECT()
            if user32.GetClientRect(hwnd, ctypes.byref(rc)):
                pt = POINT(0, 0)
                user32.ClientToScreen(hwnd, ctypes.byref(pt))
                cw = rc.right - rc.left
                ch = rc.bottom - rc.top
                if cw > 200 and ch > 200:
                    is_fs = False
                    try:
                        hmon = user32.MonitorFromWindow(hwnd, 2)
                        mi = MONITORINFO()
                        mi.cbSize = ctypes.sizeof(MONITORINFO)
                        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                            mw = mi.rcMonitor.right - mi.rcMonitor.left
                            mh = mi.rcMonitor.bottom - mi.rcMonitor.top
                            is_fs = (cw >= mw - 2 and ch >= mh - 2)
                    except Exception:
                        pass
                    found.append((prio, {
                        "x": int(pt.x),
                        "y": int(pt.y),
                        "width": int(cw),
                        "height": int(ch),
                        "fullscreen": is_fs,
                        "title": title.strip(),
                        "hwnd": int(hwnd),
                    }))
                    if prio >= 2:
                        return False
        return True

    try:
        user32.EnumWindows(EnumWindowsProc(_callback), 0)
    except Exception:
        return None
    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    return found[0][1]


def is_roblox_focused_windows():
    if not _HAS_WIN32:
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(max(1, length + 1))
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return common._is_roblox_title(buf.value)
    except Exception:
        return None


def detect_display_scaling_windows(hwnd=None, point=None) -> int:
    if not _HAS_WIN32:
        return 100
    try:
        user32 = ctypes.windll.user32
        if hwnd and hasattr(user32, "GetDpiForWindow"):
            try:
                dpi = int(user32.GetDpiForWindow(wintypes.HWND(int(hwnd))))
                if dpi > 0:
                    return int(round((dpi / 96.0) * 100.0))
            except Exception:
                pass
        shcore = getattr(ctypes.windll, "shcore", None)
        if shcore and hasattr(shcore, "GetDpiForMonitor"):
            try:
                hmon = None
                if hwnd and hasattr(user32, "MonitorFromWindow"):
                    hmon = user32.MonitorFromWindow(wintypes.HWND(int(hwnd)), 2)
                elif hasattr(user32, "MonitorFromPoint"):
                    class _PT(ctypes.Structure):
                        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
                    px, py = (int(point[0]), int(point[1])) if (point and len(point) >= 2) else (100, 100)
                    hmon = user32.MonitorFromPoint(_PT(px, py), 2)
                if hmon:
                    dx = wintypes.UINT(0)
                    dy = wintypes.UINT(0)
                    if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and dx.value > 0:
                        return int(round((dx.value / 96.0) * 100.0))
            except Exception:
                pass
        if hasattr(user32, "GetDpiForSystem"):
            dpi = int(user32.GetDpiForSystem())
            if dpi > 0:
                return int(round((dpi / 96.0) * 100.0))
        hdc = user32.GetDC(0)
        if hdc:
            gdi32 = ctypes.windll.gdi32
            dpi = int(gdi32.GetDeviceCaps(hdc, 88))
            user32.ReleaseDC(0, hdc)
            if dpi > 0:
                return int(round((dpi / 96.0) * 100.0))
    except Exception:
        pass
    return 100


class _Win32FastInput:
    """
    Fast Win32 SendInput backend for Windows, falling back to pynput if unavailable.
    """
    def __init__(self):
        self._pynput_mouse = None
        self._pynput_kb = None
        self._user32 = ctypes.windll.user32 if _HAS_WIN32 else None

    def _get_pynput_mouse(self):
        if self._pynput_mouse is None:
            self._pynput_mouse = MouseController()
        return self._pynput_mouse

    def _get_pynput_kb(self):
        if self._pynput_kb is None:
            self._pynput_kb = KeyboardController()
        return self._pynput_kb

    def _send_mouse_flag(self, dw_flags: int):
        if self._user32 is None:
            return False
        try:
            inp = _WIN32_INPUT(
                type=0,
                union=_WIN32_INPUT_UNION(mi=_WIN32_MOUSEINPUT(0, 0, 0, dw_flags, 0, 0)),
            )
            return bool(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_WIN32_INPUT)))
        except Exception:
            return False

    def _send_vk(self, vk: int, key_up: bool = False):
        if self._user32 is None:
            return False
        try:
            scan = self._user32.MapVirtualKeyW(vk, 0)
            flags = 0x0002 if key_up else 0x0000
            if vk in _WIN32_EXTENDED_VKS:
                flags |= 0x0001
            inp = _WIN32_INPUT(
                type=1,
                union=_WIN32_INPUT_UNION(ki=_WIN32_KEYBDINPUT(vk, scan, flags, 0, 0)),
            )
            return bool(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_WIN32_INPUT)))
        except Exception:
            return False

    def _resolve_vk(self, key) -> int:
        if isinstance(key, Key):
            return _WIN32_SPECIAL_VKS.get(getattr(key, "name", ""), 0)
        ch = getattr(key, "char", None) if isinstance(key, KeyCode) else (key if isinstance(key, str) else None)
        if isinstance(ch, str) and len(ch) == 1:
            up = ch.upper()
            if "0" <= up <= "9" or "A" <= up <= "Z":
                return ord(up)
            if ch in _WIN32_OEM_VKS:
                return _WIN32_OEM_VKS[ch]
            if self._user32 is not None:
                try:
                    vk = int(self._user32.VkKeyScanW(ord(ch))) & 0xFF
                    if 0 < vk < 0xFF:
                        return vk
                except Exception:
                    pass
        return 0

    def press_mouse(self, button):
        flag = 0x0002 if (button == Button.left or button == 1) else (0x0008 if (button == Button.right or button == 3) else 0x0020)
        if not self._send_mouse_flag(flag):
            self._get_pynput_mouse().press(button)

    def release_mouse(self, button):
        flag = 0x0004 if (button == Button.left or button == 1) else (0x0010 if (button == Button.right or button == 3) else 0x0040)
        if not self._send_mouse_flag(flag):
            self._get_pynput_mouse().release(button)

    def press_key(self, key):
        vk = self._resolve_vk(key)
        if not (vk and self._send_vk(vk, key_up=False)):
            self._get_pynput_kb().press(key)

    def release_key(self, key):
        vk = self._resolve_vk(key)
        if not (vk and self._send_vk(vk, key_up=True)):
            self._get_pynput_kb().release(key)


def apply_overlay_platform_hints(widget) -> None:
    """Apply OS-specific transparent click-through hints after widget window creation."""
    if not _HAS_WIN32:
        return
    try:
        hwnd = int(widget.winId())
        if hwnd:
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOOLWINDOW = 0x00000080
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(
                hwnd,
                GWL_EXSTYLE,
                style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            )
    except Exception:
        pass

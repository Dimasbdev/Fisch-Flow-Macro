"""
Linux (X11 / XWayland) platform backend for FischFlow:
- wmctrl / xwininfo / xprop window & fullscreen detection
- _NET_ACTIVE_WINDOW / xdotool active focus tracking
- Xft.dpi / GDK / Qt scaling detection
- Sub-millisecond X11 XTest asynchronous mouse & keyboard injection
"""

import os
import re
import subprocess
import threading

from pynput.mouse import Button, Controller as MouseController
from pynput.keyboard import Key, KeyCode, Controller as KeyboardController

try:
    from Xlib import display as _xlib_display, X as _X, XK as _XK
    from Xlib.ext import xtest as _xtest
    _HAS_XLIB = True
except Exception:
    _HAS_XLIB = False

from . import common

_FOCUS_XLIB_DPY = None
_FOCUS_XLIB_LOCK = threading.RLock()


def _check_x11_fullscreen(win_id: str, x: int, y: int, w: int, h: int, monitor_fn=None) -> bool:
    mon_lookup = monitor_fn or common._get_monitor_rect_for_point
    mon = mon_lookup(x + w // 2, y + h // 2)
    size_covers_monitor = bool(mon and w >= mon["width"] - 4 and h >= mon["height"] - 4)
    try:
        prop = subprocess.check_output(
            ["xprop", "-id", win_id, "_NET_WM_STATE"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", errors="replace")
        if "_NET_WM_STATE_FULLSCREEN" in prop:
            return True if mon is None else size_covers_monitor
    except Exception:
        pass
    return size_covers_monitor


def detect_roblox_window_linux(monitor_fn=None):
    candidates = []

    try:
        out = subprocess.check_output(["wmctrl", "-l", "-x"], stderr=subprocess.DEVNULL, timeout=2.0).decode("utf-8", errors="replace")
        for line in out.splitlines():
            parts = line.split(None, 4)
            if len(parts) >= 5:
                win_id, _desk, wm_class, _host, raw_title = parts
                prio = common._classify_window_candidate(wm_class, raw_title)
                if prio > 0:
                    candidates.append((prio, win_id, raw_title))
    except Exception:
        pass

    if not candidates:
        try:
            out = subprocess.check_output(["wmctrl", "-l"], stderr=subprocess.DEVNULL, timeout=2.0).decode("utf-8", errors="replace")
            for line in out.splitlines():
                parts = line.split(None, 3)
                if len(parts) >= 4:
                    win_id = parts[0]
                    raw_title = parts[3]
                    if common._is_roblox_title(raw_title):
                        candidates.append((1, win_id, raw_title))
        except Exception:
            pass

    candidates.sort(key=lambda c: c[0], reverse=True)
    for _prio, win_id, raw_title in candidates:
        try:
            info = subprocess.check_output(["xwininfo", "-id", win_id], stderr=subprocess.DEVNULL, timeout=2.0).decode("utf-8", errors="replace")
            if "Map State: IsUnMapped" in info:
                continue
            mx = re.search(r"Absolute upper-left X:\s+(-?\d+)", info)
            my = re.search(r"Absolute upper-left Y:\s+(-?\d+)", info)
            mw = re.search(r"Width:\s+(\d+)", info)
            mh = re.search(r"Height:\s+(\d+)", info)
            if mx and my and mw and mh:
                x, y, w, h = int(mx.group(1)), int(my.group(1)), int(mw.group(1)), int(mh.group(1))
                if w > 200 and h > 200:
                    is_fs = _check_x11_fullscreen(win_id, x, y, w, h, monitor_fn=monitor_fn)
                    return {
                        "x": x,
                        "y": y,
                        "width": w,
                        "height": h,
                        "fullscreen": is_fs,
                        "title": raw_title.strip(),
                        "win_id": win_id,
                    }
        except Exception:
            pass

    try:
        out = subprocess.check_output(["wmctrl", "-l", "-G"], stderr=subprocess.DEVNULL, timeout=2.0).decode("utf-8", errors="replace")
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 8:
                raw_title = " ".join(parts[7:])
                if common._is_roblox_title(raw_title):
                    x, y, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                    if w > 200 and h > 200:
                        is_fs = _check_x11_fullscreen(parts[0], x, y, w, h, monitor_fn=monitor_fn)
                        return {
                            "x": x,
                            "y": y,
                            "width": w,
                            "height": h,
                            "fullscreen": is_fs,
                            "title": raw_title.strip(),
                            "win_id": parts[0],
                        }
    except Exception:
        pass
    return None


def is_roblox_focused_linux():
    global _FOCUS_XLIB_DPY
    if _HAS_XLIB:
        with _FOCUS_XLIB_LOCK:
            try:
                if _FOCUS_XLIB_DPY is None:
                    _FOCUS_XLIB_DPY = _xlib_display.Display()
                dpy = _FOCUS_XLIB_DPY
                root = dpy.screen().root
                atom = dpy.intern_atom("_NET_ACTIVE_WINDOW")
                prop = root.get_full_property(atom, _X.AnyPropertyType)
                if prop and prop.value:
                    win_id = prop.value[0]
                    if win_id:
                        win = dpy.create_resource_object("window", win_id)
                        raw_title = win.get_wm_name() or ""
                        title = raw_title.decode("utf-8", errors="replace") if isinstance(raw_title, bytes) else str(raw_title)
                        if not title:
                            net_name = win.get_full_property(dpy.intern_atom("_NET_WM_NAME"), _X.AnyPropertyType)
                            if net_name and net_name.value:
                                raw = net_name.value
                                title = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                        if title:
                            return common._is_roblox_title(title)
                        wm_cls = win.get_wm_class()
                        if wm_cls:
                            cls_str = " ".join(
                                c.decode("utf-8", errors="replace") if isinstance(c, bytes) else str(c)
                                for c in wm_cls if c
                            )
                            if cls_str:
                                return common._is_roblox_title(cls_str)
            except Exception:
                try:
                    if _FOCUS_XLIB_DPY is not None:
                        _FOCUS_XLIB_DPY.close()
                except Exception:
                    pass
                _FOCUS_XLIB_DPY = None

    try:
        out = subprocess.check_output(
            ["xdotool", "getactivewindow", "getwindowname"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", errors="replace").strip()
        if out:
            return common._is_roblox_title(out)
    except Exception:
        pass
    return None


def detect_display_scaling_linux() -> int:
    for env_key in ("QT_SCALE_FACTOR", "GDK_SCALE", "GDK_DPI_SCALE"):
        val = os.environ.get(env_key, "").strip()
        if val:
            try:
                f = float(val)
                if 0.5 <= f <= 4.0 and abs(f - 1.0) > 0.02:
                    return int(round(f * 100.0))
            except ValueError:
                pass

    if _HAS_XLIB:
        dpy = None
        try:
            dpy = _xlib_display.Display()
            rm = dpy.screen().root.get_full_property(_X.XA_RESOURCE_MANAGER, _X.XA_STRING)
            if rm and rm.value:
                text = rm.value.decode("utf-8", errors="replace") if isinstance(rm.value, bytes) else str(rm.value)
                m = re.search(r"Xft\.dpi:\s*([0-9]+(?:\.[0-9]+)?)", text)
                if m:
                    dpi = float(m.group(1))
                    if dpi > 0:
                        return int(round((dpi / 96.0) * 100.0))
        except Exception:
            pass
        finally:
            if dpy is not None:
                try:
                    dpy.close()
                except Exception:
                    pass

    try:
        out = subprocess.check_output(["xrdb", "-query"], stderr=subprocess.DEVNULL, timeout=2.0).decode("utf-8", errors="replace")
        m = re.search(r"Xft\.dpi:\s*([0-9]+(?:\.[0-9]+)?)", out)
        if m:
            dpi = float(m.group(1))
            if dpi > 0:
                return int(round((dpi / 96.0) * 100.0))
    except Exception:
        pass

    return 100


_X11_SPECIAL_KEYSYMS = {
    "shift": "Shift_L",
    "shift_l": "Shift_L",
    "shift_r": "Shift_R",
    "ctrl": "Control_L",
    "ctrl_l": "Control_L",
    "ctrl_r": "Control_R",
    "alt": "Alt_L",
    "alt_l": "Alt_L",
    "alt_r": "Alt_R",
    "alt_gr": "ISO_Level3_Shift",
    "space": "space",
    "tab": "Tab",
    "enter": "Return",
    "esc": "Escape",
    "caps_lock": "Caps_Lock",
    "backspace": "BackSpace",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "page_up": "Prior",
    "page_down": "Next",
    "insert": "Insert",
    "delete": "Delete",
    **{f"f{n}": f"F{n}" for n in range(1, 13)},
}


class _X11FastInput:
    """
    Sub-millisecond asynchronous input backend via X11 XTest + flush()
    without pynput's blocking display.sync() round-trip.
    Automatically falls back to pynput if X11 display is unavailable.
    """
    def __init__(self):
        self._io_lock = threading.RLock()
        self._dpy = None
        self._keycodes = {}
        self._pynput_mouse = None
        self._pynput_kb = None
        if _HAS_XLIB:
            try:
                self._dpy = _xlib_display.Display()
                for name in set(_X11_SPECIAL_KEYSYMS.values()):
                    ks = _XK.string_to_keysym(name)
                    if ks:
                        self._keycodes[name] = self._dpy.keysym_to_keycode(ks)
            except Exception:
                self._dpy = None

    def _get_pynput_mouse(self):
        if self._pynput_mouse is None:
            self._pynput_mouse = MouseController()
        return self._pynput_mouse

    def _get_pynput_kb(self):
        if self._pynput_kb is None:
            self._pynput_kb = KeyboardController()
        return self._pynput_kb

    def _resolve_button(self, button):
        if button == Button.left or button == 1:
            return 1
        if button == Button.right or button == 3:
            return 3
        if button == Button.middle or button == 2:
            return 2
        return 1

    def _resolve_keycode(self, key):
        if self._dpy is None:
            return 0
        if isinstance(key, Key):
            xsym = _X11_SPECIAL_KEYSYMS.get(getattr(key, "name", ""))
            if xsym:
                return self._keycodes.get(xsym, 0)
            return 0
        ch = getattr(key, "char", None) if isinstance(key, KeyCode) else (key if isinstance(key, str) else None)
        if isinstance(ch, str) and len(ch) == 1:
            ks = _XK.string_to_keysym(ch)
            if not ks and 0x20 <= ord(ch) <= 0x7E:
                ks = ord(ch)
            if ks:
                return self._dpy.keysym_to_keycode(ks)
        return 0

    def press_mouse(self, button):
        with self._io_lock:
            if self._dpy is not None:
                try:
                    btn_code = self._resolve_button(button)
                    _xtest.fake_input(self._dpy, _X.ButtonPress, btn_code)
                    self._dpy.flush()
                    return
                except Exception:
                    self._dpy = None
            self._get_pynput_mouse().press(button)

    def release_mouse(self, button):
        with self._io_lock:
            if self._dpy is not None:
                try:
                    btn_code = self._resolve_button(button)
                    _xtest.fake_input(self._dpy, _X.ButtonRelease, btn_code)
                    self._dpy.flush()
                    return
                except Exception:
                    self._dpy = None
            self._get_pynput_mouse().release(button)

    def press_key(self, key):
        with self._io_lock:
            if self._dpy is not None:
                kc = self._resolve_keycode(key)
                if kc:
                    try:
                        _xtest.fake_input(self._dpy, _X.KeyPress, kc)
                        self._dpy.flush()
                        return
                    except Exception:
                        self._dpy = None
            self._get_pynput_kb().press(key)

    def release_key(self, key):
        with self._io_lock:
            if self._dpy is not None:
                kc = self._resolve_keycode(key)
                if kc:
                    try:
                        _xtest.fake_input(self._dpy, _X.KeyRelease, kc)
                        self._dpy.flush()
                        return
                    except Exception:
                        self._dpy = None
            self._get_pynput_kb().release(key)

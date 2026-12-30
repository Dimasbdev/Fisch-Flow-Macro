"""
Cross-platform OS abstraction router for FischFlow (Linux-first + Windows).
Selects Linux X11/XWayland or Windows Win32 backends cleanly behind a unified API.
"""

import os

from .common import (
    IS_LINUX,
    IS_WINDOWS,
    IS_WAYLAND,
    get_os_label,
    _is_roblox_title,
    _classify_window_candidate,
    _get_monitor_rect_for_point,
)
from .linux_x11 import (
    _X11FastInput,
    _check_x11_fullscreen,
    detect_display_scaling_linux,
    detect_roblox_window_linux,
    is_roblox_focused_linux,
)
from .windows import (
    _HAS_WIN32,
    _WIN32_HARDWAREINPUT,
    _WIN32_INPUT,
    _WIN32_INPUT_UNION,
    _WIN32_KEYBDINPUT,
    _WIN32_MOUSEINPUT,
    _Win32FastInput,
    apply_overlay_platform_hints,
    detect_display_scaling_windows,
    detect_roblox_window_windows,
    enable_windows_dpi_awareness,
    is_roblox_focused_windows,
)

# Compatibility aliases
_detect_roblox_window_linux = detect_roblox_window_linux
_detect_roblox_window_windows = detect_roblox_window_windows


def detect_roblox_window():
    """Detect Roblox / Sober window geometry across Linux (X11) and Windows."""
    if IS_WINDOWS:
        return detect_roblox_window_windows()
    return detect_roblox_window_linux()


def is_roblox_focused():
    """
    Check whether the active foreground window belongs to Roblox / Sober.
    Returns True (focused), False (other window focused), or None (undetermined).
    """
    if IS_WINDOWS:
        res = is_roblox_focused_windows()
        if res is not None:
            return res
    if IS_LINUX:
        return is_roblox_focused_linux()
    return None


def detect_display_scaling_pct(hwnd=None, point=None) -> int:
    """Detect system display scaling percentage (100 = 96 DPI / 1.0x)."""
    if IS_WINDOWS:
        return detect_display_scaling_windows(hwnd=hwnd, point=point)
    return detect_display_scaling_linux()


def inspect_display_environment(win_info=None, monitor_info=None, scale_pct=None):
    """
    Inspect the user's display & Roblox window state:
    - Scaling (checks for 100% scaling)
    - Resolution (recognizes 1920x1080 fullscreen, 1920x1060 windowed, or custom)
    - Fullscreen vs Windowed state
    - OS / display server notes (Linux X11/Wayland or Windows)
    """
    if win_info is None:
        win_info = detect_roblox_window()

    if monitor_info is None:
        if win_info:
            monitor_info = _get_monitor_rect_for_point(
                win_info["x"] + win_info["width"] // 2,
                win_info["y"] + win_info["height"] // 2,
            )
        else:
            monitor_info = _get_monitor_rect_for_point(100, 100)

    mon_w = int(monitor_info["width"]) if monitor_info else 1920
    mon_h = int(monitor_info["height"]) if monitor_info else 1080

    if scale_pct is None:
        win_pt = (
            (win_info["x"] + win_info["width"] // 2, win_info["y"] + win_info["height"] // 2)
            if win_info
            else None
        )
        scale_pct = detect_display_scaling_pct(
            hwnd=win_info.get("hwnd") if isinstance(win_info, dict) else None,
            point=win_pt,
        )
    scale_pct = int(scale_pct)
    scale_ok = (scale_pct == 100)

    roblox_found = win_info is not None
    if roblox_found:
        w = int(win_info["width"])
        h = int(win_info["height"])
        wx = int(win_info["x"])
        wy = int(win_info["y"])
        is_fs = bool(win_info.get("fullscreen", w >= mon_w - 2 and h >= mon_h - 2))
        title = win_info.get("title", "Roblox")
    else:
        w = mon_w
        h = mon_h
        wx = int(monitor_info["left"]) if monitor_info else 0
        wy = int(monitor_info["top"]) if monitor_info else 0
        is_fs = False
        title = ""

    warnings = []
    if not scale_ok:
        warnings.append(f"Display scaling is {scale_pct}% (100% scaling recommended for exact pixel coordinates).")
    if IS_WAYLAND and not os.environ.get("DISPLAY"):
        warnings.append("Pure Wayland session detected; X11 or XWayland is required for global hotkeys and overlays.")
    if not roblox_found:
        warnings.append("Roblox/Sober window not detected yet; using primary monitor bounds as fallback.")
    elif not is_fs:
        if w == 1920 and 1040 <= h <= 1072:
            warnings.append(f"Roblox is windowed ({w}x{h}); fullscreen (1920x1080) or borderless is recommended.")
        else:
            warnings.append(f"Roblox is windowed ({w}x{h}); fullscreen gives the most consistent bar tracking.")

    if w == 1920 and h == 1080 and is_fs:
        res_tier = "1920x1080 Fullscreen"
    elif w == 1920 and 1040 <= h <= 1072:
        res_tier = f"{w}x{h} Windowed"
    elif is_fs:
        res_tier = f"{w}x{h} Fullscreen"
    else:
        res_tier = f"{w}x{h} Windowed" if roblox_found else f"{w}x{h} Fallback"

    if roblox_found:
        summary = f"Roblox: {res_tier} | Scale: {scale_pct}%"
    else:
        summary = f"Monitor: {w}x{h} (Roblox not found) | Scale: {scale_pct}%"

    return {
        "os_label": get_os_label(),
        "roblox_found": roblox_found,
        "roblox_title": title,
        "width": w,
        "height": h,
        "window_x": wx,
        "window_y": wy,
        "monitor_width": mon_w,
        "monitor_height": mon_h,
        "scale_pct": scale_pct,
        "scale_ok": scale_ok,
        "is_fullscreen": is_fs,
        "resolution_tier": res_tier,
        "warnings": warnings,
        "summary": summary,
    }


_DEFAULT_FAST_INPUT = None


def get_fast_input():
    global _DEFAULT_FAST_INPUT
    if _DEFAULT_FAST_INPUT is None:
        if IS_WINDOWS and _HAS_WIN32:
            _DEFAULT_FAST_INPUT = _Win32FastInput()
        else:
            _DEFAULT_FAST_INPUT = _X11FastInput()
    return _DEFAULT_FAST_INPUT


__all__ = [
    "IS_LINUX",
    "IS_WINDOWS",
    "IS_WAYLAND",
    "_HAS_WIN32",
    "_WIN32_MOUSEINPUT",
    "_WIN32_KEYBDINPUT",
    "_WIN32_HARDWAREINPUT",
    "_WIN32_INPUT_UNION",
    "_WIN32_INPUT",
    "_X11FastInput",
    "_Win32FastInput",
    "_is_roblox_title",
    "_classify_window_candidate",
    "_get_monitor_rect_for_point",
    "_check_x11_fullscreen",
    "_detect_roblox_window_linux",
    "_detect_roblox_window_windows",
    "detect_roblox_window_linux",
    "detect_roblox_window_windows",
    "detect_roblox_window",
    "is_roblox_focused",
    "detect_display_scaling_pct",
    "inspect_display_environment",
    "enable_windows_dpi_awareness",
    "get_os_label",
    "get_fast_input",
    "apply_overlay_platform_hints",
]

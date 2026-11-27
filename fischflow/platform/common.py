"""
Shared OS-neutral display classification and monitor lookup helpers for FischFlow.
"""

import os
import sys

IS_LINUX = sys.platform.startswith("linux")
IS_WINDOWS = sys.platform.startswith("win")
IS_WAYLAND = IS_LINUX and (
    os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    or bool(os.environ.get("WAYLAND_DISPLAY"))
)

_NATIVE_GAME_CLASSES = (
    "org.vinegarhq.sober",
    "sober",
    "robloxplayer",
    "robloxplayerbeta",
    "windowsclient",
)

_NON_GAME_CLASSES = (
    "kitty",
    "alacritty",
    "wezterm",
    "gnome-terminal",
    "konsole",
    "xfce4-terminal",
    "xterm",
    "terminator",
    "tilix",
    "code",
    "vscodium",
    "firefox",
    "chrome",
    "chromium",
    "brave",
    "opera",
    "edge",
    "antigravity",
    "nemo-desktop",
    "plank",
    "chrome_widgetwin",
    "mozillawindowclass",
    "consolewindowclass",
    "cascadia_hosting_window_class",
)


def get_os_label() -> str:
    if IS_WINDOWS:
        return "Windows"
    if IS_LINUX:
        if IS_WAYLAND and not os.environ.get("DISPLAY"):
            return "Linux (Wayland)"
        if IS_WAYLAND:
            return "Linux (XWayland)"
        return "Linux (X11)"
    return sys.platform


def _is_roblox_title(title: str) -> bool:
    tl = (title or "").lower()
    if not tl:
        return False
    if "fischflow" in tl:
        return False
    return ("roblox" in tl) or ("sober" in tl)


def _classify_window_candidate(wm_class: str, title: str) -> int:
    """
    Score window candidate priority:
      2 -> native Roblox/Sober window class
      1 -> generic window matching Roblox/Sober title (not terminal/browser/IDE)
      0 -> ignore
    """
    cls_l = (wm_class or "").lower()
    tl = (title or "").lower()
    if "fischflow" in cls_l or "fischflow" in tl:
        return 0
    if any(ng in cls_l for ng in _NON_GAME_CLASSES):
        return 0
    if any(gc in cls_l for gc in _NATIVE_GAME_CLASSES):
        return 2
    if _is_roblox_title(title):
        return 1
    return 0


def _get_monitor_rect_for_point(x: int, y: int):
    """Return primary or matching monitor rect via mss."""
    try:
        import mss

        sct_factory = getattr(mss, "MSS", mss.mss)
        with sct_factory() as sct:
            mons = sct.monitors
            for m in mons[1:]:
                if (
                    m["left"] <= x < m["left"] + m["width"]
                    and m["top"] <= y < m["top"] + m["height"]
                ):
                    return m
            return mons[1] if len(mons) > 1 else mons[0]
    except Exception:
        return None

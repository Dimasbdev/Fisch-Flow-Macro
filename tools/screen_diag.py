"""
FischFlow Diagnostic & Calibration Tool
Captures the target bar/note/needle region and prints detection & display diagnostics.
"""

import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import cv2
from fischflow.core import config
from fischflow.platform import inspect_display_environment
from fischflow.core.rods import list_rod_profiles, resolve_rod_name
from fischflow.vision import GameVision


def main():
    res_specified = False
    for i, arg in enumerate(sys.argv):
        res_str = None
        if arg in ("--res", "--resolution") and i + 1 < len(sys.argv):
            res_str = sys.argv[i + 1].strip().lower()
        elif arg.startswith("--res="):
            res_str = arg.split("=", 1)[1].strip().lower()
        elif arg.startswith("--resolution="):
            res_str = arg.split("=", 1)[1].strip().lower()

        if res_str and "x" in res_str:
            parts = res_str.split("x", 1)
            try:
                config.update_screen_resolution(int(parts[0]), int(parts[1]))
                res_specified = True
            except ValueError:
                pass

    if not res_specified:
        config.auto_detect_resolution()

    rod_name = None
    argv_set = set(sys.argv)
    for profile in list_rod_profiles():
        if any(flag in argv_set for flag in profile.cli_flags):
            rod_name = profile.name
            break

    if rod_name is None:
        cli_rod = None
        for i, arg in enumerate(sys.argv):
            if arg in ("--rod", "-r") and i + 1 < len(sys.argv):
                cli_rod = sys.argv[i + 1]
            elif arg.startswith("--rod="):
                cli_rod = arg.split("=", 1)[1]
            elif arg.startswith("-r="):
                cli_rod = arg.split("=", 1)[1]
        if cli_rod:
            rod_name = resolve_rod_name(cli_rod)
        else:
            cfg_rod = resolve_rod_name(getattr(config, "SPECIAL_ROD", "None"))
            rod_name = "Standard Rod" if cfg_rod == "None" else cfg_rod

    env = inspect_display_environment()
    print("=" * 65)
    print("FischFlow - Diagnostic & Calibration Tool")
    print(f"Environment        : {env['os_label']} | {env['summary']}")
    if env["warnings"]:
        for w in env["warnings"]:
            print(f"Warning            : {w}")
    print(f"Target Resolution  : {config.SCREEN_WIDTH}x{config.SCREEN_HEIGHT}")
    if rod_name == "Bellona's Waraxe":
        b_mon = getattr(config, "MONITOR_BAR_BELLONA", config.MONITOR_BAR)
        print(f"Bellona Bar Region : Left={b_mon['left']} (5%), W={b_mon['width']} (90%), Top={b_mon['top']}, H={b_mon['height']}")
    else:
        print(f"Bar Region         : Left={config.BAR_LEFT}, Top={config.BAR_TOP}, W={config.BAR_WIDTH}, H={config.BAR_HEIGHT}")
    print(f"Active Rod Profile : {rod_name}")
    print("=" * 65)

    vision = GameVision()
    frame = vision.grab_frame(special_rod=rod_name)
    save_path = "debug_bar_crop.png"
    cv2.imwrite(save_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(f"[OK] Saved bar crop ({frame.shape[1]}x{frame.shape[0]}) -> {save_path}")

    note_frame = None
    if rod_name == "Pinions Aria":
        note_frame = vision.grab_note_frame()
        if note_frame is not None:
            cv2.imwrite("debug_note_crop.png", cv2.cvtColor(note_frame, cv2.COLOR_RGB2BGR))
    elif rod_name == "Black Fairy":
        note_frame = vision.grab_fairy_frame()
        if note_frame is not None:
            cv2.imwrite("debug_fairy_crop.png", cv2.cvtColor(note_frame, cv2.COLOR_RGB2BGR))

    info = vision.detect_bar_and_fish(frame, special_rod=rod_name, note_frame_rgb=note_frame)
    print(f"\nDetection Summary ({rod_name}):")
    print(f" - Active       : {info['active']}")
    print(f" - Bar Detected : {info['bar_found']} (Center: {info['bar_center']}, [{info.get('bar_left', -1)}..{info.get('bar_right', -1)}])")
    print(f" - Fish Detected: {info['fish_found']} (X: {info['fish_x']})")


if __name__ == "__main__":
    main()

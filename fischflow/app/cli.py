"""
FischFlow CLI & Launcher Entry Point.
Lifecycle: Preflight Check -> Cast -> Shake / Wait -> Minigame PD Loop -> Restart
"""

import atexit
import os
import sys
import threading
import traceback
from pynput import keyboard

from fischflow.app import settings as settings_manager
from fischflow.app.engine import FishingEngine
from fischflow.core import config
from fischflow.core.controller import (
    BellonaController,
    FairyController,
    LullabyController,
    ReelController,
    StellarwaveController,
    _FastKeyboardAdapter,
    _FastMouseAdapter,
    key_matches_binding,
    normalize_fairy_key,
    normalize_hotkey,
)
from fischflow.core.rods import list_rod_profiles, resolve_rod_name
from fischflow.platform import enable_windows_dpi_awareness, inspect_display_environment
from fischflow.vision import GameVision


class FischFlowCLI:
    def __init__(self, special_rod=None):
        self.vision = GameVision()
        self.vision.auto_detect_resolution()
        self.reel_ctrl = ReelController()
        self.mouse_ctrl = _FastMouseAdapter()
        self.bellona_ctrl = BellonaController(mouse_controller=self.mouse_ctrl)
        self.stellar_ctrl = StellarwaveController(mouse_controller=self.mouse_ctrl)
        self.lullaby_ctrl = LullabyController(mouse_controller=self.mouse_ctrl)
        self.kb_ctrl = _FastKeyboardAdapter()
        self.fairy_ctrl = FairyController(
            keyboard_controller=self.kb_ctrl,
            key=getattr(config, "FAIRY_KEY", "shift"),
            key_ms=getattr(config, "FAIRY_KEY_MS", 0),
        )

        self.special_rod = special_rod or getattr(config, "SPECIAL_ROD", "None")
        self.running = False
        self.stop_requested = False
        self.cycle_count = 0
        self.catch_count = 0
        self.cast_fail_count = 0
        self.rod_equipped_once = False

        self.engine = FishingEngine(
            self,
            on_status=lambda status, _c: self._print_status(status),
            on_log=lambda msg: print(msg, flush=True),
        )
        atexit.register(self.engine.release_all_inputs)

    def _print_status(self, status):
        sk = normalize_hotkey(getattr(config, "HOTKEY_START_PAUSE", "F5"), "F5")
        ek = normalize_hotkey(getattr(config, "HOTKEY_EXIT", "F6"), "F6")
        if status == "RUNNING":
            print(f"\n>>> FischFlow ACTIVE [RUNNING] <<< ({sk}: Pause, {ek}: Exit)\n", flush=True)
        elif status == "PAUSED":
            print(f"\n>>> FischFlow PAUSED <<< ({sk}: Resume)\n", flush=True)
        elif status == "STOPPED":
            print("\n[!] Stopping FischFlow...", flush=True)

    def start_macro(self):
        self.engine.start_macro()

    def pause_macro(self):
        self.engine.pause_macro()

    def toggle_run(self):
        self.engine.toggle_run()

    def stop(self):
        self.engine.stop_macro()

    def initial_equip_rod(self):
        self.engine.initial_equip_rod()

    def force_unstick_recovery(self):
        self.engine.force_unstick_recovery()

    def auto_zoom_camera(self):
        self.engine.auto_zoom_camera()

    def cast_rod(self):
        self.engine.cast_rod()

    def shake_loop(self):
        return self.engine.shake_loop()

    def minigame_loop(self):
        return self.engine.minigame_loop()

    def main_loop(self):
        self.engine.run_loop()

    def on_press(self, key):
        try:
            if key_matches_binding(key, getattr(config, "HOTKEY_START_PAUSE", "F5")):
                self.toggle_run()
            elif key_matches_binding(key, getattr(config, "HOTKEY_EXIT", "F6")):
                self.stop()
                return False
        except Exception:
            pass


def resolve_cli_rod():
    # Resolution flag (--res 1920x1080 / --resolution=1920x1060)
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
                rw, rh = int(parts[0]), int(parts[1])
                config.update_screen_resolution(rw, rh)
            except ValueError:
                pass

    # Black Fairy ability key & timing options
    for i, arg in enumerate(sys.argv):
        if arg == "--fairy-key" and i + 1 < len(sys.argv):
            config.FAIRY_KEY = normalize_fairy_key(sys.argv[i + 1])
        elif arg.startswith("--fairy-key="):
            config.FAIRY_KEY = normalize_fairy_key(arg.split("=", 1)[1])
        elif arg == "--fairy-key-ms" and i + 1 < len(sys.argv):
            try:
                config.FAIRY_KEY_MS = int(sys.argv[i + 1])
            except ValueError:
                pass
        elif arg.startswith("--fairy-key-ms="):
            try:
                config.FAIRY_KEY_MS = int(arg.split("=", 1)[1])
            except ValueError:
                pass

    if any(arg in sys.argv for arg in ("--no-shake", "--noshake", "--skip-shake")):
        config.NO_SHAKE = True

    argv_set = set(sys.argv)
    for profile in list_rod_profiles():
        if any(flag in argv_set for flag in profile.cli_flags):
            config.SPECIAL_ROD = profile.name
            return profile.name

    selected_rod = getattr(config, "SPECIAL_ROD", "None")
    for i, arg in enumerate(sys.argv):
        raw_rod = None
        if arg in ("--rod", "-r") and i + 1 < len(sys.argv):
            raw_rod = sys.argv[i + 1]
        elif arg.startswith("--rod="):
            raw_rod = arg.split("=", 1)[1]
        elif arg.startswith("-r="):
            raw_rod = arg.split("=", 1)[1]

        if raw_rod is not None:
            selected_rod = resolve_rod_name(raw_rod)
            config.SPECIAL_ROD = selected_rod
            break

    return selected_rod


def run_display_check():
    env = inspect_display_environment()
    print("=" * 65)
    print("  FischFlow - Display & Window Environment Check")
    print("=" * 65)
    print(f"  OS / Backend   : {env['os_label']}")
    print(f"  Roblox Window  : {'Detected (' + env['roblox_title'] + ')' if env['roblox_found'] else 'Not Detected (using monitor fallback)'}")
    print(f"  Target Size    : {env['width']}x{env['height']} at ({env['window_x']}, {env['window_y']})")
    print(f"  Mode           : {env['resolution_tier']}")
    print(f"  Fullscreen     : {'Yes' if env['is_fullscreen'] else 'No'}")
    print(f"  Display Scale  : {env['scale_pct']}% ({'OK' if env['scale_ok'] else 'Recommended: 100%'})")
    if env["warnings"]:
        print("  Warnings:")
        for w in env["warnings"]:
            print(f"   - {w}")
    else:
        print("  Status         : Ready")
    print("=" * 65)
    return env


def run_cli():
    settings_manager.load_settings()
    selected_rod = resolve_cli_rod()
    env = inspect_display_environment()

    print("=" * 65)
    print("  FischFlow — Terminal Mode (CLI)")
    print("=" * 65)
    print(f"  Active Rod Profile   : {selected_rod}")
    print(f"  Bypass Shake         : {'Enabled' if getattr(config, 'NO_SHAKE', False) else 'Disabled (Enter spam)'}")
    print(f"  Environment          : {env['summary']}")
    if env["warnings"]:
        for w in env["warnings"]:
            print(f"  [!] {w}")
    sk = normalize_hotkey(getattr(config, "HOTKEY_START_PAUSE", "F5"), "F5")
    ek = normalize_hotkey(getattr(config, "HOTKEY_EXIT", "F6"), "F6")
    print(f"  Pre-flight checklist before pressing {sk}:")
    print("  1. Hold / equip your fishing rod in hand first.")
    print("  2. Point your camera slightly downward toward the water.")
    print("  3. Enable Roblox UI Navigation (press '\\' once).")
    print("-" * 65)
    print(f"  {sk} : Start / Pause (Toggle)   |   {ek} : Exit")
    print("=" * 65)

    bot = FischFlowCLI(special_rod=selected_rod)
    worker = threading.Thread(target=bot.main_loop, daemon=True)
    worker.start()

    with keyboard.Listener(on_press=bot.on_press) as listener:
        listener.join()

    print("\nFischFlow closed.")


def write_crash_log(exc: BaseException, log_dir: str = None) -> str:
    """Persist startup traceback alongside the app/executable for frozen GUI debugging."""
    base_dir = log_dir or settings_manager.get_runtime_base_dir()
    os.makedirs(base_dir, exist_ok=True)
    log_path = os.path.join(base_dir, "fischflow_crash.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("FischFlow Startup Error\n")
        f.write("=" * 40 + "\n")
        f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    return log_path


def _install_frozen_crash_hooks():
    """Record unhandled Qt/thread tracebacks into fischflow_crash.log when running without a console."""
    if not getattr(sys, "frozen", False):
        return

    def _excepthook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            return
        try:
            err = exc_value if isinstance(exc_value, BaseException) else exc_type(exc_value)
            err.__traceback__ = exc_tb
            write_crash_log(err)
        except Exception:
            pass

    sys.excepthook = _excepthook
    if hasattr(threading, "excepthook"):
        threading.excepthook = lambda args: _excepthook(args.exc_type, args.exc_value, args.exc_traceback)


def entry_point():
    _install_frozen_crash_hooks()
    try:
        enable_windows_dpi_awareness()
        if "--check" in sys.argv or "--diag" in sys.argv:
            run_display_check()
        elif "--test-self-update" in sys.argv:
            idx = sys.argv.index("--test-self-update")
            staged = sys.argv[idx + 1] if (idx + 1) < len(sys.argv) else f"{os.path.abspath(sys.executable)}.new"
            from fischflow.app.updater import launch_windows_self_replace

            launch_windows_self_replace(staged)
        elif "--cli" in sys.argv:
            run_cli()
        else:
            settings_manager.load_settings()
            resolve_cli_rod()
            from fischflow.ui.main_window import main as run_gui

            run_gui(load_user_settings=False)
    except Exception as exc:
        log_path = None
        try:
            log_path = write_crash_log(exc)
        except Exception:
            pass
        if not getattr(sys, "frozen", False):
            raise
        if log_path:
            print(f"[!] FischFlow failed to start. Details saved to: {log_path}", file=sys.stderr)
        sys.exit(1)

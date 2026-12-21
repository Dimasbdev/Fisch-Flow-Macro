"""
Auto Shake runner engine for manual fishing.
Uses Enter key spam (with Roblox UI Navigation `\\`) while Focus Guard is active,
and automatically pauses spamming while the reeling minigame bar is on screen.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from pynput.keyboard import Key

from fischflow.core import config
from fischflow.platform import detect_roblox_window, is_roblox_focused


class AutoShakeEngine:
    """
    Runs inside `BotWorker` when `APP_MODE == 'shake'`.
    Reuses `self.host.vision`, `self.host.kb_ctrl`, and `self.host.special_rod` so
    minigame bar detection works across standard and special rods alike.
    """

    def __init__(
        self,
        host,
        on_status: Optional[Callable[[str, str], None]] = None,
        on_state: Optional[Callable[[str], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
    ):
        self.host = host
        self._on_status = on_status or (lambda _s, _c: None)
        self._on_state = on_state or (lambda _s: None)
        self._on_log = on_log or (lambda _m: None)
        self._on_progress = on_progress or (lambda _p: None)

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._start_requested = False
        self._cancel_start = False
        self._roblox_window_present = False
        self._waiting_for_focus_until = 0.0
        self._last_focus_check = 0.0

        self.bites = 0
        self.presses = 0
        self._active_streak = 0
        self._inactive_streak = 0
        self._in_minigame = False
        self._resume_after = 0.0
        self._status_text = "Waiting to start..."

    def _emit_progress(self, status_text: Optional[str] = None) -> None:
        if status_text is not None:
            self._status_text = status_text
        self._on_progress(
            {
                "bites": self.bites,
                "presses": self.presses,
                "status": self._status_text,
            }
        )

    def _check_focus_guard(self, force: bool = False) -> bool:
        if not getattr(config, "FOCUS_GUARD_ENABLED", True) or not self._roblox_window_present:
            return False
        now = time.perf_counter()
        if not force and (now - self._last_focus_check) < 0.25:
            return False
        self._last_focus_check = now
        if is_roblox_focused() is False:
            self._on_log("[!] Focus Guard: Roblox lost focus — pausing Auto Shake.")
            self.pause_macro(state_text="Paused (Focus Lost)")
            return True
        return False

    def request_toggle(self) -> None:
        if self.host.running:
            self._cancel_start = True
            self._start_requested = False
            self.pause_macro()
            return
        if self._start_requested:
            self._cancel_start = True
            self._start_requested = False
            self._wake_event.set()
            return
        self._cancel_start = False
        self._start_requested = True
        self._wake_event.set()

    def toggle_run(self) -> None:
        if self.host.running:
            self.pause_macro()
        else:
            self.start_macro()

    def start_macro(self) -> None:
        self._cancel_start = False
        with self._lock:
            if self.host.running or self._cancel_start or self.host.stop_requested:
                return

            win = detect_roblox_window()
            self._roblox_window_present = win is not None
            if win is not None:
                config.update_screen_resolution(
                    width=win["width"],
                    height=win["height"],
                    window_x=win["x"],
                    window_y=win["y"],
                )

            self._active_streak = 0
            self._inactive_streak = 0
            self._in_minigame = False
            self._resume_after = 0.0
            self.host.running = True
            self._last_focus_check = time.perf_counter()
            self._waiting_for_focus_until = 0.0
            self._on_status("RUNNING", "#10b981")

            send_nav = bool(getattr(config, "SHAKE_ONLY_SEND_BACKSLASH", False))
            if self._roblox_window_present and getattr(config, "FOCUS_GUARD_ENABLED", True):
                if is_roblox_focused() is False:
                    self._waiting_for_focus_until = time.perf_counter() + 5.0
                    self._on_state("Focus Roblox Window")
                    self._emit_progress("Click Roblox window to start shaking...")
                    self._on_log("[*] Click the Roblox window within 5s to start Auto Shake.")
                else:
                    if send_nav:
                        self._press_ui_nav()
                    self._on_state("Shaking")
                    self._emit_progress("Shaking (Enter spam) — stops during minigame")
            else:
                if send_nav:
                    self._press_ui_nav()
                self._on_state("Shaking")
                self._emit_progress("Shaking (Enter spam) — stops during minigame")

            self._on_log("[+] Auto Shake RUNNING (press Enter spam while fishing manually).")

    def _press_ui_nav(self) -> None:
        try:
            self.host.kb_ctrl.press("\\")
            time.sleep(0.03)
            self.host.kb_ctrl.release("\\")
        except Exception:
            pass

    def pause_macro(self, state_text: str = "Idle / Paused", log_pause: bool = True) -> None:
        self._cancel_start = True
        self._start_requested = False
        self.host.running = False
        self._waiting_for_focus_until = 0.0
        self._on_status("PAUSED", "#e0a030")
        self._on_state(state_text)
        self._emit_progress(state_text if state_text not in ("", "Idle / Paused") else "Paused")
        self._wake_event.set()
        if log_pause:
            self._on_log(f"[||] Auto Shake {state_text}.")

    def stop_macro(self) -> None:
        self._cancel_start = True
        self._start_requested = False
        self.host.running = False
        self.host.stop_requested = True
        self._wake_event.set()

    def run_iteration(self) -> None:
        """Execute one tick of the Auto Shake detector/spammer loop."""
        if self._check_focus_guard():
            return

        now = time.perf_counter()
        rod = getattr(self.host, "special_rod", "None")
        frame = self.host.vision.grab_frame(special_rod=rod)
        info = self.host.vision.detect_bar_and_fish(frame, special_rod=rod)
        is_active = bool(info.get("active", False))

        if is_active:
            self._inactive_streak = 0
            self._active_streak += 1
            if not self._in_minigame and self._active_streak >= 2:
                self._in_minigame = True
                self.bites += 1
                self._on_log(f"[+] Bite #{self.bites} detected — Enter spam paused so you can reel manually.")
                if bool(getattr(config, "SHAKE_ONLY_PAUSE_ON_BITE", False)):
                    self._emit_progress(f"Bite #{self.bites} — Paused")
                    self.pause_macro(state_text=f"Bite #{self.bites} Detected", log_pause=False)
                    return
                self._on_state("Reeling (Manual)")
                self._emit_progress(f"Bite #{self.bites} — Reel manually!")
            time.sleep(0.05)
            return

        self._active_streak = 0
        if self._in_minigame:
            self._inactive_streak += 1
            if self._inactive_streak >= 4:
                self._in_minigame = False
                self._inactive_streak = 0
                delay = max(0.0, float(getattr(config, "SHAKE_ONLY_RESUME_DELAY", 0.0)))
                self._resume_after = now + delay
                if delay > 0.0:
                    self._on_state("Waiting Cast")
                    self._emit_progress(f"Reel finished — resuming shake in {delay:g}s")
                else:
                    self._on_state("Shaking")
                    self._emit_progress("Shaking (Enter spam) — stops during minigame")
            if self._in_minigame or now < self._resume_after:
                time.sleep(0.02)
                return

        if now < self._resume_after:
            time.sleep(min(0.02, max(0.005, self._resume_after - now)))
            return

        if self._status_text != "Shaking (Enter spam) — stops during minigame":
            self._on_state("Shaking")
            self._emit_progress("Shaking (Enter spam) — stops during minigame")

        self.host.kb_ctrl.press(Key.enter)
        self.host.kb_ctrl.release(Key.enter)
        self.presses += 1
        if self.presses == 1 or (self.presses % 10) == 0:
            self._emit_progress()
        interval_ms = max(5, int(getattr(config, "SHAKE_ONLY_INTERVAL_MS", 15) or 15))
        time.sleep(interval_ms / 1000.0)

    def run_loop(self) -> None:
        while not self.host.stop_requested:
            if not self.host.running:
                if getattr(self.host, "app_mode", "fishing") != "shake":
                    break
                if self._start_requested:
                    self._start_requested = False
                    self._wake_event.clear()
                    self.start_macro()
                    continue
                self._wake_event.wait(0.1)
                self._wake_event.clear()
                continue

            if self._waiting_for_focus_until > 0.0:
                focused = is_roblox_focused()
                if focused is True or focused is None:
                    self._waiting_for_focus_until = 0.0
                    if bool(getattr(config, "SHAKE_ONLY_SEND_BACKSLASH", False)):
                        self._press_ui_nav()
                    self._on_state("Shaking")
                    self._emit_progress("Shaking (Enter spam) — stops during minigame")
                elif time.perf_counter() >= self._waiting_for_focus_until:
                    self._waiting_for_focus_until = 0.0
                    self._on_log("[!] Focus Guard: Roblox window was not focused in time — pausing.")
                    self.pause_macro(state_text="Paused (Focus Lost)")
                    continue
                else:
                    time.sleep(0.1)
                    continue

            self.run_iteration()

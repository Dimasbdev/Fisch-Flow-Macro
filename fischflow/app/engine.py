"""
Unified Fishing Engine for FischFlow.
Shares a single, thread-safe execution loop across CLI and GUI with built-in
safety handlers: Focus Guard, pre-start rod check, anti-stuck input release,
display/window resync, and consecutive-failure disconnect guard.
"""

import math
import threading
import time
from pynput import mouse
from pynput.keyboard import Key

from fischflow.core import config
from fischflow.core.controller import WishkeeperGiftController, ensure_safe_cast_cursor, release_all_inputs
from fischflow.platform import inspect_display_environment, is_roblox_focused, detect_roblox_window
from fischflow.core.rods import resolve_rod_name


class FishingEngine:
    def __init__(
        self,
        host,
        on_status=None,
        on_state=None,
        on_stats=None,
        on_log=None,
        on_vision=None,
        on_display=None,
    ):
        self.host = host
        self._on_status = on_status or (lambda status, color: None)
        self._on_state = on_state or (lambda state: None)
        self._on_stats = on_stats or (lambda cycles, catches, fails: None)
        self._on_log = on_log or (lambda msg: None)
        self._on_vision = on_vision or (lambda info: None)
        self._on_display = on_display or (lambda env: None)

        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        self._start_requested = False
        self._cancel_start = False
        self._run_generation = 0
        self._bobber_out = False
        self._paused_state_text = "Idle / Paused"
        self._last_vision_emit = 0.0
        self._last_emitted_active = None
        self._last_focus_check = 0.0
        self._waiting_for_focus_until = 0.0
        self._last_equipped_slot = None
        self.wishkeeper_ctrl = WishkeeperGiftController()
        self._last_minigame_end_t = 0.0
        self._last_minigame_ok = True
        self._roblox_window_present = False
        self.consecutive_fails = 0
        self.safety_retries = 0
        self.total_fails = 0
        self.last_display_env = None

    def _sleep_interruptible(self, duration, require_running=False):
        deadline = time.perf_counter() + max(0.0, float(duration))
        while not self.host.stop_requested:
            if require_running and not self.host.running:
                break
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                break
            time.sleep(min(0.03, rem))

    def _emit_vision_throttled(self, info):
        if not getattr(self.host, "running", False):
            if self._last_emitted_active:
                self._last_emitted_active = False
                self._on_vision({"active": False})
            return
        now = time.perf_counter()
        cur_active = bool(info.get("active", False)) if info else False
        if cur_active != self._last_emitted_active or (now - self._last_vision_emit) >= 0.033:
            self._last_emitted_active = cur_active
            self._last_vision_emit = now
            self._on_vision(info)

    def _fail_count_attr(self):
        return "cast_fail_count" if hasattr(self.host, "cast_fail_count") else "fail_count"

    def _get_fail_count(self):
        return int(getattr(self.host, self._fail_count_attr(), 0))

    def _set_fail_count(self, val):
        setattr(self.host, self._fail_count_attr(), int(val))

    def release_all_inputs(self):
        release_all_inputs(
            reel_ctrl=getattr(self.host, "reel_ctrl", None),
            bellona_ctrl=getattr(self.host, "bellona_ctrl", None),
            fairy_ctrl=getattr(self.host, "fairy_ctrl", None),
            lullaby_ctrl=getattr(self.host, "lullaby_ctrl", None),
            mouse_ctrl=getattr(self.host, "mouse_ctrl", None),
            kb_ctrl=getattr(self.host, "kb_ctrl", None),
        )

    @staticmethod
    def _env_signature(env):
        if not isinstance(env, dict):
            return None
        return (
            bool(env.get("roblox_found", False)),
            int(env.get("width", 0) or 0),
            int(env.get("height", 0) or 0),
            int(env.get("window_x", 0) or 0),
            int(env.get("window_y", 0) or 0),
            bool(env.get("is_fullscreen", False)),
            int(env.get("scale_pct", 100) or 100),
        )

    def check_display_environment(self):
        """Inspect Roblox window, resolution, fullscreen state, and display scaling."""
        env = inspect_display_environment()
        self.last_display_env = env
        self._roblox_window_present = bool(env.get("roblox_found", False))
        if env.get("width") and env.get("height"):
            self.host.vision.update_resolution(
                env["width"],
                env["height"],
                env.get("window_x", 0),
                env.get("window_y", 0),
            )
        self._on_display(env)
        return env

    def sync_display_if_changed(self):
        """Poll display/window state and update config, overlays, and GUI badge when geometry/fullscreen changes."""
        env = inspect_display_environment()
        prev_sig = self._env_signature(self.last_display_env)
        cur_sig = self._env_signature(env)
        if cur_sig != prev_sig:
            self.last_display_env = env
            self._roblox_window_present = bool(env.get("roblox_found", False))
            if env.get("width") and env.get("height"):
                self.host.vision.update_resolution(
                    env["width"],
                    env["height"],
                    env.get("window_x", 0),
                    env.get("window_y", 0),
                )
            self._on_display(env)
            return True
        return False

    def _check_focus_guard(self, force=False):
        """
        Pause cleanly if Focus Guard is enabled and Roblox lost active window focus.
        Only enforces when a Roblox window was detected at start (avoids false positives in headless runs).
        """
        if not getattr(config, "FOCUS_GUARD_ENABLED", True):
            return False
        if not self._roblox_window_present:
            return False
        now = time.perf_counter()
        if not force and (now - self._last_focus_check) < 0.25:
            return False
        self._last_focus_check = now
        focused = is_roblox_focused()
        if focused is False:
            self._on_log("[!] Focus Guard: Roblox lost focus — releasing inputs & pausing.")
            self.pause_macro(state_text="Paused (Focus Lost)")
            return True
        return False

    def initial_equip_rod(self):
        """
        Prepare rod on start without blindly toggling Slot 1.
        Requires the user to hold/equip their rod beforehand unless AUTO_EQUIP_ON_START is explicitly enabled.
        """
        self.host.mouse_ctrl.release(mouse.Button.left)
        self.host.mouse_ctrl.release(mouse.Button.right)
        time.sleep(0.05)

        if not getattr(config, "AUTO_EQUIP_ON_START", False):
            self.host.rod_equipped_once = True
            return

        slot_key = str(getattr(config, "ROD_SLOT_KEY", "1")).strip()
        if slot_key == "1" and self.host.vision.is_hotbar_slot_equipped(1):
            self._on_log("[*] Hotbar Slot 1 is already active.")
        elif slot_key:
            self.host.kb_ctrl.press(slot_key)
            time.sleep(0.05)
            self.host.kb_ctrl.release(slot_key)
            time.sleep(0.45)
        self.host.rod_equipped_once = True

    def verify_rod_equipped_preflight(self):
        """
        Check hotbar state before starting. If the Roblox hotbar is clearly visible
        and NO slot is selected, warn and block start so the user equips their rod first.
        """
        self._last_equipped_slot = None
        if not getattr(config, "REQUIRE_EQUIPPED_ROD", True):
            return True
        detect_fn = getattr(self.host.vision, "detect_hotbar_state", None)
        if not callable(detect_fn):
            return True
        try:
            hb = detect_fn()
        except Exception:
            return True
        if isinstance(hb, dict) and hb.get("hotbar_visible") and not hb.get("any_equipped"):
            self._on_log("[!] Equip/hold your fishing rod first before starting FischFlow!")
            self._on_status("PAUSED", "#f59e0b")
            self._on_state("Equip Rod First")
            return False
        if isinstance(hb, dict) and hb.get("any_equipped") and hb.get("equipped_slot"):
            self._last_equipped_slot = str(hb["equipped_slot"])
            self._on_log(f"[*] Rod equipped in hotbar slot {hb['equipped_slot']}.")
        else:
            self._on_log("[*] Ensure your fishing rod is held in hand before casting.")
        return True

    def start_macro(self):
        self._cancel_start = False
        with self._lock:
            if self.host.running or self._cancel_start or self.host.stop_requested:
                return
            env = self.check_display_environment()
            self._on_log(f"[*] Display check: {env['summary']}")
            for warn in env.get("warnings", []):
                self._on_log(f"[!] {warn}")

            if self._cancel_start or self.host.stop_requested:
                return
            if not self.verify_rod_equipped_preflight():
                return
            if self._cancel_start or self.host.stop_requested:
                return

            self._run_generation += 1
            self._bobber_out = False
            self._paused_state_text = "Idle / Paused"
            self.consecutive_fails = 0
            self.safety_retries = 0
            self.host.running = True
            self._last_focus_check = time.perf_counter()
            self._waiting_for_focus_until = 0.0
            self._on_status("RUNNING", "#10b981")

            if self._roblox_window_present and getattr(config, "FOCUS_GUARD_ENABLED", True):
                if is_roblox_focused() is False:
                    self._waiting_for_focus_until = time.perf_counter() + 5.0
                    self._on_state("Focus Roblox Window")
                    self._on_log("[*] Click the Roblox window within 5s to begin (Focus Guard active).")
                else:
                    self._on_state("Casting")
            else:
                self._on_state("Casting")

            self._on_log("[+] FischFlow RUNNING.")

            if getattr(config, "AUTO_ZOOM_CAMERA", False) and not self.host.rod_equipped_once:
                self.auto_zoom_camera()

            if not self.host.rod_equipped_once:
                self.initial_equip_rod()

    def pause_macro(self, state_text="Idle / Paused"):
        # Flip running flag immediately before acquiring locks so worker stops issuing inputs right away
        was_running_fast = bool(getattr(self.host, "running", False))
        self.host.running = False
        self._run_generation += 1
        self._paused_state_text = state_text
        self._start_requested = False
        self._cancel_start = True
        self._waiting_for_focus_until = 0.0
        self._wake_event.set()
        with self._lock:
            was_running = was_running_fast or bool(self.host.running)
            self.host.running = False
            self._paused_state_text = state_text
            self._start_requested = False
            self._waiting_for_focus_until = 0.0
            self.release_all_inputs()
            if was_running or state_text != "Idle / Paused":
                self._on_status("PAUSED", "#f59e0b")
                self._on_state(state_text)
                self._on_vision({"active": False})
                if state_text == "Idle / Paused":
                    self._on_log("[||] FischFlow PAUSED.")

    def request_start(self):
        self._start_requested = True
        self._wake_event.set()

    def request_toggle(self):
        if getattr(self.host, "running", False):
            self.pause_macro()
        elif self._start_requested:
            self._start_requested = False
        else:
            self.request_start()

    def toggle_run(self):
        with self._lock:
            if self.host.running:
                self.pause_macro()
            else:
                self.start_macro()

    def stop_macro(self):
        self.host.running = False
        self.host.stop_requested = True
        self._run_generation += 1
        self._bobber_out = False
        self._start_requested = False
        self._waiting_for_focus_until = 0.0
        self._wake_event.set()
        with self._lock:
            self.host.running = False
            self.host.stop_requested = True
            self._bobber_out = False
            self._start_requested = False
            self._waiting_for_focus_until = 0.0
            self.release_all_inputs()
            self._on_status("STOPPED", "#ef4444")
            self._on_state("Idle / Paused")
            self._on_vision({"active": False})
            self._on_log("[!] FischFlow STOPPED.")

    def auto_zoom_camera(self):
        self._on_log("[*] Adjusting camera zoom...")
        for _ in range(20):
            self.host.mouse_ctrl.scroll(0, 1)
            time.sleep(0.025)
        time.sleep(0.05)
        self.host.mouse_ctrl.scroll(0, -1)
        time.sleep(0.2)

    def _recall_bobber_on_pause(self, settle_delay=0.0):
        """
        Retract an active cast if the user paused mid-cast/mid-wait while Roblox still has focus,
        so resuming with Start later casts cleanly instead of reeling in the old bobber and failing.
        """
        if not self._bobber_out:
            return
        try:
            if self.host.stop_requested or self._paused_state_text != "Idle / Paused":
                return
            if self._roblox_window_present and is_roblox_focused() is False:
                return
            if settle_delay > 0.0:
                self._sleep_interruptible(settle_delay, require_running=False)
            if self.host.stop_requested or self.host.running:
                return
            if self._roblox_window_present and is_roblox_focused() is False:
                return
            if self.host.vision.is_pause_menu_open():
                return
            ensure_safe_cast_cursor(self.host.mouse_ctrl)
            self.host.mouse_ctrl.click(mouse.Button.left)
            retract_wait = 0.02 if float(getattr(config, "CAST_HOLD_DURATION", 1.0)) < 0.05 else 0.65
            time.sleep(retract_wait)
        finally:
            self._bobber_out = False

    def _safe_retract_delay(self) -> float:
        """Return safe post-retract wait before next cast (fast for mocked 0.01s tests)."""
        if float(getattr(config, "CAST_HOLD_DURATION", 1.0)) < 0.05:
            return 0.02
        return 0.95

    def _reset_rod_via_slot(self, slot_key: str) -> bool:
        """Unequip then re-equip `slot_key` so orphaned bobbers/phase desyncs clear idempotently."""
        key_str = str(slot_key or "").strip()
        if not key_str:
            return False
        fast_test = float(getattr(config, "CAST_HOLD_DURATION", 1.0)) < 0.05
        req_run = bool(self.host.running)
        d1 = 0.01 if fast_test else max(0.40, float(getattr(config, "SLOT_SWAP_DELAY_1", 0.20)))
        d2 = 0.01 if fast_test else max(0.80, float(getattr(config, "SLOT_SWAP_DELAY_2", 0.35)))

        self.host.kb_ctrl.press(key_str)
        time.sleep(0.05)
        self.host.kb_ctrl.release(key_str)
        self._sleep_interruptible(d1, require_running=req_run)
        if self.host.stop_requested or (req_run and not self.host.running):
            self._bobber_out = False
            return False

        self.host.kb_ctrl.press(key_str)
        time.sleep(0.05)
        self.host.kb_ctrl.release(key_str)
        self._sleep_interruptible(d2, require_running=req_run)

        # Verify hotbar did not leave slot unequipped if equip key dropped or animated slowly
        detect_fn = getattr(self.host.vision, "detect_hotbar_state", None)
        if callable(detect_fn) and not fast_test and not self.host.stop_requested and (not req_run or self.host.running):
            try:
                hb_chk = detect_fn()
                if isinstance(hb_chk, dict) and hb_chk.get("hotbar_visible") and not hb_chk.get("any_equipped"):
                    self.host.kb_ctrl.press(key_str)
                    time.sleep(0.05)
                    self.host.kb_ctrl.release(key_str)
                    self._sleep_interruptible(d2, require_running=req_run)
            except Exception:
                pass

        self._bobber_out = False
        return True

    def force_unstick_recovery(self):
        self._on_state("Unsticking")
        fails = self._get_fail_count()
        self._on_log(f"[!] Unstick Recovery ({fails}x consecutive failures)...")
        self.host.mouse_ctrl.release(mouse.Button.left)
        self.host.mouse_ctrl.release(mouse.Button.right)
        time.sleep(0.12)

        if self.host.vision.is_pause_menu_open():
            self.host.kb_ctrl.press(Key.esc)
            time.sleep(0.04)
            self.host.kb_ctrl.release(Key.esc)
            time.sleep(0.15)

        detect_fn = getattr(self.host.vision, "detect_hotbar_state", None)
        hb = None
        if callable(detect_fn):
            try:
                hb = detect_fn()
            except Exception:
                hb = None

        live_slot = ""
        hotbar_visible = isinstance(hb, dict) and bool(hb.get("hotbar_visible"))
        any_equipped = isinstance(hb, dict) and bool(hb.get("any_equipped"))
        if any_equipped and hb.get("equipped_slot"):
            live_slot = str(hb["equipped_slot"]).strip()
            self._last_equipped_slot = live_slot

        detected_slot = live_slot or (str(self._last_equipped_slot).strip() if self._last_equipped_slot else "")
        if detected_slot:
            slot_key = detected_slot
        elif getattr(config, "AUTO_EQUIP_ON_START", False):
            slot_key = str(getattr(config, "ROD_SLOT_KEY", "1")).strip()
        else:
            slot_key = ""

        did_equip_action = False
        bag_key = str(getattr(config, "BAG_SLOT_KEY", "") or "").strip()

        if hotbar_visible and not any_equipped:
            # Rod actually became unequipped: re-equip it once if we know its slot.
            if slot_key:
                equip_wait = 0.01 if float(getattr(config, "CAST_HOLD_DURATION", 1.0)) < 0.05 else max(0.75, float(config.SLOT_SWAP_DELAY_2))
                self.host.kb_ctrl.press(slot_key)
                time.sleep(0.05)
                self.host.kb_ctrl.release(slot_key)
                time.sleep(equip_wait)
                did_equip_action = True
                self._bobber_out = False
            else:
                self._on_log("[!] Hotbar shows no item equipped — equip your rod before casting.")
        elif slot_key and bag_key and bag_key != slot_key:
            # Explicit bag swap configured by user: swap to bag then back to rod once.
            self.host.kb_ctrl.press(bag_key)
            time.sleep(0.05)
            self.host.kb_ctrl.release(bag_key)
            time.sleep(config.SLOT_SWAP_DELAY_1)
            self.host.kb_ctrl.press(slot_key)
            time.sleep(0.05)
            self.host.kb_ctrl.release(slot_key)
            time.sleep(max(0.75, float(config.SLOT_SWAP_DELAY_2)) if float(getattr(config, "CAST_HOLD_DURATION", 1.0)) >= 0.05 else config.SLOT_SWAP_DELAY_2)
            did_equip_action = True
            self._bobber_out = False
        elif hotbar_visible and any_equipped and slot_key and fails >= max(1, int(getattr(config, "UNSTICK_AFTER", 2))):
            # Without a separate bag slot, unequip+re-equip the rod slot idempotently to clear
            # any phase-inverted bobber or stuck rod state on all rods.
            did_equip_action = self._reset_rod_via_slot(slot_key)

        # Never left-click blindly after re-equipping or when idle: a stray click drops a 0% cast
        # and flips the next cast_rod() into reeling instead of casting. Only recall if _bobber_out.
        ensure_safe_cast_cursor(self.host.mouse_ctrl)
        if self._bobber_out and not did_equip_action:
            self.host.mouse_ctrl.click(mouse.Button.left)
            self._bobber_out = False
            self._sleep_interruptible(self._safe_retract_delay(), require_running=True)

        self._set_fail_count(0)

    def _perform_safety_cooldown(self, max_retries: int) -> bool:
        """
        Wait through a non-blocking safety cooldown before auto-retrying after
        consecutive failures, while keeping Focus Guard and window-close guards active.
        """
        self.release_all_inputs()
        cooldown = max(0.05, float(getattr(config, "SAFETY_RETRY_COOLDOWN", 25.0)))
        self._on_log(
            f"[!] Safety Cooldown ({self.safety_retries}/{max_retries}): "
            f"{self.consecutive_fails} consecutive failures — waiting {cooldown:.0f}s before auto-retry..."
        )
        deadline = time.perf_counter() + cooldown
        last_sec = -1
        while self.host.running and not self.host.stop_requested:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                break
            if self._roblox_window_present and detect_roblox_window() is None:
                self._on_log("[!] Safety Pause: Roblox window disappeared.")
                self.pause_macro(state_text="Paused (Window Closed)")
                return False
            if self._check_focus_guard(force=True):
                return False
            sec = max(1, int(math.ceil(rem)))
            if sec != last_sec:
                last_sec = sec
                self._on_state(f"Cooldown {sec}s")
            time.sleep(min(0.25, rem))

        if not self.host.running or self.host.stop_requested:
            return False

        if self.host.vision.is_pause_menu_open():
            self.host.kb_ctrl.press(Key.esc)
            time.sleep(0.04)
            self.host.kb_ctrl.release(Key.esc)
            time.sleep(0.15)

        self.consecutive_fails = 0
        self._set_fail_count(0)
        self._on_stats(self.host.cycle_count, self.host.catch_count, self.total_fails)
        self.force_unstick_recovery()
        if not self.host.running or self.host.stop_requested:
            return False
        self._on_log(f"[*] Cooldown complete — resuming fishing (Retry #{self.safety_retries}/{max_retries}).")
        return True

    def cast_rod(self):
        if ensure_safe_cast_cursor(self.host.mouse_ctrl):
            time.sleep(0.05)

        was_running = bool(self.host.running)
        if was_running:
            self._bobber_out = True
        self.host.mouse_ctrl.press(mouse.Button.left)
        try:
            self._sleep_interruptible(config.CAST_HOLD_DURATION, require_running=was_running)
        finally:
            self.host.mouse_ctrl.release(mouse.Button.left)

        if was_running and (not self.host.running or self.host.stop_requested):
            return

        bobber_delay = (
            min(0.25, config.BOBBER_WAIT_DELAY)
            if getattr(config, "NO_SHAKE", False)
            else config.BOBBER_WAIT_DELAY
        )
        self._sleep_interruptible(bobber_delay, require_running=was_running)

    def shake_loop(self):
        start_time = time.time()
        active_streak = 0
        no_shake = getattr(config, "NO_SHAKE", False)
        canonical_rod = resolve_rod_name(self.host.special_rod)
        is_bellona = (canonical_rod == "Bellona's Waraxe")

        while self.host.running and not self.host.stop_requested:
            if self._check_focus_guard():
                return False

            frame = self.host.vision.grab_frame(special_rod=self.host.special_rod)
            info = self.host.vision.detect_bar_and_fish(frame, special_rod=self.host.special_rod)
            self._emit_vision_throttled(info)

            if is_bellona:
                strike_ok = (info.get("bel_res", 0) == 2)
            else:
                strike_ok = bool(info.get("active") and (info.get("bar_found", False) or info.get("fairy_active", False)))

            if strike_ok:
                active_streak += 1
                if active_streak >= (1 if no_shake else 2):
                    self._bobber_out = False
                    return True
            else:
                active_streak = 0

            if (time.time() - start_time) > config.SHAKE_TIMEOUT:
                return False

            if not no_shake:
                self.host.kb_ctrl.press(Key.enter)
                self.host.kb_ctrl.release(Key.enter)
                time.sleep(config.SHAKE_SPAM_INTERVAL)
            else:
                time.sleep(0.015)

        return False

    def minigame_loop(self):
        self.host.reel_ctrl.reset()
        self.host.vision.reset()
        canonical_rod = resolve_rod_name(self.host.special_rod)
        is_bellona = (canonical_rod == "Bellona's Waraxe")
        is_fairy = (canonical_rod == "Black Fairy")
        is_stellar = (canonical_rod == "Stellarwave Melody")
        is_lullaby = (canonical_rod == "Lullaby")
        is_pinion = (canonical_rod == "Pinion's Aria")
        is_duskwire = (canonical_rod == "Duskwire")
        is_halibut = (canonical_rod == "Halibut Harpoon")
        is_wishkeeper = (canonical_rod == "Santa's Wishkeeper")
        is_yarncaster = (canonical_rod == "Nico's Yarncaster")
        is_requiem = (canonical_rod == "Requiem")

        if is_bellona:
            self.host.bellona_ctrl.reset()
            bel_no_strong = 0
            minigame_lost = 0
        if is_fairy:
            self.host.fairy_ctrl.reset()
        if is_stellar and getattr(self.host, "stellar_ctrl", None) is not None:
            self.host.stellar_ctrl.reset()
        if is_lullaby and getattr(self.host, "lullaby_ctrl", None) is not None:
            self.host.lullaby_ctrl.reset()
        if is_wishkeeper:
            self.wishkeeper_ctrl.reset()

        bar_lost_time = None
        no_bar_time = None
        minigame_start_time = time.time()
        minigame_timed_out = False
        active_frames = 0
        prev_loop_t0 = None
        ema_dt = 1.0 / 120.0
        loop_fps = 120.0

        try:
            while self.host.running and not self.host.stop_requested:
                loop_t0 = time.perf_counter()
                if prev_loop_t0 is not None:
                    dt_loop = loop_t0 - prev_loop_t0
                    if 0.0001 < dt_loop < 0.25:
                        ema_dt = 0.85 * ema_dt + 0.15 * dt_loop
                        loop_fps = 1.0 / ema_dt
                prev_loop_t0 = loop_t0

                if self._check_focus_guard():
                    break

                if (time.time() - minigame_start_time) > getattr(config, "MINIGAME_TIMEOUT", 50.0):
                    self._on_log(f"[-] Failsafe: Minigame timeout (exceeded {getattr(config, 'MINIGAME_TIMEOUT', 50.0)}s).")
                    minigame_timed_out = True
                    break

                if is_fairy:
                    frame, note_frame = self.host.vision.grab_fairy_combined()
                else:
                    note_frame = None
                    frame = self.host.vision.grab_frame(special_rod=self.host.special_rod)

                info = self.host.vision.detect_bar_and_fish(
                    frame,
                    special_rod=self.host.special_rod,
                    note_frame_rgb=note_frame,
                )
                # Actuate Black Fairy ability key immediately before UI/Qt signal dispatch
                if is_fairy:
                    prev_press = self.host.fairy_ctrl.press_count
                    self.host.fairy_ctrl.update(info)
                    if self.host.fairy_ctrl.press_count > prev_press:
                        k_name = getattr(self.host.fairy_ctrl, "key_name", "key").upper()
                        self._on_log(f"[!] Black Fairy: Ability Key ({k_name}) actuated ({self.host.fairy_ctrl.key_ms}ms)")

                if isinstance(info, dict):
                    info["fps"] = loop_fps

                if is_bellona:
                    self._emit_vision_throttled(info)
                    bel_res = info.get("bel_res", 2 if info.get("active") else 0)
                    if bel_res == 2:
                        bel_no_strong = 0
                        bel_saw_strong = True
                    else:
                        bel_no_strong += 1

                    if bel_res == 0:
                        minigame_lost += 1
                        if minigame_lost == 1:
                            self.host.bellona_ctrl.release()
                        if minigame_lost >= getattr(config, "BELLONA_FAILSAFE_LOST", 8):
                            break
                        rem = 0.016 - (time.perf_counter() - loop_t0)
                        if rem > 0.0005:
                            time.sleep(rem)
                        continue

                    minigame_lost = 0
                    if bel_no_strong >= getattr(config, "BELLONA_FAILSAFE_NO_STRONG", 150):
                        self.host.bellona_ctrl.release()
                        if not bel_saw_strong:
                            minigame_timed_out = True
                        break

                    self.host.bellona_ctrl.update(info)
                    active_frames += 1
                    rem = 0.016 - (time.perf_counter() - loop_t0)
                    if rem > 0.0005:
                        time.sleep(rem)
                    continue

                if not info["active"]:
                    if bar_lost_time is None:
                        bar_lost_time = time.time()
                    elif (time.time() - bar_lost_time) >= getattr(config, "BAR_LOST_TIMEOUT", 0.75):
                        self._emit_vision_throttled(info)
                        break
                else:
                    bar_lost_time = None
                    active_frames += 1

                if not info.get("bar_found", False) and not info.get("fairy_active", False):
                    if no_bar_time is None:
                        no_bar_time = time.time()
                    elif (time.time() - no_bar_time) >= getattr(config, "NO_BAR_TIMEOUT", 2.0):
                        self._emit_vision_throttled(info)
                        self._on_log(f"[-] Failsafe: Bar not detected for > {getattr(config, 'NO_BAR_TIMEOUT', 2.0)}s.")
                        break
                else:
                    no_bar_time = None

                target = info.get("target_x", info.get("fish_x", -1))
                if target < 0:
                    target = info.get("fish_x", -1)

                if info["bar_found"] and is_lullaby and getattr(self.host, "lullaby_ctrl", None) is not None:
                    beat_fired = self.host.lullaby_ctrl.update(info)
                    if beat_fired:
                        hit_n = self.host.lullaby_ctrl.hit_count
                        if hit_n <= 3 or (hit_n % 5) == 0:
                            ang = info.get("lullaby_angle")
                            ang_str = f"{ang:.0f}°" if ang is not None else "edge"
                            self._on_log(f"[!] Lullaby: Metronome hit #{hit_n} ({ang_str})")
                elif is_wishkeeper and info["bar_found"] and target >= 0:
                    wk_ev = self.wishkeeper_ctrl.step(info, self.host.reel_ctrl)
                    if wk_ev.startswith("gift_airborne:"):
                        _, n_str = wk_ev.split(":")
                        self._on_log(f"[!] Wishkeeper: Gift #{n_str} airborne (vision confirmed)")
                elif info["bar_found"] and target >= 0:
                    if is_stellar and getattr(self.host, "stellar_ctrl", None) is not None:
                        clicked_sign = self.host.stellar_ctrl.update(
                            info,
                            reel_ctrl=self.host.reel_ctrl,
                            vision_state=getattr(self.host.vision, "stellarwave_state", None),
                        )
                        if clicked_sign:
                            self._emit_vision_throttled(info)
                            self._on_log(
                                f"[!] Stellarwave: Clicked Zodiac '{clicked_sign}' "
                                f"({int(info.get('lit_count', 0)) + 1}/12)"
                            )
                            continue
                    self.host.reel_ctrl.update(
                        info["bar_center"],
                        target,
                        info["frame_width"],
                        bar_left=info.get("bar_left", -1),
                        bar_right=info.get("bar_right", -1),
                        special_rod=self.host.special_rod,
                        inverted=bool(info.get("inverted", False)),
                        is_note=bool(info.get("is_note", False)),
                    )
                else:
                    if is_lullaby and getattr(self.host, "lullaby_ctrl", None) is not None:
                        self.host.lullaby_ctrl.release()
                    self.host.reel_ctrl.release()

                self._emit_vision_throttled(info)

                loop_dt = 0.004 if (is_fairy or is_pinion or is_duskwire or is_lullaby or is_halibut or is_wishkeeper or is_yarncaster or is_requiem) else 0.008
                rem = loop_dt - (time.perf_counter() - loop_t0)
                if rem > 0.0005:
                    time.sleep(rem)
        finally:
            self.release_all_inputs()
            self._last_minigame_end_t = time.perf_counter()

        if minigame_timed_out:
            return False
        return active_frames >= 5

    def run_loop(self):
        last_idle_sync_t = time.perf_counter()
        try:
            while not self.host.stop_requested:
                if not self.host.running:
                    if getattr(self.host, "app_mode", "fishing") != "fishing":
                        break
                    if self._start_requested:
                        self._start_requested = False
                        self._wake_event.clear()
                        self.start_macro()
                        continue
                    now = time.perf_counter()
                    if (now - last_idle_sync_t) >= 1.2:
                        last_idle_sync_t = now
                        try:
                            self.sync_display_if_changed()
                        except Exception:
                            pass
                    self._wake_event.wait(0.1)
                    self._wake_event.clear()
                    continue
                last_idle_sync_t = time.perf_counter()

                if self._waiting_for_focus_until > 0.0:
                    focused = is_roblox_focused()
                    if focused is True or focused is None:
                        self._waiting_for_focus_until = 0.0
                    elif time.perf_counter() >= self._waiting_for_focus_until:
                        self._waiting_for_focus_until = 0.0
                        self._on_log("[!] Focus Guard: Roblox window was not focused in time — pausing.")
                        self.pause_macro(state_text="Paused (Focus Lost)")
                        continue
                    else:
                        time.sleep(0.1)
                        continue

                if self._check_focus_guard(force=True):
                    continue

                # Window-closed / crash guard
                if self._roblox_window_present and detect_roblox_window() is None:
                    self._on_log("[!] Safety Pause: Roblox window disappeared.")
                    self.pause_macro(state_text="Paused (Window Closed)")
                    continue

                # Consecutive-fail disconnect / no-water guard (with AFK Cooldown & Auto-Retry)
                max_fails = getattr(config, "MAX_CONSECUTIVE_FAILS", 6)
                if self.consecutive_fails >= max_fails:
                    auto_retry = bool(getattr(config, "SAFETY_AUTO_RETRY", True))
                    max_retries = max(1, int(getattr(config, "SAFETY_MAX_RETRIES", 3)))
                    if auto_retry and self.safety_retries < max_retries:
                        self.safety_retries += 1
                        self._perform_safety_cooldown(max_retries)
                        continue
                    retry_note = f" after {self.safety_retries}x cooldown retries" if auto_retry else ""
                    self._on_log(
                        f"[!] Safety Pause: {self.consecutive_fails} consecutive failures{retry_note} — check connection, bait, or water view."
                    )
                    self.pause_macro(state_text="Safety Pause")
                    continue

                if self._get_fail_count() >= getattr(config, "UNSTICK_AFTER", 2):
                    self.force_unstick_recovery()
                    if not self.host.running:
                        continue

                cycle_gen = self._run_generation
                self.host.cycle_count += 1
                self._on_stats(self.host.cycle_count, self.host.catch_count, self.total_fails)
                self._on_log(f"\n--- Cycle #{self.host.cycle_count} started ---")

                self._on_state("Casting")
                if self._last_minigame_end_t > 0.0 and float(getattr(config, "RESTART_DELAY", 1.0)) >= 0.05:
                    # Ensure Roblox post-catch showcase / animation cooldown has cleared before MouseButton1Down
                    min_post_mg = 0.48 if self._last_minigame_ok else 0.90
                    rem_post = min_post_mg - (time.perf_counter() - self._last_minigame_end_t)
                    if rem_post > 0.01:
                        self._sleep_interruptible(rem_post, require_running=True)
                    if not self.host.running or self._run_generation != cycle_gen:
                        continue
                self._on_log("[*] Casting rod...")
                self.cast_rod()
                if not self.host.running or self._run_generation != cycle_gen:
                    self._recall_bobber_on_pause(settle_delay=0.25)
                    continue

                if getattr(config, "NO_SHAKE", False):
                    self._on_state("Waiting for Bite")
                    self._on_log("[*] Waiting for bite (No Shake)...")
                else:
                    self._on_state("Fase Shake")
                    self._on_log("[*] Shaking (Enter spam)...")

                hit = self.shake_loop()
                if not self.host.running or self._run_generation != cycle_gen:
                    self._recall_bobber_on_pause()
                    continue

                if not hit:
                    new_f = self._get_fail_count() + 1
                    self._set_fail_count(new_f)
                    self.consecutive_fails += 1
                    self.total_fails += 1
                    self._on_stats(self.host.cycle_count, self.host.catch_count, self.total_fails)
                    self._on_log(f"[-] Shake timeout / no bite (Fail #{self.total_fails}).")

                    if not self.host.running or self.host.stop_requested or self._run_generation != cycle_gen:
                        self._recall_bobber_on_pause()
                        continue
                    if self.host.vision.is_pause_menu_open():
                        self.host.kb_ctrl.press(Key.esc)
                        time.sleep(0.04)
                        self.host.kb_ctrl.release(Key.esc)
                        time.sleep(0.12)

                    if not self.host.running or self.host.stop_requested or self._run_generation != cycle_gen:
                        self._recall_bobber_on_pause()
                        continue
                    reset_done = False
                    detect_fn = getattr(self.host.vision, "detect_hotbar_state", None)
                    if callable(detect_fn):
                        try:
                            hb = detect_fn()
                            if isinstance(hb, dict) and hb.get("hotbar_visible") and hb.get("any_equipped") and hb.get("equipped_slot"):
                                self._last_equipped_slot = str(hb["equipped_slot"])
                                reset_done = self._reset_rod_via_slot(self._last_equipped_slot)
                        except Exception:
                            reset_done = False
                    if (not reset_done) and self._bobber_out:
                        ensure_safe_cast_cursor(self.host.mouse_ctrl)
                        self.host.mouse_ctrl.click(mouse.Button.left)
                        self._bobber_out = False
                        self._sleep_interruptible(self._safe_retract_delay(), require_running=True)
                    continue

                self._bobber_out = False
                self._on_state("Playing minigame")
                self._on_log("[!] Strike! Minigame active...")
                self._set_fail_count(0)

                success = self.minigame_loop()
                self._last_minigame_ok = bool(success)
                self._bobber_out = False
                if not self.host.running or self._run_generation != cycle_gen:
                    continue

                if success:
                    self.host.catch_count += 1
                    self._set_fail_count(0)
                    self.consecutive_fails = 0
                    self.safety_retries = 0
                    self._on_stats(self.host.cycle_count, self.host.catch_count, self.total_fails)
                    self._on_log(f"[+] Cycle #{self.host.cycle_count} completed (Total success: {self.host.catch_count}).")
                else:
                    new_f = self._get_fail_count() + 1
                    self._set_fail_count(new_f)
                    self.consecutive_fails += 1
                    self.total_fails += 1
                    self._on_stats(self.host.cycle_count, self.host.catch_count, self.total_fails)
                    self._on_log(f"[-] Minigame lost / interrupted (Fail #{self.total_fails}).")

                self._on_state("Restarting")
                self._sleep_interruptible(config.RESTART_DELAY, require_running=True)
        finally:
            self.release_all_inputs()

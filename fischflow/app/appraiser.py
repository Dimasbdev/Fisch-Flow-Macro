"""
Auto Appraise runner engine using visual screen OCR (`AppraisalVision`).
Automates NPC Appraiser interaction via standard mouse/keyboard input only.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from pynput import mouse

from fischflow.core import config
from fischflow.platform import detect_roblox_window, is_roblox_focused
from fischflow.vision.appraiser import (
    AppraisalSnapshot,
    AppraisalTarget,
    AppraisalVision,
    evaluate_appraisal_target,
    inspect_target_mutations,
    parse_mutation_list,
)


def build_target_from_config() -> AppraisalTarget:
    """Construct an `AppraisalTarget` from current `config` settings."""
    return AppraisalTarget(
        mutations=parse_mutation_list(getattr(config, "APPRAISE_TARGET_MUTATIONS", "")),
        require_alpha=bool(getattr(config, "APPRAISE_REQUIRE_ALPHA", False)),
        require_shiny=bool(getattr(config, "APPRAISE_REQUIRE_SHINY", False)),
        require_sparkling=bool(getattr(config, "APPRAISE_REQUIRE_SPARKLING", False)),
        size_mode=str(getattr(config, "APPRAISE_SIZE_MODE", "Any") or "Any"),
        min_weight_kg=float(getattr(config, "APPRAISE_MIN_WEIGHT_KG", 0.0) or 0.0),
        match_mode=str(getattr(config, "APPRAISE_MATCH_MODE", "any") or "any"),
    )


def format_snapshot_summary(snap: AppraisalSnapshot) -> str:
    """Format a compact one-line summary of an appraisal roll result."""
    tags = []
    if snap.alpha:
        tags.append("Alpha")
    if snap.shiny:
        tags.append("Shiny")
    if snap.sparkling:
        tags.append("Sparkling")
    if snap.size_tag:
        tags.append(snap.size_tag)
    if snap.mutation:
        tags.append(snap.mutation)
    label = " ".join(tags) if tags else "No Mutation"
    if snap.mutation_removed and not snap.mutation:
        label = f"{label} [Mut Removed]" if tags else "Mutation Removed"
    if snap.weight_kg is not None:
        label += f" ({snap.weight_kg:g}Kg)"
    elif snap.weight_delta_kg is not None:
        arrow = "↓" if snap.weight_delta_dir == "down" else "↑"
        label += f" ({arrow}{snap.weight_delta_kg:g}kg)"
    return label


class AutoAppraiseEngine:
    """
    Runs inside `BotWorker` when `APP_MODE == 'appraise'`, sharing Focus Guard,
    global hotkeys, and clean stop/pause lifecycle with `FishingEngine`.
    """

    def __init__(
        self,
        host,
        appraisal_vision: Optional[AppraisalVision] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
        on_state: Optional[Callable[[str], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_display: Optional[Callable[[dict], None]] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
    ):
        self.host = host
        self.vision = appraisal_vision or AppraisalVision()
        self._on_status = on_status or (lambda _s, _c: None)
        self._on_state = on_state or (lambda _s: None)
        self._on_log = on_log or (lambda _m: None)
        self._on_display = on_display or (lambda _e: None)
        self._on_progress = on_progress or (lambda _p: None)

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._start_requested = False
        self._cancel_start = False
        self._roblox_window_present = False
        self._waiting_for_focus_until = 0.0
        self._last_focus_check = 0.0

        self.rolls = 0
        self.spent_coins = 0
        self.currency = self._initial_currency()
        self.next_roll_cost: Optional[int] = None
        self.last_summary = "--"
        self._last_toast_sig = ""
        self._last_label_outcome: Optional[AppraisalSnapshot] = None

    @staticmethod
    def _initial_currency() -> str:
        mode = str(getattr(config, "APPRAISE_NPC_MODE", "auto") or "auto").lower()
        return "S$" if mode == "shady" else "C$"

    def _sync_currency(self, detected: str, emit: bool = False) -> None:
        mode = str(getattr(config, "APPRAISE_NPC_MODE", "auto") or "auto").lower()
        if mode == "shady":
            target = "S$"
        elif mode == "standard":
            target = "C$"
        elif detected in ("C$", "S$"):
            target = detected
        else:
            return
        if target != self.currency:
            self.currency = target
            label = "Shady Appraiser (S$)" if target == "S$" else "Standard Appraiser (C$)"
            self._on_log(f"[*] Detected {label}.")
            if emit:
                self._emit_progress("Rolling" if self.host.running else "Ready")

    def _emit_progress(self, status_text: str = "") -> None:
        self._on_progress(
            {
                "rolls": self.rolls,
                "spent": self.spent_coins,
                "currency": self.currency,
                "next_cost": self.next_roll_cost,
                "last": self.last_summary,
                "status": status_text,
            }
        )

    def _sleep_interruptible(self, duration: float, require_running: bool = True) -> bool:
        end_t = time.perf_counter() + max(0.0, float(duration))
        while time.perf_counter() < end_t:
            if self.host.stop_requested or (require_running and not self.host.running):
                return False
            time.sleep(min(0.04, max(0.0, end_t - time.perf_counter())))
        return not self.host.stop_requested and (not require_running or self.host.running)

    def _check_focus_guard(self, force: bool = False) -> bool:
        if not getattr(config, "FOCUS_GUARD_ENABLED", True) or not self._roblox_window_present:
            return False
        now = time.perf_counter()
        if not force and (now - self._last_focus_check) < 0.25:
            return False
        self._last_focus_check = now
        if is_roblox_focused() is False:
            self._on_log("[!] Focus Guard: Roblox lost focus — pausing Auto Appraise.")
            self.pause_macro(state_text="Paused (Focus Lost)")
            return True
        return False

    def _click_at(self, x: int, y: int) -> None:
        m = self.host.mouse_ctrl
        # Small hover wiggle ensures Roblox UI buttons register clicks reliably
        m.position = (int(x), int(y))
        time.sleep(0.04)
        m.position = (int(x) + 2, int(y))
        time.sleep(0.025)
        m.position = (int(x), int(y))
        time.sleep(0.025)
        m.press(mouse.Button.left)
        time.sleep(0.06)
        m.release(mouse.Button.left)

    def _press_interact_e(self) -> None:
        kb = self.host.kb_ctrl
        kb.press("e")
        time.sleep(0.08)
        kb.release("e")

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

    def start_macro(self) -> None:
        self._cancel_start = False
        with self._lock:
            if self.host.running or self._cancel_start or self.host.stop_requested:
                return

            target = build_target_from_config()
            max_rolls = max(0, int(getattr(config, "APPRAISE_MAX_ROLLS", 100) or 0))
            max_budget = max(0, int(getattr(config, "APPRAISE_MAX_BUDGET", 0) or 0))
            has_target = bool(
                target.mutations
                or target.require_alpha
                or target.require_shiny
                or target.require_sparkling
                or target.size_mode != "Any"
                or target.min_weight_kg > 0.0
            )
            if not has_target and max_rolls == 0 and max_budget == 0:
                self._on_log(
                    "[!] Set a target filter OR set Max Rolls / Max Budget > 0 before starting Auto Appraise."
                )
                self._on_status("PAUSED", "#e0a030")
                self._on_state("Select Target")
                return

            mut_info = inspect_target_mutations(target.mutations)
            if mut_info.get("attribute_hint"):
                self._on_log(
                    f"[!] Note: {', '.join(mut_info['attribute_hint'])} is an Attribute — select its checkbox instead of Target mutations."
                )
            if mut_info["non_appraisable"]:
                self._on_log(
                    f"[!] Warning: {', '.join(mut_info['non_appraisable'])} usually cannot be obtained via standard Appraisal."
                )
            if mut_info["unknown"]:
                unk_txt = ", ".join(
                    f"{raw} (-> {sug}?)" if sug else raw for raw, sug in mut_info["unknown"]
                )
                self._on_log(
                    f"[!] Warning: Unknown mutation target(s): {unk_txt} — verify spelling against the preset list."
                )

            win = detect_roblox_window()
            self._roblox_window_present = win is not None
            if win is not None:
                config.update_screen_resolution(
                    width=win["width"],
                    height=win["height"],
                    window_x=win["x"],
                    window_y=win["y"],
                )

            self.rolls = 0
            self.spent_coins = 0
            self.currency = self._initial_currency()
            self.next_roll_cost = None
            self.last_summary = "--"
            self._last_toast_sig = ""
            self._last_label_outcome = None

            self._on_state("Warming up OCR...")
            self._on_log("[*] Initializing RapidOCR engine...")
            self.vision.warmup()
            if self._cancel_start or self.host.stop_requested:
                return

            # Seed pre-existing fading toast so Roll #1 never triggers on stale output
            if hasattr(self.vision, "read_toast_quick"):
                try:
                    seed_toast = self.vision.read_toast_quick()
                    if isinstance(seed_toast, dict) and seed_toast.get("signature"):
                        self._last_toast_sig = seed_toast["signature"]
                except Exception:
                    pass

            self.host.running = True
            self._last_focus_check = time.perf_counter()
            self._waiting_for_focus_until = 0.0
            self._on_status("RUNNING", "#10b981")

            if self._roblox_window_present and getattr(config, "FOCUS_GUARD_ENABLED", True):
                if is_roblox_focused() is False:
                    self._waiting_for_focus_until = time.perf_counter() + 5.0
                    self._on_state("Focus Roblox Window")
                    self._on_log("[*] Click the Roblox window within 5s to start Auto Appraise.")
                else:
                    self._on_state("Appraising")
            else:
                self._on_state("Appraising")

            targets_desc = []
            if target.mutations:
                targets_desc.append(f"Mutations=[{', '.join(target.mutations)}]")
            if target.require_alpha:
                targets_desc.append("Alpha")
            if target.require_shiny:
                targets_desc.append("Shiny")
            if target.require_sparkling:
                targets_desc.append("Sparkling")
            if target.size_mode != "Any":
                targets_desc.append(target.size_mode)
            if target.min_weight_kg > 0:
                targets_desc.append(f"Weight>={target.min_weight_kg:g}kg")
            if targets_desc:
                self._on_log(
                    f"[+] Auto Appraise RUNNING ({target.match_mode.upper()}): {', '.join(targets_desc)}."
                )
            else:
                caps = []
                if max_rolls > 0:
                    caps.append(f"Max Rolls={max_rolls:,}")
                if max_budget > 0:
                    caps.append(f"Max Budget={max_budget:,} {self.currency}")
                self._on_log(
                    f"[+] Auto Appraise RUNNING (No filter — stops at {', '.join(caps)})."
                )
            self._emit_progress("Running")

    def _park_cursor_safely(self) -> None:
        """Move mouse away from Appraiser dialog buttons so refocusing Roblox never triggers a roll."""
        try:
            wx = int(getattr(config, "WINDOW_X", 0))
            wy = int(getattr(config, "WINDOW_Y", 0))
            sw = int(getattr(config, "SCREEN_WIDTH", 1920))
            sh = int(getattr(config, "SCREEN_HEIGHT", 1080))
            self.host.mouse_ctrl.position = (wx + int(sw * 0.18), wy + int(sh * 0.50))
        except Exception:
            pass

    def pause_macro(self, state_text: str = "Idle / Paused", log_pause: bool = True) -> None:
        self._cancel_start = True
        self._start_requested = False
        self.host.running = False
        self._waiting_for_focus_until = 0.0
        self._park_cursor_safely()
        self._on_status("PAUSED", "#e0a030")
        self._on_state(state_text)
        self._wake_event.set()
        if log_pause:
            self._on_log(f"[||] Auto Appraise {state_text}.")

    def stop_macro(self) -> None:
        self._cancel_start = True
        self._start_requested = False
        self.host.running = False
        self.host.stop_requested = True
        self._wake_event.set()

    def _snapshot_from_toast(self, toast: dict) -> AppraisalSnapshot:
        return AppraisalSnapshot(
            item_name=toast.get("item_name", ""),
            mutation="" if toast.get("mutation_removed") else toast.get("mutation", ""),
            mutation_changed=bool(toast.get("mutation_changed")),
            mutation_removed=bool(toast.get("mutation_removed")),
            alpha=bool(toast.get("alpha")),
            shiny=bool(toast.get("shiny")),
            sparkling=bool(toast.get("sparkling")),
            size_tag=toast.get("size_tag", ""),
            weight_delta_dir=toast.get("weight_delta_dir", ""),
            weight_delta_kg=toast.get("weight_delta_kg"),
            spent_cost=toast.get("spent_cost"),
            currency=toast.get("currency", ""),
            toast_signature=toast.get("signature", ""),
            toast_stack_count=int(toast.get("stack_count", 1) or 1),
            raw_toast=list(toast.get("raw") or []),
        )

    def _pre_click_anti_overwrite_guard(self, target: AppraisalTarget) -> bool:
        """
        Fast toast check immediately before clicking Re-appraise.
        Returns True if a late-arriving toast matched the target and click was aborted.
        """
        if not hasattr(self.vision, "read_toast_quick"):
            return False
        try:
            toast = self.vision.read_toast_quick()
        except Exception:
            return False
        if not isinstance(toast, dict):
            return False
        sig = toast.get("signature", "")
        if not sig or sig == self._last_toast_sig or toast.get("mutation_removed"):
            if sig and sig != self._last_toast_sig:
                self._last_toast_sig = sig
            return False
        snap = self._snapshot_from_toast(toast)
        matched, reasons = evaluate_appraisal_target(snap, target)
        if not matched:
            self._last_toast_sig = sig
            return False
        self._last_toast_sig = sig
        self.last_summary = format_snapshot_summary(snap)
        self._emit_progress("Target Hit!")
        self._on_log(
            f"[!] Pre-click guard prevented overwrite! Late toast matched {', '.join(reasons)} -> {self.last_summary}"
        )
        self.pause_macro(state_text=f"Target Hit! ({', '.join(reasons)})", log_pause=False)
        return True

    def _wait_for_roll_outcome(
        self,
        expected_cost: Optional[int],
        prev_sig: str,
        target: Optional[AppraisalTarget] = None,
    ) -> Optional[AppraisalSnapshot]:
        """
        Wait for a fresh appraisal roll result AND allow late toast lines
        (like `Mutation Changed ↑ ...`) to finish sliding in before exiting.
        """
        settle = max(0.35, float(getattr(config, "APPRAISE_ROLL_DELAY", 0.65)))
        if not self._sleep_interruptible(settle, require_running=True):
            return None

        deadline = time.perf_counter() + 3.4
        best_snap: Optional[AppraisalSnapshot] = None
        seen_fresh_sig = ""
        last_sig_change_t = 0.0
        stable_polls = 0
        toast_quiet_sec = 0.55

        while time.perf_counter() < deadline:
            if not self.host.running or self.host.stop_requested:
                return None
            if self._check_focus_guard():
                return None

            snap = self.vision.read_outcome(include_coins=False)
            sig = snap.toast_signature
            is_fresh_toast = bool(sig) and (sig != prev_sig)
            if best_snap is None:
                best_snap = snap
            else:
                # Preserve clean overhead label tags seen earlier while dialog was still typing
                if snap.mutation:
                    best_snap.mutation = snap.mutation
                    best_snap.mutation_removed = False
                if snap.mutation_changed:
                    best_snap.mutation_changed = True
                if snap.mutation_removed and not snap.mutation:
                    best_snap.mutation_removed = True
                    best_snap.mutation = ""
                if snap.item_name:
                    best_snap.item_name = snap.item_name
                if snap.weight_kg is not None:
                    best_snap.weight_kg = snap.weight_kg
                if snap.weight_delta_kg is not None:
                    best_snap.weight_delta_kg = snap.weight_delta_kg
                    best_snap.weight_delta_dir = snap.weight_delta_dir
                if snap.spent_cost is not None:
                    best_snap.spent_cost = snap.spent_cost
                if getattr(snap, "currency", ""):
                    best_snap.currency = snap.currency
                if snap.alpha:
                    best_snap.alpha = True
                if snap.shiny:
                    best_snap.shiny = True
                if snap.sparkling:
                    best_snap.sparkling = True
                if snap.size_tag:
                    best_snap.size_tag = snap.size_tag
                if snap.raw_toast:
                    best_snap.raw_toast = snap.raw_toast
                if snap.raw_label:
                    best_snap.raw_label = snap.raw_label
                best_snap.toast_stack_count = max(
                    int(getattr(best_snap, "toast_stack_count", 1) or 1),
                    int(getattr(snap, "toast_stack_count", 1) or 1),
                )
                if sig:
                    best_snap.toast_signature = sig

            if is_fresh_toast:
                if sig != seen_fresh_sig:
                    seen_fresh_sig = sig
                    last_sig_change_t = time.perf_counter()
                    stable_polls = 0
                else:
                    stable_polls += 1

                # Safe to stop immediately once target is hit, provided we didn't only see an
                # unconfirmed inline mutation on item_name before `Mutation Removed` finishes sliding in.
                if target is not None and evaluate_appraisal_target(best_snap, target)[0]:
                    inline_only_mut = bool(best_snap.mutation) and not best_snap.mutation_changed
                    if not inline_only_mut or stable_polls >= 2:
                        break

                has_core_toast = bool(
                    best_snap.item_name
                    or best_snap.weight_delta_kg is not None
                )
                if has_core_toast and (
                    (time.perf_counter() - last_sig_change_t) >= toast_quiet_sec
                    or stable_polls >= 4
                ):
                    break

            elapsed_after_settle = time.perf_counter() - (deadline - 3.4)
            if elapsed_after_settle >= 1.8:
                dlg = self.vision.read_dialog()
                if dlg.kind == "REAPPRAISE":
                    if best_snap.spent_cost is None and expected_cost is not None:
                        best_snap.spent_cost = expected_cost
                    if sig:
                        break
                    self._sleep_interruptible(0.2, require_running=True)
                    snap2 = self.vision.read_outcome(include_coins=False)
                    if snap2.toast_signature:
                        return snap2
                    return best_snap

            self._sleep_interruptible(0.14, require_running=True)

        if best_snap and best_snap.spent_cost is None and expected_cost is not None:
            best_snap.spent_cost = expected_cost
        return best_snap

    def run_iteration(self) -> None:
        """Execute one step of the Auto Appraise state machine."""
        target = build_target_from_config()
        max_rolls = max(0, int(getattr(config, "APPRAISE_MAX_ROLLS", 100) or 0))
        max_budget = max(0, int(getattr(config, "APPRAISE_MAX_BUDGET", 0) or 0))

        if max_rolls > 0 and self.rolls >= max_rolls:
            self._on_log(f"[!] Max rolls reached ({self.rolls}/{max_rolls}). Stopping Auto Appraise.")
            self.pause_macro(state_text="Max Rolls Reached")
            return

        dlg = self.vision.read_dialog()
        if not self.host.running or self.host.stop_requested:
            return
        if getattr(dlg, "currency", ""):
            self._sync_currency(dlg.currency)

        if dlg.kind == "NONE":
            self._on_state("Opening Dialog (E)")
            self._press_interact_e()
            if not self._sleep_interruptible(0.95, require_running=True):
                return
            dlg = self.vision.read_dialog()
            # Wait briefly if NPC is still typing the greeting
            wait_end = time.perf_counter() + 2.2
            while dlg.kind in ("NONE", "TYPING") and time.perf_counter() < wait_end:
                if not self._sleep_interruptible(0.25, require_running=True):
                    return
                dlg = self.vision.read_dialog()
            if dlg.kind in ("NONE", "TYPING"):
                self._on_log("[!] Appraiser dialog not detected. Stand near Appraiser (`[E] Talk`) while holding your fish.")
                self.pause_macro(state_text="Dialog Not Found")
                return
            if getattr(dlg, "currency", ""):
                self._sync_currency(dlg.currency)

        if dlg.kind == "TYPING":
            self._on_state("Waiting Dialog...")
            self._sleep_interruptible(0.25, require_running=True)
            return

        if dlg.kind == "INITIAL_PROMPT":
            self._on_state("Selecting Appraise")
            self._click_at(dlg.click_x, dlg.click_y)
            wait_end = time.perf_counter() + 3.0
            while time.perf_counter() < wait_end:
                if not self._sleep_interruptible(0.25, require_running=True):
                    return
                dlg = self.vision.read_dialog()
                if getattr(dlg, "currency", ""):
                    self._sync_currency(dlg.currency)
                if dlg.kind in ("CONFIRM_YES", "REAPPRAISE"):
                    break
            if dlg.kind != "CONFIRM_YES" and dlg.kind != "REAPPRAISE":
                return

        if dlg.kind == "CONFIRM_YES":
            if getattr(dlg, "currency", ""):
                self._sync_currency(dlg.currency)
            if dlg.next_cost is not None:
                self.next_roll_cost = dlg.next_cost
            if max_budget > 0 and dlg.next_cost is not None:
                if (self.spent_coins + dlg.next_cost) > max_budget:
                    self._on_log(
                        f"[!] Budget cap reached (spent {self.spent_coins:,} {self.currency}, next roll {dlg.next_cost:,} {self.currency} > cap {max_budget:,} {self.currency})."
                    )
                    self.pause_macro(state_text="Budget Reached")
                    return
            self._on_state("Confirming Yes")
            pre_sig = self._last_toast_sig
            self._click_at(dlg.click_x, dlg.click_y)
            snap = self._wait_for_roll_outcome(expected_cost=dlg.next_cost, prev_sig=pre_sig, target=target)
            if snap is None or not self.host.running:
                return
            if not snap.toast_signature and snap.spent_cost is None:
                # Confirm click may have missed; verify dialog moved to REAPPRAISE before counting a roll
                post_dlg = self.vision.read_dialog()
                if post_dlg.kind != "REAPPRAISE":
                    self._on_log("[*] Confirmation click did not register yet — retrying...")
                    return
            self._record_and_evaluate(snap, target)
            return

        if dlg.kind == "REAPPRAISE":
            if getattr(dlg, "currency", ""):
                self._sync_currency(dlg.currency)
            if dlg.next_cost is not None:
                self.next_roll_cost = dlg.next_cost
            if self._pre_click_anti_overwrite_guard(target):
                return
            if max_budget > 0 and self.next_roll_cost is not None:
                if (self.spent_coins + self.next_roll_cost) > max_budget:
                    self._on_log(
                        f"[!] Budget cap reached (spent {self.spent_coins:,} {self.currency}, next roll {self.next_roll_cost:,} {self.currency} > cap {max_budget:,} {self.currency})."
                    )
                    self.pause_macro(state_text="Budget Reached")
                    return

            self._on_state(f"Rolling #{self.rolls + 1}")
            pre_sig = self._last_toast_sig
            self._click_at(dlg.click_x, dlg.click_y)
            snap = self._wait_for_roll_outcome(expected_cost=self.next_roll_cost, prev_sig=pre_sig, target=target)
            if snap is None or not self.host.running:
                return
            if not snap.toast_signature and snap.spent_cost is None and not snap.item_name:
                self._on_log("[*] Roll toast not observed — retrying click without counting roll...")
                return
            self._record_and_evaluate(snap, target)
            return

    def _record_and_evaluate(self, snap: AppraisalSnapshot, target: AppraisalTarget) -> None:
        self.rolls += 1
        snap_cur = getattr(snap, "currency", "")
        if snap_cur:
            self._sync_currency(snap_cur)
        cur = self.currency if str(getattr(config, "APPRAISE_NPC_MODE", "auto")).lower() != "auto" else (snap_cur or self.currency)
        if snap.spent_cost is not None and snap.spent_cost > 0:
            self.spent_coins += snap.spent_cost
        if snap.toast_signature:
            self._last_toast_sig = snap.toast_signature

        # Read next-roll cost if dialog already shows it, else wait briefly for re-appraise prompt
        self.last_summary = format_snapshot_summary(snap)
        cost_str = f"-{snap.spent_cost:,} {cur}" if snap.spent_cost else "-"
        stack_n = int(getattr(snap, "toast_stack_count", 1) or 1)
        stack_note = f" [stack x{stack_n}]" if stack_n >= 2 else ""
        matched, reasons = evaluate_appraisal_target(snap, target)

        self.next_roll_cost = None if matched else self.next_roll_cost
        self._emit_progress("Target Hit!" if matched else "Rolling")
        self._on_log(f"[#{self.rolls}] {self.last_summary}{stack_note} ({cost_str}, total: {self.spent_coins:,} {cur})")

        if matched:
            self._on_log(f"[+] TARGET HIT on Roll #{self.rolls}! Matched: {', '.join(reasons)} -> {self.last_summary}")
            if stack_n >= 2:
                self._on_log(f"[!] Note: Toast stacked (x{stack_n}) — verify fish label in-game.")
            self.pause_macro(state_text=f"Target Hit! ({', '.join(reasons)})", log_pause=False)
            return

        # Cooldown wait until the re-appraise option returns cleanly (handles both Gamepass & non-Gamepass cooldowns)
        wait_end = time.perf_counter() + 2.8
        while time.perf_counter() < wait_end:
            if not self.host.running or self.host.stop_requested:
                return
            if self._check_focus_guard():
                return
            dlg = self.vision.read_dialog()
            if dlg.kind == "REAPPRAISE":
                if dlg.next_cost is not None:
                    self.next_roll_cost = dlg.next_cost
                    self._emit_progress("Ready")
                return
            self._sleep_interruptible(0.18, require_running=True)

    def run_loop(self) -> None:
        while not self.host.stop_requested:
            if not self.host.running:
                if getattr(self.host, "app_mode", "fishing") != "appraise":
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
                    self._on_state("Appraising")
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

            if self._roblox_window_present and detect_roblox_window() is None:
                self._on_log("[!] Safety Pause: Roblox window disappeared.")
                self.pause_macro(state_text="Paused (Window Closed)")
                continue

            self.run_iteration()

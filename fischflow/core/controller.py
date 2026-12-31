"""
FischFlow PD Controller Module for smooth, low-latency minigame bar actuation.
Supports standard rods, Tryhard Rod, Astraeus Serenade,
Bellona's Waraxe (dual-click), Black Fairy (ability key), and themed special rods.
"""

import math
import time
from fischflow.core import config
from pynput.mouse import Button, Controller as MouseController
from pynput.keyboard import Key, KeyCode
from fischflow.platform import _X11FastInput, get_fast_input
from fischflow.core.rods import get_stopping_multiplier


FAIRY_KEY_PRESETS = (
    "Shift",
    "Space",
    "Ctrl",
    "Alt",
    "Tab",
    "E",
    "Q",
    "F",
    "R",
    "C",
    "V",
    "X",
    "Z",
)

# Canonical name -> (pynput Key attr, fallback Key attr, UI display label, aliases)
_FAIRY_KEY_SPECS = (
    ("shift", "shift", "shift_l", "Shift", ("shift", "lshift", "left shift", "shift_l", "shift l", "shiftl")),
    ("shift_r", "shift_r", "shift", "Right Shift", ("shift_r", "rshift", "right shift", "shift r", "shiftr")),
    ("space", "space", "space", "Space", ("space", "spacebar")),
    ("ctrl", "ctrl", "ctrl_l", "Ctrl", ("ctrl", "control", "lctrl", "left ctrl", "left control", "ctrl_l", "control_l", "ctrl l")),
    ("ctrl_r", "ctrl_r", "ctrl", "Right Ctrl", ("ctrl_r", "rctrl", "right ctrl", "right control", "control_r", "ctrl r")),
    ("alt", "alt", "alt_l", "Alt", ("alt", "lalt", "left alt", "alt_l", "alt l")),
    ("alt_r", "alt_r", "alt_gr", "Right Alt", ("alt_r", "ralt", "right alt", "alt_gr", "altgr", "alt r")),
    ("tab", "tab", "tab", "Tab", ("tab",)),
    ("enter", "enter", "enter", "Enter", ("enter", "return")),
    ("caps_lock", "caps_lock", "caps_lock", "Caps Lock", ("caps_lock", "capslock", "caps lock", "caps")),
    ("backspace", "backspace", "backspace", "Backspace", ("backspace",)),
    ("up", "up", "up", "Up", ("up", "arrow up")),
    ("down", "down", "down", "Down", ("down", "arrow down")),
    ("left", "left", "left", "Left", ("left", "arrow left")),
    ("right", "right", "right", "Right", ("right", "arrow right")),
    ("home", "home", "home", "Home", ("home",)),
    ("end", "end", "end", "End", ("end",)),
    ("page_up", "page_up", "page_up", "Page Up", ("page_up", "pageup", "page up", "pgup")),
    ("page_down", "page_down", "page_down", "Page Down", ("page_down", "pagedown", "page down", "pgdn")),
    ("insert", "insert", "insert", "Insert", ("insert", "ins")),
    ("delete", "delete", "delete", "Delete", ("delete", "del")),
    *((f"f{n}", f"f{n}", f"f{n}", f"F{n}", (f"f{n}",)) for n in range(1, 13)),
)

_FAIRY_ALIAS_MAP = {}
_FAIRY_ENUM_MAP = {}
for _canon, _attr, _fb_attr, _label, _aliases in _FAIRY_KEY_SPECS:
    _key_obj = getattr(Key, _attr, getattr(Key, _fb_attr, Key.shift))
    _entry = (_key_obj, _canon, _label)
    for _al in _aliases:
        _FAIRY_ALIAS_MAP[_al] = _entry
    _FAIRY_ENUM_MAP[_key_obj] = _entry
    if _fb_attr != _attr and hasattr(Key, _fb_attr):
        _FAIRY_ENUM_MAP[getattr(Key, _fb_attr)] = _entry


def parse_fairy_key(key):
    """
    Parse a Black Fairy ability key specification into
    `(pynput_key, canonical_name, display_label)`, or return None if invalid.
    Supports special keys (Shift, Space, Ctrl, Alt, Tab, F1..F12, arrows, etc.)
    and single-character keys (e.g. 'e', 'q', 'f', '1').
    """
    if key is None:
        return None
    if isinstance(key, Key):
        if key in _FAIRY_ENUM_MAP:
            return _FAIRY_ENUM_MAP[key]
        name = getattr(key, "name", str(key).replace("Key.", "")).lower()
        return (key, name, name.replace("_", " ").title())
    if isinstance(key, KeyCode):
        ch = getattr(key, "char", None)
        if isinstance(ch, str) and len(ch) == 1 and not ch.isspace():
            c = ch.lower()
            return (c, c, c.upper())
        return None

    raw = str(key)
    if raw == " ":
        return _FAIRY_ALIAS_MAP["space"]
    cleaned = raw.strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low.startswith("key."):
        low = low[4:]
    if low in _FAIRY_ALIAS_MAP:
        return _FAIRY_ALIAS_MAP[low]
    if len(cleaned) == 1 and cleaned.isprintable() and not cleaned.isspace():
        c = cleaned.lower()
        return (c, c, c.upper())
    return None


def normalize_fairy_key(key, default="shift") -> str:
    """Return canonical lowercase Black Fairy ability key name (fallback `default`)."""
    parsed = parse_fairy_key(key)
    return parsed[1] if parsed is not None else default


def format_fairy_key(key, default="Shift") -> str:
    """Return human-readable display label for a Black Fairy ability key."""
    parsed = parse_fairy_key(key)
    return parsed[2] if parsed is not None else default


def normalize_hotkey(key, default="F5") -> str:
    """Normalize a global hotkey specification into a clean display label (fallback `default`)."""
    parsed = parse_fairy_key(key)
    if parsed is None:
        return default
    label = parsed[2]
    return label.upper() if len(label) == 1 else label


def key_matches_binding(pressed_key, binding_spec) -> bool:
    """Return True if a pynput `pressed_key` event matches `binding_spec`."""
    parsed = parse_fairy_key(binding_spec)
    if parsed is None or pressed_key is None:
        return False
    expected, canon, _ = parsed

    if isinstance(expected, Key):
        if pressed_key == expected:
            return True
        if canon in ("shift", "ctrl", "alt"):
            alt_attr = {"shift": ("shift_l", "shift_r"), "ctrl": ("ctrl_l", "ctrl_r"), "alt": ("alt_l", "alt_r")}[canon]
            return any(pressed_key == getattr(Key, a, None) for a in alt_attr)
        return False

    if isinstance(expected, str):
        ch = getattr(pressed_key, "char", None)
        if isinstance(ch, str) and ch.lower() == expected.lower():
            return True
        vk = getattr(pressed_key, "vk", None)
        if isinstance(vk, int) and len(expected) == 1 and expected.isalnum():
            if vk == ord(expected.upper()):
                return True
        return False

    return pressed_key == expected


def release_all_inputs(
    reel_ctrl=None,
    bellona_ctrl=None,
    fairy_ctrl=None,
    lullaby_ctrl=None,
    mouse_ctrl=None,
    kb_ctrl=None,
):
    """Anti-stuck safety helper: release all mouse buttons and active ability keys."""
    if reel_ctrl is not None:
        try:
            reel_ctrl.release()
        except Exception:
            pass
    if bellona_ctrl is not None:
        try:
            bellona_ctrl.release()
        except Exception:
            pass
    if fairy_ctrl is not None:
        try:
            fairy_ctrl.release()
        except Exception:
            pass
    if lullaby_ctrl is not None:
        try:
            lullaby_ctrl.release()
        except Exception:
            pass
    if mouse_ctrl is not None:
        for btn in (Button.left, Button.right):
            try:
                mouse_ctrl.release(btn)
            except Exception:
                pass
    if kb_ctrl is not None:
        keys_to_release = [Key.enter, Key.shift, Key.space]
        parsed_cfg = parse_fairy_key(getattr(config, "FAIRY_KEY", "shift"))
        if parsed_cfg is not None and parsed_cfg[0] not in keys_to_release:
            keys_to_release.append(parsed_cfg[0])
        for k in keys_to_release:
            try:
                kb_ctrl.release(k)
            except Exception:
                pass


def ensure_safe_cast_cursor(mouse_ctrl):
    """
    Move cursor to safe cast coordinates only if it is outside the playfield safe zone.
    Avoids unnecessary pointer warps when ShiftLock is active.
    """
    if mouse_ctrl is None:
        return False
    wx = int(getattr(config, 'WINDOW_X', 0))
    wy = int(getattr(config, 'WINDOW_Y', 0))
    w = max(200, int(getattr(config, 'SCREEN_WIDTH', 1920)))
    h = max(200, int(getattr(config, 'SCREEN_HEIGHT', 1080)))
    safe_l = wx + int(w * 0.15)
    safe_r = wx + int(w * 0.85)
    safe_t = wy + int(h * 0.12)
    safe_b = wy + int(h * 0.80)
    try:
        pos = mouse_ctrl.position
        if isinstance(pos, (tuple, list)) and len(pos) >= 2:
            cx, cy = float(pos[0]), float(pos[1])
            if safe_l <= cx <= safe_r and safe_t <= cy <= safe_b:
                return False
    except Exception:
        pass
    mouse_ctrl.position = (config.CAST_POS_X, config.CAST_POS_Y)
    return True


class _FastMouseAdapter:
    def __init__(self):
        self._fast = get_fast_input()
        self._fallback = None

    def press(self, button):
        self._fast.press_mouse(button)

    def release(self, button):
        self._fast.release_mouse(button)

    def click(self, button, count=1):
        for _ in range(count):
            self._fast.press_mouse(button)
            self._fast.release_mouse(button)

    @property
    def position(self):
        if self._fallback is None:
            self._fallback = MouseController()
        return self._fallback.position

    @position.setter
    def position(self, val):
        if self._fallback is None:
            self._fallback = MouseController()
        self._fallback.position = val

    def scroll(self, dx, dy):
        if self._fallback is None:
            self._fallback = MouseController()
        self._fallback.scroll(dx, dy)


class _FastKeyboardAdapter:
    def __init__(self):
        self._fast = get_fast_input()

    def press(self, key):
        self._fast.press_key(key)

    def release(self, key):
        self._fast.release_key(key)


def _median3_sample(hist, val, reset_on_jump=False, max_jump=16.0):
    """Return a 3-sample median value for jitter-resistant velocity differentiation."""
    if hist and reset_on_jump and abs(float(val) - float(hist[-1])) > max_jump:
        hist.clear()
    hist.append(float(val))
    if len(hist) > 3:
        del hist[:-3]
    if len(hist) < 3:
        return float(val)
    a, b, c = hist[0], hist[1], hist[2]
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return b


class ReelController:
    def __init__(self, mouse_controller=None):
        self.mouse = mouse_controller if mouse_controller is not None else _FastMouseAdapter()
        self.is_holding = False
        self.prev_bar_x = -1
        self.prev_fish_x = -1
        self.prev_time = time.perf_counter()
        self.last_bar_move_t = self.prev_time
        self.last_fish_move_t = self.prev_time
        self.bar_vel = 0.0
        self.fish_vel = 0.0
        self.ctr_acc = 0.5
        self.ctr_bias = 0.0
        self._in_ctr = False
        self._hold_sent_at = 0.0
        self._last_forced_rel_t = 0.0
        self._last_toggle_t = 0.0
        self._last_pwm_t = 0.0
        self._prev_is_note = False
        self._saw_motion = False
        self._spawn_bar_x = None
        self._spawn_fish_x = None
        self._start_t = self.prev_time
        self._bar_hist = []
        self._fish_hist = []
        self._vel_bar_x = -1.0
        self._vel_fish_x = -1.0
        self._last_raw_bar_x = -1
        self._last_raw_fish_x = -1
        self._prev_bar_vel = 0.0
        self._cmd_hist = [(self.prev_time, False)]

    def reset(self):
        """Reset controller state when a new minigame begins."""
        self.release(force=True)
        self.prev_bar_x = -1
        self.prev_fish_x = -1
        self.prev_time = time.perf_counter()
        self.last_bar_move_t = self.prev_time
        self.last_fish_move_t = self.prev_time
        self.bar_vel = 0.0
        self.fish_vel = 0.0
        self.ctr_acc = 0.5
        self.ctr_bias = 0.0
        self._in_ctr = False
        self._hold_sent_at = 0.0
        self._last_forced_rel_t = 0.0
        self._last_toggle_t = 0.0
        self._last_pwm_t = 0.0
        self._prev_is_note = False
        self._saw_motion = False
        self._spawn_bar_x = None
        self._spawn_fish_x = None
        self._start_t = self.prev_time
        self._bar_hist.clear()
        self._fish_hist.clear()
        self._vel_bar_x = -1.0
        self._vel_fish_x = -1.0
        self._last_raw_bar_x = -1
        self._last_raw_fish_x = -1
        self._prev_bar_vel = 0.0
        self._cmd_hist = [(self.prev_time, False)]

    def hold(self, allow_resend=True):
        now = time.perf_counter()
        if not self.is_holding:
            self.mouse.press(Button.left)
            self.is_holding = True
            self._hold_sent_at = now
            self._last_toggle_t = now
            self._cmd_hist.append((now, True))
            if len(self._cmd_hist) > 64:
                del self._cmd_hist[:-64]
        elif allow_resend and (now - self._hold_sent_at) >= 0.40:
            # Periodic hold resend (400ms) so X11/Sober/Windows never drops hold state
            self.mouse.press(Button.left)
            self._hold_sent_at = now

    def release(self, force=False):
        if self.is_holding or force:
            self.mouse.release(Button.left)
            now = time.perf_counter()
            if self.is_holding:
                self._cmd_hist.append((now, False))
                if len(self._cmd_hist) > 64:
                    del self._cmd_hist[:-64]
            self.is_holding = False
            self._last_toggle_t = now

    def update(self, bar_center, fish_x, frame_width, bar_left=-1, bar_right=-1, special_rod=None, inverted=False, is_note=False):
        """
        Compute PD + center-lock PWM steering correction and actuate mouse hold/release.
        Supports standard rods, Tryhard Rod, Astraeus Serenade, Dreambreaker,
        and all themed special rods.
        """
        if special_rod is None:
            special_rod = getattr(config, 'SPECIAL_ROD', 'None')

        now = time.perf_counter()
        raw_dt = now - self.prev_time
        dt = max(0.004, min(0.25, raw_dt))
        res_scale = max(0.5, float(frame_width) / 762.0)
        self._prev_bar_vel = self.bar_vel

        # 1. Compute bar & target velocities with a 3-sample median (suppresses ±1-5px jitter spikes)
        #    and an EMA filter immune to 60Hz duplicate frames. Keep raw bar_center/fish_x for pos_error.
        max_hist_jump = max(16.0 * res_scale, float(frame_width) * 0.025)
        if raw_dt > 0.25:
            # Long gap between detections: reset velocities & median buffers to avoid stale derivatives
            self.bar_vel = 0.0
            self.fish_vel = 0.0
            self.last_bar_move_t = now
            self.last_fish_move_t = now
            self._bar_hist.clear()
            self._fish_hist.clear()
            self._bar_hist.append(float(bar_center))
            self._fish_hist.append(float(fish_x))
            self._vel_bar_x = float(bar_center)
            self._vel_fish_x = float(fish_x)
        elif self.prev_bar_x >= 0 and self.prev_fish_x >= 0:
            # Resync median buffers if prev_bar_x / prev_fish_x were externally reassigned
            if self.prev_bar_x != self._last_raw_bar_x:
                self._bar_hist.clear()
                self._bar_hist.append(float(self.prev_bar_x))
                self._vel_bar_x = float(self.prev_bar_x)
            if self.prev_fish_x != self._last_raw_fish_x:
                self._fish_hist.clear()
                self._fish_hist.append(float(self.prev_fish_x))
                self._vel_fish_x = float(self.prev_fish_x)

            max_vel = max(1000.0, float(frame_width) * 4.0)
            alpha_cfg = getattr(config, 'VELOCITY_SMOOTHING', 0.45)
            tau = max(0.012, (1.0 - min(0.95, alpha_cfg)) * 0.045)

            bar_m = _median3_sample(self._bar_hist, bar_center, reset_on_jump=True, max_jump=max_hist_jump)
            ref_bx = self._vel_bar_x if self._vel_bar_x >= 0.0 else float(self.prev_bar_x)
            # Bar velocity: measure interval since the last pixel change so duplicate 60Hz frames do not double derivatives
            if bar_m != ref_bx:
                ref_bt = min(self.prev_time, self.last_bar_move_t) if self.last_bar_move_t > 0 else self.prev_time
                dt_b = max(0.004, min(0.25, now - ref_bt))
                raw_bar_vel = max(-max_vel, min(max_vel, (bar_m - ref_bx) / dt_b))
                if raw_bar_vel * self.bar_vel < 0:
                    self.bar_vel = 0.0
                ab = max(0.10, min(0.85, 1.0 - math.exp(-dt_b / tau)))
                self.bar_vel = (ab * raw_bar_vel) + ((1.0 - ab) * self.bar_vel)
                self.last_bar_move_t = now
                self._vel_bar_x = bar_m
            elif (now - self.last_bar_move_t) >= 0.028:
                ab = max(0.10, min(0.85, 1.0 - math.exp(-dt / tau)))
                self.bar_vel = (1.0 - ab) * self.bar_vel

            if (bar_left >= 0 and bar_left <= 2 and self.bar_vel < 0) or (
                bar_right >= 0 and bar_right >= frame_width - 3 and self.bar_vel > 0
            ):
                # Bar reached physical track edge: zero wall-ward velocity to avoid holding and bouncing hard
                self.bar_vel = 0.0

            is_note_now = bool(is_note)
            note_switched = is_note_now != getattr(self, "_prev_is_note", False)
            target_jumped = abs(fish_x - self.prev_fish_x) > max(65.0 * res_scale, float(frame_width) * 0.085)
            if note_switched or (is_note_now and target_jumped):
                # Do not treat a discrete fish<->note target switch as physical velocity!
                self.fish_vel = 0.0
                self.last_fish_move_t = now
                self._fish_hist.clear()
                self._fish_hist.append(float(fish_x))
                self._vel_fish_x = float(fish_x)
            else:
                fish_m = _median3_sample(self._fish_hist, fish_x, reset_on_jump=True, max_jump=max_hist_jump)
                ref_fx = self._vel_fish_x if self._vel_fish_x >= 0.0 else float(self.prev_fish_x)
                if fish_m != ref_fx:
                    ref_ft = min(self.prev_time, self.last_fish_move_t) if self.last_fish_move_t > 0 else self.prev_time
                    dt_f = max(0.004, min(0.25, now - ref_ft))
                    raw_fish_vel = max(-max_vel, min(max_vel, (fish_m - ref_fx) / dt_f))
                    if raw_fish_vel * self.fish_vel < 0:
                        self.fish_vel = 0.0
                    af = max(0.10, min(0.85, 1.0 - math.exp(-dt_f / tau)))
                    self.fish_vel = (af * raw_fish_vel) + ((1.0 - af) * self.fish_vel)
                    self.last_fish_move_t = now
                    self._vel_fish_x = fish_m
                elif (now - self.last_fish_move_t) >= 0.028:
                    af = max(0.10, min(0.85, 1.0 - math.exp(-dt / tau)))
                    self.fish_vel = (1.0 - af) * self.fish_vel
        else:
            self.last_bar_move_t = now
            self.last_fish_move_t = now
            self._bar_hist.clear()
            self._fish_hist.clear()
            self._bar_hist.append(float(bar_center))
            self._fish_hist.append(float(fish_x))
            self._vel_bar_x = float(bar_center)
            self._vel_fish_x = float(fish_x)

        self._prev_is_note = bool(is_note)
        self.prev_bar_x = bar_center
        self.prev_fish_x = fish_x
        self._last_raw_bar_x = bar_center
        self._last_raw_fish_x = fish_x
        self.prev_time = now

        rod_l = str(special_rod or "").lower()
        is_requiem = ("requiem" in rod_l)
        req_min_gap = max(0.145, float(getattr(config, "REQUIEM_ACTION_DELAY_MS", 180)) / 1000.0) if is_requiem else 0.0

        def _safe_set_hold(want_hold):
            if want_hold == self.is_holding:
                if want_hold:
                    self.hold(allow_resend=True)
                return
            if is_requiem and self._last_toggle_t > 0.0 and (now - self._last_toggle_t) < req_min_gap:
                # Enforce minimum press/release cadence so Requiem never snaps the reel
                return
            if want_hold:
                self.hold()
            else:
                self.release()

        def _actuate_right():
            _safe_set_hold(not inverted)

        def _actuate_left():
            _safe_set_hold(bool(inverted))

        # Physical bar reach boundaries (MinReach & MaxReach)
        run_width = (bar_right - bar_left + 1) if (bar_left >= 0 and bar_right >= bar_left) else 60
        if bar_left >= 0 and bar_right >= bar_left:
            half_w = run_width / 2.0
            trk_l = 0
            trk_r = frame_width
            min_reach = trk_l + half_w
            max_reach = trk_r - half_w
            if min_reach < max_reach:
                if fish_x < min_reach:
                    _actuate_left()
                    return
                elif fish_x > max_reach:
                    _actuate_right()
                    return

        # 2. Compute Position Error & Relative Velocity (with lightweight Smith state predictor
        #    for in-flight press/release commands across Sober/Windows pipeline latency).
        pos_error_raw = bar_center - fish_x
        if self._spawn_bar_x is None:
            self._spawn_bar_x = bar_center
            self._spawn_fish_x = fish_x
        if (not self._saw_motion) and (
            bool(is_note)
            or abs(pos_error_raw) >= 3
            or abs(bar_center - self._spawn_bar_x) >= 3
            or abs(fish_x - self._spawn_fish_x) >= 3
            or (is_requiem and (now - self._start_t) >= req_min_gap)
        ):
            self._saw_motion = True

        smith_lead_s = float(getattr(config, "SMITH_LEAD_S", 0.090))
        bc_ctrl = float(bar_center)
        bv_ctrl = float(self.bar_vel)
        fx_ctrl = float(fish_x)
        if (
            smith_lead_s > 0.0
            and self._saw_motion
            and (not is_requiem)
            and bar_left >= 0
            and bar_right >= bar_left
            and len(self._cmd_hist) >= 3
            and (now - self._start_t) >= 0.15
        ):
            a_r = 980.0 * res_scale
            a_l = 980.0 * res_scale
            t_start = max(self._start_t, now - smith_lead_s)
            cur_h = False
            for ct, cs in self._cmd_hist:
                if ct <= t_start:
                    cur_h = cs
                else:
                    break
            sim_p = bc_ctrl
            sim_v = bv_ctrl
            ct_cur = t_start
            half_w_pred = run_width / 2.0
            for ct, cs in self._cmd_hist:
                if ct <= t_start:
                    continue
                if ct >= now:
                    break
                seg = ct - ct_cur
                eff_h = (not cur_h) if inverted else cur_h
                acc_p = a_r if eff_h else -a_l
                sim_p += sim_v * seg + 0.5 * acc_p * seg * seg
                sim_v += acc_p * seg
                if sim_p < half_w_pred:
                    sim_p, sim_v = half_w_pred, max(0.0, sim_v)
                elif sim_p > frame_width - half_w_pred:
                    sim_p, sim_v = frame_width - half_w_pred, min(0.0, sim_v)
                ct_cur = ct
                cur_h = cs
            seg = now - ct_cur
            eff_h = (not cur_h) if inverted else cur_h
            acc_p = a_r if eff_h else -a_l
            sim_p += sim_v * seg + 0.5 * acc_p * seg * seg
            sim_v += acc_p * seg
            if sim_p < half_w_pred:
                sim_p, sim_v = half_w_pred, max(0.0, sim_v)
            elif sim_p > frame_width - half_w_pred:
                sim_p, sim_v = frame_width - half_w_pred, min(0.0, sim_v)
            bc_ctrl = sim_p
            bv_ctrl = sim_v
            if not is_note:
                fx_ctrl = max(0.0, min(float(frame_width), fx_ctrl + self.fish_vel * (smith_lead_s * 0.5)))

        pos_error = bc_ctrl - fx_ctrl
        rel_vel = bv_ctrl - self.fish_vel

        # 3. Stopping Distance (inertia prediction via central Rod Registry, scaled to track width)
        stop_mult = get_stopping_multiplier(special_rod)
        if is_note and ("halibut" not in rod_l and "harpoon" not in rod_l):
            stop_mult = min(stop_mult, 1.85)
        stop_scale = getattr(config, 'STOPPING_DISTANCE_SCALE', 0.06)
        stop_dist = max(abs(rel_vel) * (stop_mult * stop_scale), (rel_vel * rel_vel) / (1400.0 * res_scale))

        # 4. Center-Lock PWM + Integral Bias (locks fish near bar center)
        # Lock the fish at the bar center using rapid click pulses around the ~0.463 equilibrium duty.
        screen_w = max(640.0, float(getattr(config, 'SCREEN_WIDTH', 1920)))
        ctr_rs = 2560.0 / screen_w
        ctr_zone_e = max(min(48.0 / ctr_rs, run_width * 0.42), 20.0 / ctr_rs)
        if is_requiem and getattr(config, "REQUIEM_RHYTHM_TAP", True):
            ctr_zone_e = max(ctr_zone_e, min(run_width * 0.24, 90.0 / ctr_rs))
        ctr_zone_v = 210.0 / ctr_rs
        if (bar_left >= 0 and bar_right >= bar_left
                and abs(pos_error) <= ctr_zone_e and abs(rel_vel) <= ctr_zone_v):
            # Stay released during stationary opening lock so we do not spam LMB pulses
            # before the bar/fish actually unlock and start moving.
            if not self._saw_motion:
                self._in_ctr = False
                self.release()
                return
            if not self._in_ctr:
                self.ctr_acc = 0.5
                self._in_ctr = True
                self._last_pwm_t = 0.0
            narrow_boost = max(1.0, min(2.4, 80.0 / max(12.0, float(run_width))))
            ctr_kp = 0.0155 * ctr_rs * narrow_boost
            ctr_kd = 0.0100 * ctr_rs * (1.0 + 0.45 * (narrow_boost - 1.0))
            if 0.0 < raw_dt < 0.1:
                self.ctr_bias = max(-0.10, min(0.10, self.ctr_bias - (0.16 * ctr_kp * pos_error * raw_dt)))

            if is_requiem and getattr(config, "REQUIEM_RHYTHM_TAP", True):
                # Cooldown-safe asymmetric rhythm taps: keeps every press & release >= req_min_gap
                # while biasing hold/release durations to keep fish centered and farm +5%/+2% boosts.
                duty = max(0.18, min(0.82, 0.463 + self.ctr_bias - (ctr_kp * pos_error) - (ctr_kd * rel_vel)))
                target_duty = (1.0 - duty) if inverted else duty
                if self._last_toggle_t <= 0.0:
                    if target_duty >= 0.45:
                        _safe_set_hold(True)
                    else:
                        self._last_toggle_t = now
                    return
                if target_duty >= 0.5:
                    req_hold_s = req_min_gap * min(2.4, target_duty / max(0.16, 1.0 - target_duty))
                    req_rel_s = req_min_gap
                else:
                    req_hold_s = req_min_gap
                    req_rel_s = req_min_gap * min(2.4, (1.0 - target_duty) / max(0.16, target_duty))
                elapsed = now - self._last_toggle_t
                if self.is_holding and elapsed >= req_hold_s:
                    _safe_set_hold(False)
                elif (not self.is_holding) and elapsed >= req_rel_s:
                    _safe_set_hold(True)
                return

            # On >100Hz loops: pace PWM updates to at least 17ms (>1 60Hz Sober frame)
            # so press & release never occur back-to-back within the same SDL/Roblox frame.
            if 0.001 <= raw_dt <= 0.1 and self._last_pwm_t > 0.0 and (now - self._last_pwm_t) < 0.017:
                return
            self._last_pwm_t = now
            duty = max(0.0, min(1.0, 0.463 + self.ctr_bias - (ctr_kp * pos_error) - (ctr_kd * rel_vel)))
            self.ctr_acc += duty
            if self.ctr_acc >= 1.0:
                self.ctr_acc -= 1.0
                _actuate_right()
            else:
                _actuate_left()
            return
        self._in_ctr = False

        # Bidirectional OS input desync recovery (works on both Windows SendInput and X11/Sober):
        # 1) Dropped press: holding >= desync_wait yet bar keeps accelerating away (not decelerating).
        # 2) Dropped release (stuck-hold): logically released yet bar keeps speeding right past target.
        if "tryhard" in rod_l:
            desync_wait = 0.75
        elif "duskwire" in rod_l or is_requiem:
            desync_wait = 0.45
        else:
            desync_wait = 0.22
        desync_err = 20.0 * res_scale
        desync_vel_l = 240.0 * res_scale
        desync_vel_r = 200.0 * res_scale
        decel_eps = 15.0 * res_scale
        not_decelerating_press = (
            (self.bar_vel >= self._prev_bar_vel - decel_eps)
            if inverted
            else (self.bar_vel <= self._prev_bar_vel + decel_eps)
        )
        stuck_wrong_dir = (
            (bar_right < frame_width - 5 and pos_error_raw > desync_err and self.bar_vel >= desync_vel_l)
            if inverted
            else (bar_left > 4 and pos_error_raw < -desync_err and self.bar_vel <= -desync_vel_l)
        )
        if (
            self.is_holding
            and (now - self._hold_sent_at) >= desync_wait
            and stuck_wrong_dir
            and not_decelerating_press
        ):
            _safe_set_hold(False)
            return

        stuck_release_dir = (
            (bar_left > 4 and pos_error_raw < -desync_err and self.bar_vel <= -desync_vel_r)
            if inverted
            else (bar_right < frame_width - 5 and pos_error_raw > desync_err and self.bar_vel >= desync_vel_r)
        )
        if (
            (not self.is_holding)
            and stuck_release_dir
            and (now - self._last_forced_rel_t) >= 0.10
            and not (is_requiem and self._last_toggle_t > 0.0 and (now - self._last_toggle_t) < req_min_gap)
        ):
            self.release(force=True)
            self._last_forced_rel_t = now
            return

        # 5. Pursuit Control Decision (outside the center zone):
        # Normal: Hold Click = RIGHT, Release = LEFT; Inverted (Dreambreaker >=40%): reversed.
        if pos_error < -stop_dist and rel_vel <= 0:
            _actuate_right()
        elif pos_error > stop_dist and rel_vel >= 0:
            _actuate_left()
        else:
            ctr_look = max(0.12, (config.KD / config.KP) if config.KP > 0 else 0.12)
            if "tryhard" in rod_l:
                # Tryhard asymmetric braking: leftward drive (hold ~762 px/s^2) is weaker than rightward (release ~907 px/s^2)
                stop_scale_th = max(0.5, stop_mult / 3.0)
                brake_den = ((1550.0 if rel_vel >= 0 else 1320.0) / stop_scale_th) * res_scale
            elif "duskwire" in rod_l:
                # Duskwire narrow bar: crisp asymmetric braking scaled by stopping distance multiplier
                stop_scale_dw = max(0.5, stop_mult / 2.8)
                brake_den = ((1580.0 if rel_vel >= 0 else 1360.0) / stop_scale_dw) * res_scale
            elif "halibut" in rod_l or "harpoon" in rod_l:
                # Wide bar momentum damping so step moves to Dual-Coverage target settle without overshoot
                stop_scale_hh = max(0.5, stop_mult / 2.6)
                brake_den = ((1180.0 if rel_vel >= 0 else 1040.0) / stop_scale_hh) * res_scale
            elif is_requiem:
                stop_scale_req = max(0.5, stop_mult / 2.5)
                brake_den = (1520.0 / stop_scale_req) * res_scale
            else:
                brake_den = 1600.0 * res_scale
            control_out = pos_error + (rel_vel * ctr_look) + ((rel_vel * abs(rel_vel)) / brake_den)
            if control_out < 0:
                _actuate_right()
            else:
                _actuate_left()


class BellonaController:
    """
    Dual-Click Actuation Controller for Bellona's Waraxe.
    Side 1 controls Left Click (LButton); Side 2 controls Right Click (RButton).
    Each side runs an independent PD loop, velocity EMA, and bias integrator.
    """
    def __init__(self, mouse_controller=None):
        self.mouse = mouse_controller if mouse_controller is not None else _FastMouseAdapter()
        # Per-side state: index 0 unused, index 1 = Side 1 (Left), index 2 = Side 2 (Right)
        self.prev_f = [0.0, 0.0, 0.0]
        self.prev_b = [0.0, 0.0, 0.0]
        self.prev_t = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.b_vel = [0.0, 0.0, 0.0]
        self.down = [False, False, False]
        self.side = [0, 0, 0]
        self.acc = [0.0, 0.0, 0.0]
        self.bias = [0.0, 0.0, 0.0]
        self._bar_hist = [[], [], []]
        self._fish_hist = [[], [], []]
        self._last_move_t = [0.0, 0.0, 0.0]
        self._last_b_move_t = [0.0, 0.0, 0.0]
        self._vel_f = [-1.0, -1.0, -1.0]
        self._vel_b = [-1.0, -1.0, -1.0]
        self._prev_b_vel = [0.0, 0.0, 0.0]
        self._last_toggle_t = [0.0, 0.0, 0.0]
        self._last_forced_rel_t = [0.0, 0.0, 0.0]

    def reset(self):
        """Reset controller state when a new minigame begins."""
        self.release(force=True)
        self.prev_f = [0.0, 0.0, 0.0]
        self.prev_b = [0.0, 0.0, 0.0]
        self.prev_t = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.b_vel = [0.0, 0.0, 0.0]
        self.side = [0, 0, 0]
        self.acc = [0.0, 0.0, 0.0]
        self.bias = [0.0, 0.0, 0.0]
        self._bar_hist = [[], [], []]
        self._fish_hist = [[], [], []]
        self._last_move_t = [0.0, 0.0, 0.0]
        self._last_b_move_t = [0.0, 0.0, 0.0]
        self._vel_f = [-1.0, -1.0, -1.0]
        self._vel_b = [-1.0, -1.0, -1.0]
        self._prev_b_vel = [0.0, 0.0, 0.0]
        self._last_toggle_t = [0.0, 0.0, 0.0]
        self._last_forced_rel_t = [0.0, 0.0, 0.0]

    def set_button(self, sd, want, force=False, now=None):
        """
        Set mouse button state for the given side.
        sd = 1 -> Button.left (LButton)
        sd = 2 -> Button.right (RButton)
        """
        btn = Button.left if sd == 1 else Button.right
        if want and (not self.down[sd] or force):
            self.mouse.press(btn)
            self.down[sd] = True
            self._last_toggle_t[sd] = time.perf_counter() if now is None else float(now)
        elif (not want) and (self.down[sd] or force):
            self.mouse.release(btn)
            self.down[sd] = False
            self._last_toggle_t[sd] = time.perf_counter() if now is None else float(now)

    def release(self, force=False):
        """Release both LButton and RButton."""
        if self.down[1] or force:
            self.mouse.release(Button.left)
            self.down[1] = False
        if self.down[2] or force:
            self.mouse.release(Button.right)
            self.down[2] = False

    def drive_side(self, sd, ok, bar_a, bar_b, fish, window_width=None, now=None):
        """
        Compute per-side actuation control.
        sd = 1 (Side 1 / Left Click), sd = 2 (Side 2 / Right Click).
        """
        if not ok:
            return False

        bar = (bar_a + bar_b) / 2.0
        if fish < 0:
            if self.side[sd] == 0:
                return False
            self.acc[sd] = 0.0
            want = bool(self.side[sd] > 0)
            self.set_button(sd, want)
            return want

        if window_width is None:
            window_width = getattr(config, 'SCREEN_WIDTH', 1920)
        rs = window_width / 2560.0
        if rs <= 0:
            rs = 1.0

        self.side[sd] = 1 if (fish > bar) else -1
        if now is None:
            now = time.perf_counter()

        dt = 0.0
        self._prev_b_vel[sd] = self.b_vel[sd]
        max_vel = max(1000.0, float(window_width) * 4.0)
        max_jump = max(16.0 * (rs / 0.75), float(window_width) * 0.025)
        if self.prev_t[sd] > 0:
            dt = now - self.prev_t[sd]
            if dt >= 0.5:
                self.vel[sd] = 0.0
                self.b_vel[sd] = 0.0
                self._bar_hist[sd].clear()
                self._fish_hist[sd].clear()
                self._bar_hist[sd].append(float(bar))
                self._fish_hist[sd].append(float(fish))
                self._vel_b[sd] = float(bar)
                self._vel_f[sd] = float(fish)
                self._last_move_t[sd] = now
                self._last_b_move_t[sd] = now
            elif 0.0005 < dt < 0.5:
                fish_m = _median3_sample(self._fish_hist[sd], fish, reset_on_jump=True, max_jump=max_jump)
                bar_m = _median3_sample(self._bar_hist[sd], bar, reset_on_jump=True, max_jump=max_jump)
                ref_f = self._vel_f[sd] if self._vel_f[sd] >= 0.0 else float(self.prev_f[sd])
                ref_b = self._vel_b[sd] if self._vel_b[sd] >= 0.0 else float(self.prev_b[sd])
                if fish_m != ref_f:
                    dt_f = max(0.004, min(0.5, now - min(self.prev_t[sd], self._last_move_t[sd] or self.prev_t[sd])))
                    raw_fv = max(-max_vel, min(max_vel, (fish_m - ref_f) / dt_f))
                    self.vel[sd] = self.vel[sd] * 0.4 + raw_fv * 0.6
                    self._vel_f[sd] = fish_m
                    self._last_move_t[sd] = now
                elif (now - (self._last_move_t[sd] or self.prev_t[sd])) >= 0.028:
                    self.vel[sd] *= 0.5
                if bar_m != ref_b:
                    dt_b = max(0.004, min(0.5, now - min(self.prev_t[sd], self._last_b_move_t[sd] or self.prev_t[sd])))
                    raw_bv = max(-max_vel, min(max_vel, (bar_m - ref_b) / dt_b))
                    self.b_vel[sd] = self.b_vel[sd] * 0.4 + raw_bv * 0.6
                    self._vel_b[sd] = bar_m
                    self._last_b_move_t[sd] = now
                elif (now - (self._last_b_move_t[sd] or self.prev_t[sd])) >= 0.028:
                    self.b_vel[sd] *= 0.5
        else:
            self._bar_hist[sd].clear()
            self._fish_hist[sd].clear()
            self._bar_hist[sd].append(float(bar))
            self._fish_hist[sd].append(float(fish))
            self._vel_b[sd] = float(bar)
            self._vel_f[sd] = float(fish)
            self._last_move_t[sd] = now
            self._last_b_move_t[sd] = now

        self.prev_t[sd] = now
        self.prev_f[sd] = fish
        self.prev_b[sd] = bar

        e = bar - fish
        rel = self.b_vel[sd] - self.vel[sd]

        # Symmetric desync recovery per side (avoids stuck hold-right or dropped press)
        sc_b = max(0.5, window_width / 1920.0)
        if (
            (not self.down[sd])
            and e > 20.0 * sc_b
            and self.b_vel[sd] >= 220.0 * sc_b
            and (now - self._last_forced_rel_t[sd]) >= 0.12
        ):
            self.set_button(sd, False, force=True, now=now)
            self._last_forced_rel_t[sd] = now
            return False
        if (
            self.down[sd]
            and (now - self._last_toggle_t[sd]) >= 0.35
            and e < -20.0 * sc_b
            and self.b_vel[sd] <= -220.0 * sc_b
            and self.b_vel[sd] <= self._prev_b_vel[sd] + 15.0 * sc_b
        ):
            self.set_button(sd, False, now=now)
            return False

        zone_e = getattr(config, 'BELLONA_ZONE_E', 36) * rs
        zone_rel = getattr(config, 'BELLONA_ZONE_REL', 120) * rs

        if abs(e) <= zone_e and abs(rel) <= zone_rel:
            kp = getattr(config, 'BELLONA_KP_BASE', 0.0122) / rs
            kd = getattr(config, 'BELLONA_KD_BASE', 0.00488) / rs
            max_bias = getattr(config, 'BELLONA_MAX_BIAS', 0.2)
            if 0 < dt < 0.1:
                self.bias[sd] -= 0.25 * kp * e * dt
                if self.bias[sd] > max_bias:
                    self.bias[sd] = max_bias
                elif self.bias[sd] < -max_bias:
                    self.bias[sd] = -max_bias

            base_duty = getattr(config, 'BELLONA_BASE_DUTY', 0.463)
            duty = base_duty + self.bias[sd] - (kp * e) - (kd * rel)
            if duty < 0.0:
                duty = 0.0
            elif duty > 1.0:
                duty = 1.0

            self.acc[sd] += duty
            if self.acc[sd] >= 1.0:
                self.acc[sd] -= 1.0
                want = True
            else:
                want = False
        else:
            want = bool((e + (rel * 0.5)) < 0)

        self.set_button(sd, want, now=now)
        return want

    def update(self, detection_info, window_width=None, now=None):
        """
        Run BellonaDrive for both sides (Side 1 and Side 2).
        Supports both 'side1'/'side2' dict format and flat 'bel_ok', 'bel_a', 'bel_b', 'bel_f' arrays.
        Returns a boolean tuple (want_side1, want_side2).
        """
        if now is None:
            now = time.perf_counter()

        if window_width is None:
            fw = detection_info.get("frame_width", 0)
            if fw > 0:
                # Bellona bar span is 90% of screen width (0.95 - 0.05 = 0.90)
                window_width = int(round(fw / (getattr(config, 'BELLONA_RIGHT_PCT', 0.95) - getattr(config, 'BELLONA_LEFT_PCT', 0.05))))
            else:
                window_width = getattr(config, 'SCREEN_WIDTH', 1920)

        s1 = detection_info.get("side1", {})
        s2 = detection_info.get("side2", {})

        bel_ok = detection_info.get("bel_ok", [False, False])
        bel_a = detection_info.get("bel_a", [0, 0])
        bel_b = detection_info.get("bel_b", [0, 0])
        bel_f = detection_info.get("bel_f", [-1, -1])

        s1_ok = s1.get("ok", s1.get("bar_found", bel_ok[0] if len(bel_ok) > 0 else False))
        s1_a = s1.get("bar_left", bel_a[0] if len(bel_a) > 0 else 0)
        s1_b = s1.get("bar_right", bel_b[0] if len(bel_b) > 0 else 0)
        s1_f = s1.get("fish_x", bel_f[0] if len(bel_f) > 0 else -1)

        s2_ok = s2.get("ok", s2.get("bar_found", bel_ok[1] if len(bel_ok) > 1 else False))
        s2_a = s2.get("bar_left", bel_a[1] if len(bel_a) > 1 else 0)
        s2_b = s2.get("bar_right", bel_b[1] if len(bel_b) > 1 else 0)
        s2_f = s2.get("fish_x", bel_f[1] if len(bel_f) > 1 else -1)

        w1 = self.drive_side(1, s1_ok, s1_a, s1_b, s1_f, window_width=window_width, now=now)
        w2 = self.drive_side(2, s2_ok, s2_a, s2_b, s2_f, window_width=window_width, now=now)
        return w1, w2


def rod_key_lead(ms, gap=1.0/60.0, fd=1.0/60.0):
    """
    Compute ability key actuation lead time (seconds) clamped to [-500, +500] ms.
    """
    try:
        m = float(ms)
    except (ValueError, TypeError):
        m = 0.0
    m = max(-500.0, min(500.0, m))
    return 0.012 + 0.5 * gap + 0.5 * fd + (m / 1000.0)


class FairyController:
    """
    Black Fairy ability key controller (non-blocking customizable key actuation).
    Holds the configured ability key for ~50ms asynchronously so the PD ReelController
    continues tracking smoothly without interruption.
    """
    def __init__(self, keyboard_controller=None, key_ms=None, key=None):
        self.keyboard = keyboard_controller if keyboard_controller is not None else _FastKeyboardAdapter()
        self.key_ms = getattr(config, 'FAIRY_KEY_MS', 0) if key_ms is None else key_ms
        self.key_held = False
        self.held_key = None
        self.key_up_t = 0.0
        self.last_press_t = None
        self.press_count = 0
        self.fired_t_arr = None
        self.set_key(key or getattr(config, 'FAIRY_KEY', 'shift'))

    @property
    def space_held(self):
        """Compatibility property for whether the ability key is currently held."""
        return self.key_held

    @space_held.setter
    def space_held(self, value):
        self.key_held = bool(value)

    def set_key(self, key):
        """Set the ability key to trigger (e.g. 'shift', 'space', 'ctrl', 'e', 'f1')."""
        if self.key_held:
            self.release()
        parsed = parse_fairy_key(key)
        if parsed is None:
            parsed = parse_fairy_key("shift")
        self.ability_key, self.key_name, _ = parsed

    def reset(self):
        """Reset controller state when a new minigame begins."""
        self.release()
        self.key_held = False
        self.held_key = None
        self.key_up_t = 0.0
        self.last_press_t = None
        self.press_count = 0
        self.fired_t_arr = None

    def press_key(self, key=None, hold_duration=0.05, now=None):
        """
        Press the ability key down and schedule its release (up) after hold_duration.
        """
        curr = time.perf_counter() if now is None else now
        if self.key_held:
            self.release()
        target_key = key if key is not None else self.ability_key
        try:
            self.keyboard.press(target_key)
        except Exception:
            pass
        self.key_held = True
        self.held_key = target_key
        self.key_up_t = curr + hold_duration
        self.last_press_t = curr
        self.press_count += 1

    def press_space(self, hold_duration=0.05, now=None):
        """Press Space key (explicit compatibility wrapper)."""
        return self.press_key(key=Key.space, hold_duration=hold_duration, now=now)

    def press_shift(self, hold_duration=0.05, now=None):
        """Press Shift key."""
        return self.press_key(key=Key.shift, hold_duration=hold_duration, now=now)

    def release(self):
        """Release the ability key if currently held."""
        if self.key_held:
            k = self.held_key or self.ability_key
            try:
                self.keyboard.release(k)
            except Exception:
                pass
            self.key_held = False
            self.held_key = None

    def tick(self, now=None):
        """Release the held ability key once hold_duration expires (non-blocking)."""
        if not self.key_held:
            return
        curr = time.perf_counter() if now is None else now
        if curr >= self.key_up_t:
            self.release()

    def should_fire(self, t_arr, now=None, key_ms=None, gap=1.0/60.0, fd=1.0/60.0, obs_t=None):
        """
        Evaluate whether it is time to press the ability key.
        Returns (should_fire: bool, status_code: int).
        status_code: 0=waiting, 1=fire, 3=missed.
        """
        if t_arr is None:
            return False, 0
        curr = time.perf_counter() if now is None else now
        kms = self.key_ms if key_ms is None else key_ms
        lead = rod_key_lead(kms, gap, fd)
        target_t = t_arr - lead
        if curr > target_t + 0.03:
            return False, 3  # Missed
        if target_t - curr > gap:
            return False, 0  # Still waiting
        max_obs_staleness = max(0.35, 6.0 * gap)
        if obs_t is not None and (curr - obs_t > max_obs_staleness):
            return False, 0  # Stale observation
        return True, 1

    def update(self, fairy_info, now=None, key_ms=None):
        """
        Evaluate Black Fairy scan output on each minigame frame.
        If 'fire_key'/'fire_space' is set or arrival timing matches, press the ability key,
        then run tick() for non-blocking release.
        Prevents double actuation on the same approach and avoids frame drops.
        """
        curr = time.perf_counter() if now is None else now
        kms = self.key_ms if key_ms is None else key_ms

        # Check whether a previous key hold has exceeded its hold duration
        self.tick(now=curr)

        if isinstance(fairy_info, dict):
            t_arr = fairy_info.get("t_arr")
            # Reset fired_t_arr memory when needle finishes or becomes inactive
            if not fairy_info.get("fairy_active", fairy_info.get("active", True)) or (t_arr is None and fairy_info.get("fairy_done", 0) == 0):
                self.fired_t_arr = None

            already_fired = (self.fired_t_arr is not None and t_arr is not None and abs(t_arr - self.fired_t_arr) < 0.001)

            if not self.key_held and not already_fired:
                if fairy_info.get("fire_key") or fairy_info.get("fire_space"):
                    self.press_key(hold_duration=0.05, now=curr)
                    if t_arr is not None:
                        self.fired_t_arr = t_arr
                elif t_arr is not None and fairy_info.get("fairy_done", 0) == 0:
                    # Check timing directly if t_arr is available and not yet fired
                    gap = fairy_info.get("gap", 1.0 / 60.0)
                    fd = fairy_info.get("fd", gap)
                    obs_t = fairy_info.get("obs_t", None)
                    should, code = self.should_fire(t_arr, now=curr, key_ms=kms, gap=gap, fd=fd, obs_t=obs_t)
                    if should:
                        lead = rod_key_lead(kms, gap, fd)
                        target_t = t_arr - lead
                        if target_t > curr:
                            diff = target_t - curr
                            if 0 < diff <= gap:
                                time.sleep(diff)
                        self.press_key(hold_duration=0.05, now=time.perf_counter() if now is None else curr)
                        self.fired_t_arr = t_arr

        self.tick(now=time.perf_counter() if now is None else curr)


class StellarwaveController:
    """
    Coordinates clicking the 12 Zodiac sign buttons in chronological Aries->Pisces order
    during Stellarwave Melody's Zodiac Wheel phase without breaking reeling stability.
    """

    def __init__(self, mouse_controller=None):
        self.mouse = mouse_controller if mouse_controller is not None else _FastMouseAdapter()
        self.click_count = 0
        self.last_click_t = 0.0
        self.last_clicked_lit = -1
        self.last_clicked_slot = -1
        self.slot_attempts = {}

    def reset(self):
        self.click_count = 0
        self.last_click_t = 0.0
        self.last_clicked_lit = -1
        self.last_clicked_slot = -1
        self.slot_attempts.clear()

    def _hover_and_click(self, sx: int, sy: int):
        """Move cursor onto Roblox UI slot with a tiny hover+nudge so HitTest registers, then click & park."""
        self.mouse.position = (int(sx), int(sy))
        time.sleep(0.032)
        self.mouse.position = (int(sx) + 1, int(sy))
        time.sleep(0.032)
        self.mouse.press(Button.left)
        try:
            time.sleep(0.055)
        finally:
            self.mouse.release(Button.left)
        ensure_safe_cast_cursor(self.mouse)

    def update(self, info, reel_ctrl=None, vision_state=None, now=None):
        """
        Evaluate Zodiac Wheel detection output and click the next sign when safe.
        Returns the clicked target sign name (str) if a click occurred, else None.
        """
        if not getattr(config, "STELLARWAVE_CLICK_SIGNS", True):
            return None
        if not isinstance(info, dict) or not info.get("zodiac_active", False):
            return None

        slot = int(info.get("click_slot", -1))
        sx = int(info.get("click_screen_x", -1))
        sy = int(info.get("click_screen_y", -1))
        lit = int(info.get("lit_count", 0))
        if slot < 0 or sx < 0 or sy < 0 or lit >= 12:
            return None

        curr = time.perf_counter() if now is None else float(now)

        # If star count advanced since our previous click, finalize that slot and unlock immediately
        if self.last_clicked_lit >= 0 and lit > self.last_clicked_lit:
            if vision_state is not None and self.last_clicked_slot >= 0:
                vision_state.clicked_slots.add(self.last_clicked_slot)
            self.last_clicked_lit = -1
            self.last_clicked_slot = -1
        elif self.last_clicked_lit == lit and (curr - self.last_click_t) < 0.85:
            return None

        # Only interrupt reeling momentarily when fish is comfortably covered by the catching bar
        bar_found = bool(info.get("bar_found", False))
        fish_found = bool(info.get("fish_found", False))
        if not bar_found or not fish_found:
            return None
        win_h = int(getattr(config, "SCREEN_HEIGHT", 1080) or 1080)
        sb = min(win_h / 1440.0, float(getattr(config, "SCREEN_WIDTH", 1920) or 1920) / 2560.0)
        pad = 2.0 * sb
        fx = float(info.get("fish_x", -1))
        bl = float(info.get("bar_left", -1))
        br = float(info.get("bar_right", -1))
        if fx < (bl - pad) or fx > (br + pad):
            return None

        if (curr - self.last_click_t) < 0.22:
            return None

        attempts = self.slot_attempts.get((lit, slot), 0)
        if attempts >= 2:
            if vision_state is not None:
                vision_state.clicked_slots.add(slot)
            return None

        if reel_ctrl is not None and getattr(reel_ctrl, "is_holding", False):
            reel_ctrl.release()
            time.sleep(0.015)

        self._hover_and_click(sx, sy)
        self.last_click_t = time.perf_counter() if now is None else float(now)
        self.last_clicked_lit = lit
        self.last_clicked_slot = slot
        self.slot_attempts[(lit, slot)] = attempts + 1
        self.click_count += 1
        return info.get("target_sign") or f"Sign #{lit + 1}"


class LullabyController:
    """
    Hybrid Metronome + Smooth Bar controller for Lullaby rod.

    Key behavioral rules in Fisch's Lullaby minigame:
      - A left-mouse press (`Button.left` down) triggers a Metronome check: pressing
        on a bright sector grants +progress/+buff/+control, whereas pressing on
        the black arc causes a -5% progress miss.
      - Holding or releasing `Button.left` does NOT trigger Metronome checks.

    Therefore `LullabyController` disables rapid center-lock PWM and 400ms blind
    hold resends, emits crisp left-clicks on `lullaby_hit`, and only presses on
    black if needed to rescue a fish drifting toward escape.
    """

    def __init__(self, mouse_controller=None):
        self.mouse = mouse_controller if mouse_controller is not None else _FastMouseAdapter()
        self.is_holding = False
        self.hit_count = 0
        self.last_hit_t = 0.0
        self.last_toggle_t = 0.0
        self._hold_sent_at = 0.0
        self._min_hold_until = 0.0
        self.prev_bar_x = -1
        self.prev_fish_x = -1
        self.prev_time = time.perf_counter()
        self.last_bar_move_t = self.prev_time
        self.last_fish_move_t = self.prev_time
        self.bar_vel = 0.0
        self.fish_vel = 0.0

    def reset(self):
        self.release()
        self.hit_count = 0
        self.last_hit_t = 0.0
        self.last_toggle_t = 0.0
        self._hold_sent_at = 0.0
        self._min_hold_until = 0.0
        self.prev_bar_x = -1
        self.prev_fish_x = -1
        self.prev_time = time.perf_counter()
        self.last_bar_move_t = self.prev_time
        self.last_fish_move_t = self.prev_time
        self.bar_vel = 0.0
        self.fish_vel = 0.0

    def hold(self, now=None):
        curr = time.perf_counter() if now is None else float(now)
        if not self.is_holding:
            self.mouse.press(Button.left)
            self.is_holding = True
            self._hold_sent_at = curr
            self.last_toggle_t = curr
            self._min_hold_until = curr + 0.12

    def release(self, now=None):
        curr = time.perf_counter() if now is None else float(now)
        if self.is_holding:
            self.mouse.release(Button.left)
            self.is_holding = False
            self.last_toggle_t = curr

    def _emit_hit_click(self, keep_hold: bool, now: float, release_at: float | None = None, fire_at: float | None = None):
        """Emit a crisp DOWN event at `fire_at` (with pre-release when holding) for the Metronome beat."""
        if self.is_holding:
            if release_at is not None:
                rem_rel = release_at - time.perf_counter()
                if rem_rel > 0.001:
                    time.sleep(rem_rel)
            self.mouse.release(Button.left)
            self.is_holding = False
            if fire_at is not None:
                while time.perf_counter() < fire_at:
                    rem_f = fire_at - time.perf_counter()
                    if rem_f > 0.002:
                        time.sleep(rem_f - 0.001)
            else:
                time.sleep(0.012)
        elif fire_at is not None:
            while time.perf_counter() < fire_at:
                rem_f = fire_at - time.perf_counter()
                if rem_f > 0.002:
                    time.sleep(rem_f - 0.001)
        self.mouse.press(Button.left)
        self.is_holding = True
        self._hold_sent_at = time.perf_counter()
        self.last_toggle_t = self._hold_sent_at
        if keep_hold:
            self._min_hold_until = self._hold_sent_at + 0.10
        else:
            time.sleep(0.018)
            self.mouse.release(Button.left)
            self.is_holding = False
            self.last_toggle_t = time.perf_counter()
        self.last_hit_t = time.perf_counter() if fire_at is not None else now
        self.hit_count += 1

    def _compute_want_hold(self, info: dict, now: float) -> tuple[bool, bool]:
        """Return `(want_hold, urgent_rescue)` using inertia-aware PD without micro-PWM."""
        bar_center = float(info.get("bar_center", -1))
        bar_left = float(info.get("bar_left", -1))
        bar_right = float(info.get("bar_right", -1))
        fish_x = float(info.get("target_x", info.get("fish_x", -1)))
        frame_width = max(100.0, float(info.get("frame_width", 762)))
        if fish_x < 0:
            fish_x = float(info.get("fish_x", -1))

        raw_dt = now - self.prev_time
        dt = max(0.004, min(0.25, raw_dt))
        if raw_dt > 0.25:
            self.bar_vel = 0.0
            self.fish_vel = 0.0
            self.last_bar_move_t = now
            self.last_fish_move_t = now
        elif self.prev_bar_x >= 0 and self.prev_fish_x >= 0:
            max_vel = max(1000.0, frame_width * 4.0)
            alpha_cfg = getattr(config, "VELOCITY_SMOOTHING", 0.45)
            tau = max(0.012, (1.0 - min(0.95, alpha_cfg)) * 0.045)
            if bar_center != self.prev_bar_x:
                ref_bt = min(self.prev_time, self.last_bar_move_t) if self.last_bar_move_t > 0 else self.prev_time
                dt_b = max(0.004, min(0.25, now - ref_bt))
                raw_bv = max(-max_vel, min(max_vel, (bar_center - self.prev_bar_x) / dt_b))
                if raw_bv * self.bar_vel < 0:
                    self.bar_vel = 0.0
                ab = max(0.10, min(0.85, 1.0 - math.exp(-dt_b / tau)))
                self.bar_vel = (ab * raw_bv) + ((1.0 - ab) * self.bar_vel)
                self.last_bar_move_t = now
            elif (now - self.last_bar_move_t) >= 0.028:
                ab = max(0.10, min(0.85, 1.0 - math.exp(-dt / tau)))
                self.bar_vel = (1.0 - ab) * self.bar_vel

            if (bar_left >= 0 and bar_left <= 2 and self.bar_vel < 0) or (
                bar_right >= 0 and bar_right >= frame_width - 3 and self.bar_vel > 0
            ):
                self.bar_vel = 0.0

            if fish_x != self.prev_fish_x:
                ref_ft = min(self.prev_time, self.last_fish_move_t) if self.last_fish_move_t > 0 else self.prev_time
                dt_f = max(0.004, min(0.25, now - ref_ft))
                raw_fv = max(-max_vel, min(max_vel, (fish_x - self.prev_fish_x) / dt_f))
                if raw_fv * self.fish_vel < 0:
                    self.fish_vel = 0.0
                af = max(0.10, min(0.85, 1.0 - math.exp(-dt_f / tau)))
                self.fish_vel = (af * raw_fv) + ((1.0 - af) * self.fish_vel)
                self.last_fish_move_t = now
            elif (now - self.last_fish_move_t) >= 0.028:
                af = max(0.10, min(0.85, 1.0 - math.exp(-dt / tau)))
                self.fish_vel = (1.0 - af) * self.fish_vel
        else:
            self.last_bar_move_t = now
            self.last_fish_move_t = now

        self.prev_bar_x = bar_center
        self.prev_fish_x = fish_x
        self.prev_time = now

        run_width = (bar_right - bar_left + 1.0) if (bar_left >= 0 and bar_right >= bar_left) else 80.0
        period_s = info.get("lullaby_period_s")
        allow_slow_rescue = (
            period_s is not None
            and float(period_s) >= 1.35
            and run_width < (frame_width * 0.48)
        )
        critical_escape = bool(
            allow_slow_rescue
            and bar_right >= 0
            and fish_x >= (bar_right + max(18.0, run_width * 0.10))
            and self.fish_vel > 140.0
        )

        if bar_left >= 0 and bar_right >= bar_left:
            half_w = run_width * 0.5
            if half_w < (frame_width - half_w):
                if fish_x < half_w:
                    return False, False
                if fish_x > (frame_width - half_w):
                    return True, critical_escape

        pos_error = bar_center - fish_x
        rel_vel = self.bar_vel - self.fish_vel
        stop_mult = get_stopping_multiplier("Lullaby")
        stop_scale = getattr(config, "STOPPING_DISTANCE_SCALE", 0.06)
        stop_dist = max(abs(rel_vel) * (stop_mult * stop_scale), (rel_vel * rel_vel) / 1400.0)

        if pos_error < -stop_dist and rel_vel <= 0:
            raw_hold = True
        elif pos_error > stop_dist and rel_vel >= 0:
            raw_hold = False
        else:
            ctr_look = max(0.12, (config.KD / config.KP) if config.KP > 0 else 0.12)
            control_out = pos_error + (rel_vel * ctr_look) + ((rel_vel * abs(rel_vel)) / 1600.0)
            if self.is_holding:
                # Hysteresis: keep holding slightly past exact center so we don't micro-toggle on black arc
                raw_hold = control_out <= max(12.0, run_width * 0.045)
            else:
                raw_hold = control_out <= -max(16.0, run_width * 0.065)

        # Strict Zero-Black-Click policy on 1.0x modes (never click on black arc and cause -5% miss):
        # only allow emergency rescue on slow >=1.35s modes if fish completely escaped past right bar edge.
        return raw_hold, critical_escape

    def update(self, info: dict, now=None) -> bool:
        """
        Update Lullaby bar hold state and emit a left-click when a Metronome beat triggers.
        Returns True if a Metronome beat click was emitted this tick.
        """
        if not isinstance(info, dict) or not info.get("bar_found", False):
            self.release(now=now)
            return False

        live_clock = now is None
        curr = time.perf_counter() if live_clock else float(now)

        fish_x = int(info.get("target_x", info.get("fish_x", -1)))
        if fish_x < 0:
            fish_x = int(info.get("fish_x", -1))

        if fish_x < 0:
            want_hold, urgent = False, False
        else:
            want_hold, urgent = self._compute_want_hold(info, curr)

        # Emergency X11 hold-desync recovery (only if stuck >= 0.75s sliding left while holding)
        bar_left = float(info.get("bar_left", -1))
        if fish_x >= 0:
            pos_error = float(info.get("bar_center", 0)) - float(fish_x)
            if (
                self.is_holding
                and (curr - self._hold_sent_at) >= 0.75
                and bar_left > 4
                and pos_error < -28
                and self.bar_vel <= -240.0
            ):
                self.release(now=curr)
                return False

        # Sub-frame precision trigger: if scheduled beat falls within next 26ms (before next capture),
        # sleep/pre-release cleanly so Button.left lands at the exact scheduled instant (<1ms jitter).
        fire_at = info.get("lullaby_fire_at")
        if (
            live_clock
            and fire_at is not None
            and (not info.get("lullaby_hit", False))
            and (curr - self.last_hit_t) >= 0.14
        ):
            rem = float(fire_at) - time.perf_counter()
            if 0.0005 < rem <= 0.026:
                release_at = (float(fire_at) - 0.011) if self.is_holding else None
                self._emit_hit_click(
                    keep_hold=want_hold,
                    now=curr,
                    release_at=release_at,
                    fire_at=float(fire_at),
                )
                cb = info.get("lullaby_consume_cb")
                if callable(cb):
                    cb()
                return True

        beat_ready = bool(info.get("lullaby_hit", False)) and (curr - self.last_hit_t) >= 0.12
        if beat_ready:
            self._emit_hit_click(keep_hold=want_hold, now=curr)
            return True

        if fish_x < 0 or (not want_hold):
            if self.is_holding and curr >= self._min_hold_until:
                self.release(now=curr)
            return False

        # Want hold == True between beats:
        # Keep existing hold silently; only press fresh on black arc for genuine escape risk
        # (and briefly defer if a predictive Metronome click is imminent and fish isn't at edge).
        if self.is_holding:
            return False

        if urgent:
            next_hit_in = info.get("lullaby_next_hit_in")
            if next_hit_in is not None and 0.0 <= float(next_hit_in) <= 0.36:
                return False
            self.hold(now=curr)
        return False


class WishkeeperGiftController:
    """
    Hybrid margin-aware + vision-grounded Gift Collect controller for Santa's Wishkeeper.
    Verified live with BarOverlay ON (Roblox v2.16.0) + fischipedia.org:
      - Holding LMB during the opening lock does NOT charge presents.
      - Sack charge accumulates total LMB-down time (~0.5s/present, max 7 presents / 3.5s).
        Present colors (#1 green -> #2 pink -> #3 cyan -> #4 yellow) are cosmetic slot order;
        every caught present gives +5% progress, +3% Miraculous (cap +30%), x1.07 weight (cap 1.7x).
      - Default steering stays on smooth ReelController PWM + real sky-gift steering
        (even in Safe Mode, free PWM-spawned falling gifts are caught safely).
      - When Auto Collect Gifts is ON, short margin-aware hold bursts boost charge speed
        ONLY while the fish has comfortable left-edge margin inside the wide bar, releasing
        immediately if the fish approaches the left safety margin or flees left.
      - Landing X scatters widely across the track, so airborne/falling markers and
        drop steering come strictly from real `WishkeeperGiftTracker` sky vision.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "idle"
        self.minigame_start_t = None
        self.init_bar_c = None
        self.init_fish_x = None
        self.seen_unlock = False
        self.fresh_press_ready = False
        self.charge_start_t = 0.0
        self.prep_release_until = 0.0
        self.cooldown_until = 0.0
        self.pulse_count = 0
        self._prev_airborne = False
        self._prev_falling_x = -1
        self.last_event = ""

    def step(self, info, reel_ctrl, now=None):
        """
        Update gift-collect state and delegate steering to ``reel_ctrl``.
        Returns a status event string only for real observed events
        (charge_start, charge_release, abort, gift_airborne).
        """
        if now is None:
            now = time.perf_counter()

        self.last_event = ""
        if self.minigame_start_t is None:
            self.minigame_start_t = now

        bar_found = bool(info.get("bar_found", False))
        fish_found = bool(info.get("fish_found", False))
        bar_l = int(info.get("bar_left", -1))
        bar_r = int(info.get("bar_right", -1))
        bar_c = int(info.get("bar_center", -1))
        fish_x = int(info.get("fish_x", -1))
        fw = max(1, int(info.get("frame_width", 762)))
        bar_w = (bar_r - bar_l + 1) if (bar_l >= 0 and bar_r >= bar_l) else 0

        # Real airborne gift vision strictly from WishkeeperGiftTracker
        gifts_up = info.get("gifts_up") or []
        gifts_down = info.get("gifts_down") or []
        drop_x = int(info.get("gift_drop_x", -1))
        gift_airborne = bool(info.get("gift_airborne", False) or gifts_up or gifts_down or drop_x >= 0)

        elapsed_mg = now - self.minigame_start_t
        if bar_found and bar_c >= 0 and self.init_bar_c is None and elapsed_mg >= 0.35:
            self.init_bar_c = bar_c
        if fish_found and fish_x >= 0 and self.init_fish_x is None and elapsed_mg >= 0.35:
            self.init_fish_x = fish_x
        if elapsed_mg >= 2.02:
            self.seen_unlock = True
        elif elapsed_mg >= 1.1 and self.init_fish_x is not None and fish_found and abs(fish_x - self.init_fish_x) >= max(24, int(round(fw * 0.035))):
            self.seen_unlock = True

        # Emit launch event ONLY when a gift is genuinely confirmed rising/airborne above the sack
        if gift_airborne and not self._prev_airborne:
            self.pulse_count += 1
            self.last_event = f"gift_airborne:{self.pulse_count}"
        self._prev_airborne = gift_airborne

        enabled = bool(getattr(config, "WISHKEEPER_COLLECT_GIFTS", True))
        hold_s = max(0.52, min(3.55, float(getattr(config, "WISHKEEPER_GIFT_HOLD_S", 0.75))))
        cooldown_s = max(0.6, float(getattr(config, "WISHKEEPER_GIFT_COOLDOWN_S", 1.3)))

        if not bar_found or not fish_found or fish_x < 0 or bar_w <= 0:
            if self.state in ("charging", "prep_release"):
                self.state = "idle"
                self.cooldown_until = now + 0.45
            reel_ctrl.release()
            self._annotate(info, drop_x, gift_airborne)
            return self.last_event

        # Steer toward a real confirmed falling gift when both fish & predicted landing X fit inside the bar
        def _steer_with_real_gift():
            target = fish_x
            is_note_active = False
            if drop_x >= 0 and abs(drop_x - fish_x) <= float(bar_w) * 0.78:
                max_shift = float(bar_w) * 0.38
                shift = max(-max_shift, min(max_shift, float(drop_x - fish_x)))
                target = int(round(max(0.0, min(float(fw - 1), float(fish_x) + shift))))
                is_note_active = abs(target - fish_x) >= 6
                info["target_x"] = target
                info["is_note"] = is_note_active
            reel_ctrl.update(
                bar_c, target, fw,
                bar_left=bar_l, bar_right=bar_r,
                special_rod="Santa's Wishkeeper",
                is_note=is_note_active,
            )

        # Safe Mode disables forced hold bursts only; keep smooth PWM + free sky-gift steering active
        if not enabled:
            self.state = "idle"
            _steer_with_real_gift()
            self._prev_falling_x = drop_x
            self._annotate(info, drop_x, gift_airborne)
            return self.last_event

        at_right_wall = bar_r >= fw - 4
        # Quadratic braking distance (v^2 / 1500) so rightward charge inertia never carries bar_left past the fish
        v_right = max(0.0, float(reel_ctrl.bar_vel))
        brake_dist = 0.0 if at_right_wall else ((v_right * v_right) / 1500.0)
        stop_left_margin = max(82.0, float(bar_w) * 0.23) + brake_dist
        min_safe_w = max(160.0, float(fw) * 0.21)

        if self.state == "prep_release":
            reel_ctrl.release()
            if now >= self.prep_release_until:
                self.state = "charging"
                self.charge_start_t = now
                self.fresh_press_ready = True
                reel_ctrl.hold(allow_resend=False)
                if not self.last_event:
                    self.last_event = "charge_start"
            self._annotate(info, drop_x, gift_airborne)
            return self.last_event

        if self.state == "charging":
            elapsed = now - self.charge_start_t
            fish_near_left = fish_x < bar_l + stop_left_margin
            fish_fleeing_left = (not at_right_wall) and (fish_x < bar_l + stop_left_margin * 1.35) and (reel_ctrl.fish_vel <= -80.0)
            bar_too_narrow = bar_w < min_safe_w
            gift_falling_now = drop_x >= 0

            if elapsed >= hold_s or fish_near_left or fish_fleeing_left or bar_too_narrow or gift_falling_now:
                reel_ctrl.release()
                self.state = "idle"
                self.cooldown_until = now + (0.45 if elapsed < 0.45 else cooldown_s)
                if not self.last_event:
                    self.last_event = "abort" if (elapsed < 0.50 and (fish_near_left or fish_fleeing_left or bar_too_narrow)) else "charge_release"
                self._annotate(info, drop_x, gift_airborne)
                return self.last_event

            reel_ctrl.hold(allow_resend=False)
            self._annotate(info, drop_x, gift_airborne)
            return self.last_event

        # state == "idle": track fish cleanly (and bias toward any real confirmed falling gift)
        _steer_with_real_gift()
        if not reel_ctrl.is_holding:
            self.fresh_press_ready = True

        # Start a margin-aware hold burst ONLY when fish has safe room inside the bar (or pinned at right wall)
        start_left_margin = max(105.0, float(bar_w) * 0.28)
        start_right_margin = max(24.0, float(bar_w) * 0.08)
        min_start_w = max(190.0, float(fw) * 0.25)
        has_room = (fish_x >= bar_l + start_left_margin) and (at_right_wall or fish_x <= bar_r - start_right_margin)
        fish_calm = (reel_ctrl.fish_vel >= -120.0) and (reel_ctrl.fish_vel <= 260.0)
        room_ok = bar_w >= min_start_w

        if self.seen_unlock and (not gift_airborne) and now >= self.cooldown_until and has_room and fish_calm and room_ok:
            if reel_ctrl.is_holding:
                # Guarantee a clean fresh press edge so Roblox begins filling Santa's sack immediately
                reel_ctrl.release()
                self.state = "prep_release"
                self.prep_release_until = now + 0.045
            else:
                self.state = "charging"
                self.charge_start_t = now
                reel_ctrl.hold(allow_resend=False)
                if not self.last_event:
                    self.last_event = "charge_start"

        self._prev_falling_x = drop_x
        self._annotate(info, drop_x, gift_airborne)
        return self.last_event

    def _annotate(self, info, drop_x, gift_airborne):
        if gift_airborne:
            info["gift_state"] = "falling" if drop_x >= 0 else "launching"
        elif self.state == "charging":
            info["gift_state"] = "charging"
        else:
            info["gift_state"] = "idle"
        info["gift_count"] = int(self.pulse_count)
        info["gift_drop_x"] = int(drop_x) if drop_x >= 0 else -1
        info["gift_airborne"] = bool(gift_airborne)


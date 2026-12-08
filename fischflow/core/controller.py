"""
FischFlow PD Controller Module for smooth, low-latency minigame bar actuation.
Supports standard rods, Tryhard Rod, Pinions Aria, Astraeus Serenade,
Bellona's Waraxe (dual-click), Black Fairy (ability key), and themed special rods.
"""

import math
import time
from fischflow.core import config
from pynput.mouse import Button, Controller as MouseController
from pynput.keyboard import Key
from fischflow.platform import _X11FastInput, get_fast_input
from fischflow.core.rods import get_stopping_multiplier


def release_all_inputs(reel_ctrl=None, bellona_ctrl=None, fairy_ctrl=None, mouse_ctrl=None, kb_ctrl=None):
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
    if mouse_ctrl is not None:
        for btn in (Button.left, Button.right):
            try:
                mouse_ctrl.release(btn)
            except Exception:
                pass
    if kb_ctrl is not None:
        for k in (Key.enter, Key.shift, Key.space):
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
        self._last_toggle_t = 0.0
        self._last_pwm_t = 0.0

    def reset(self):
        """Mereset kondisi controller saat minigame baru dimulai."""
        self.release()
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
        self._last_toggle_t = 0.0
        self._last_pwm_t = 0.0

    def hold(self):
        now = time.perf_counter()
        if not self.is_holding:
            self.mouse.press(Button.left)
            self.is_holding = True
            self._hold_sent_at = now
            self._last_toggle_t = now
        elif (now - self._hold_sent_at) >= 0.40:
            # Periodic hold resend (400ms) so X11/Sober/Windows never drops hold state
            self.mouse.press(Button.left)
            self._hold_sent_at = now

    def release(self):
        if self.is_holding:
            self.mouse.release(Button.left)
            self.is_holding = False
            self._last_toggle_t = time.perf_counter()

    def update(self, bar_center, fish_x, frame_width, bar_left=-1, bar_right=-1, special_rod=None, is_note=False, inverted=False):
        """
        Compute PD + center-lock PWM steering correction and actuate mouse hold/release.
        Supports standard rods, Tryhard Rod, Pinions Aria (with SteadyTarget notes),
        Astraeus Serenade, and all themed special rods.
        """
        if special_rod is None:
            special_rod = getattr(config, 'SPECIAL_ROD', 'None')

        now = time.perf_counter()
        raw_dt = now - self.prev_time
        dt = max(0.004, min(0.25, raw_dt))

        # 1. Hitung kecepatan bar & target dengan filter smoothing (EMA) kebal frame-duplikat 60Hz
        if raw_dt > 0.25:
            # Jeda panjang antar deteksi: reset kecepatan agar tidak memakai turunan basi
            self.bar_vel = 0.0
            self.fish_vel = 0.0
            self.last_bar_move_t = now
            self.last_fish_move_t = now
        elif self.prev_bar_x >= 0 and self.prev_fish_x >= 0:
            max_vel = max(1000.0, float(frame_width) * 4.0)
            alpha_cfg = getattr(config, 'VELOCITY_SMOOTHING', 0.45)
            tau = max(0.012, (1.0 - min(0.95, alpha_cfg)) * 0.045)

            # Bar velocity: ukur selang sejak perpindahan piksel terakhir agar duplikat frame 60Hz tidak menggandakan turunan
            if bar_center != self.prev_bar_x:
                ref_bt = min(self.prev_time, self.last_bar_move_t) if self.last_bar_move_t > 0 else self.prev_time
                dt_b = max(0.004, min(0.25, now - ref_bt))
                raw_bar_vel = max(-max_vel, min(max_vel, (bar_center - self.prev_bar_x) / dt_b))
                if raw_bar_vel * self.bar_vel < 0:
                    self.bar_vel = 0.0
                ab = max(0.10, min(0.85, 1.0 - math.exp(-dt_b / tau)))
                self.bar_vel = (ab * raw_bar_vel) + ((1.0 - ab) * self.bar_vel)
                self.last_bar_move_t = now
            elif (now - self.last_bar_move_t) >= 0.028:
                ab = max(0.10, min(0.85, 1.0 - math.exp(-dt / tau)))
                self.bar_vel = (1.0 - ab) * self.bar_vel

            if (bar_left >= 0 and bar_left <= 2 and self.bar_vel < 0) or (
                bar_right >= 0 and bar_right >= frame_width - 3 and self.bar_vel > 0
            ):
                # Bar menyentuh batas trek fisik: nol-kan kecepatan menabrak dinding agar tidak menahan klik dan memantul keras
                self.bar_vel = 0.0

            if is_note:
                self.fish_vel = 0.0
                self.last_fish_move_t = now
            elif fish_x != self.prev_fish_x:
                ref_ft = min(self.prev_time, self.last_fish_move_t) if self.last_fish_move_t > 0 else self.prev_time
                dt_f = max(0.004, min(0.25, now - ref_ft))
                raw_fish_vel = max(-max_vel, min(max_vel, (fish_x - self.prev_fish_x) / dt_f))
                if raw_fish_vel * self.fish_vel < 0:
                    self.fish_vel = 0.0
                af = max(0.10, min(0.85, 1.0 - math.exp(-dt_f / tau)))
                self.fish_vel = (af * raw_fish_vel) + ((1.0 - af) * self.fish_vel)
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

        def _actuate_right():
            if inverted:
                self.release()
            else:
                self.hold()

        def _actuate_left():
            if inverted:
                self.hold()
            else:
                self.release()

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

        # 2. Hitung Error Posisi & Kecepatan Relatif
        pos_error = bar_center - fish_x
        # Jika target adalah falling note yang stasioner horizontal, kecepatan target diabaikan
        rel_vel = (self.bar_vel - self.fish_vel) if not is_note else self.bar_vel

        # 3. Stopping Distance (inertia prediction via central Rod Registry)
        rod_l = str(special_rod or "").lower()
        stop_mult = get_stopping_multiplier(special_rod)
        stop_scale = getattr(config, 'STOPPING_DISTANCE_SCALE', 0.06)
        stop_dist = abs(rel_vel) * (stop_mult * stop_scale)
        if not is_note:
            stop_dist = max(stop_dist, (rel_vel * rel_vel) / 1400.0)
        if is_note and abs(pos_error) <= max(45.0, run_width * 0.30):
            stop_dist *= 1.6

        # 4. SteadyTarget (Pinions Aria Note Catching)
        note_zone = max(10.0, run_width * 0.20)
        if is_note and abs(pos_error) <= note_zone:
            self._in_ctr = False
            ctr_look = max(0.02, min(0.25, (config.KD / config.KP) if config.KP > 0 else 0.12))
            control_out = pos_error + (rel_vel * ctr_look)
            if control_out <= 0:
                _actuate_right()
            else:
                _actuate_left()
            return

        # 5. Center-Lock PWM + Integral Bias (locks fish near bar center)
        # Mengunci ikan tepat di TENGAH bar dengan pulsa klik cepat di sekitar duty ekuilibrium 0.463.
        screen_w = max(640.0, float(getattr(config, 'SCREEN_WIDTH', 1920)))
        ctr_rs = 2560.0 / screen_w
        ctr_zone_e = max(min(48.0 / ctr_rs, run_width * 0.42), 20.0 / ctr_rs)
        ctr_zone_v = 210.0 / ctr_rs
        if (not is_note and bar_left >= 0 and bar_right >= bar_left
                and abs(pos_error) <= ctr_zone_e and abs(rel_vel) <= ctr_zone_v):
            if not self._in_ctr:
                self.ctr_acc = 0.5
                self._in_ctr = True
                self._last_pwm_t = 0.0
            narrow_boost = max(1.0, min(2.4, 80.0 / max(12.0, float(run_width))))
            ctr_kp = 0.018 * ctr_rs * narrow_boost
            ctr_kd = 0.0080 * ctr_rs * (1.0 + 0.45 * (narrow_boost - 1.0))
            if 0.0 < raw_dt < 0.1:
                self.ctr_bias = max(-0.22, min(0.22, self.ctr_bias - (0.35 * ctr_kp * pos_error * raw_dt)))
            # Pada loop >100Hz: pace evaluasi PWM minimal 17ms (>1 frame 60Hz Sober)
            # agar press & release tidak pernah terjadi berdekatan di dalam 1 frame SDL/Roblox yang sama.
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

        # Pemulihan X11 hold desync (kasus Sober mengabaikan press saat transisi cepat):
        # jika tombol terdeteksi hold >= 0.35s (>= 0.75s untuk Tryhard agar rem kecepatan tinggi tidak terputus)
        # namun bar tetap meluncur menjauhi target ke arah berlawanan, lepas 1 frame untuk re-press.
        desync_wait = 0.75 if "tryhard" in rod_l else 0.22
        stuck_wrong_dir = (
            (bar_right < frame_width - 5 and pos_error > 20 and self.bar_vel >= 240.0)
            if inverted
            else (bar_left > 4 and pos_error < -20 and self.bar_vel <= -240.0)
        )
        if self.is_holding and (now - self._hold_sent_at) >= desync_wait and stuck_wrong_dir:
            self.release()
            return

        # 6. Keputusan Kontrol Pengejaran (Pursuit luar zona tengah):
        # Normal: Tahan Klik = KANAN, Lepas Klik = KIRI; Inverted (Dreambreaker >=40%): kebalikannya.
        if not is_note:
            if pos_error < -stop_dist and rel_vel <= 0:
                _actuate_right()
            elif pos_error > stop_dist and rel_vel >= 0:
                _actuate_left()
            else:
                ctr_look = max(0.12, (config.KD / config.KP) if config.KP > 0 else 0.12)
                if "tryhard" in rod_l:
                    # Rem asimetris Tryhard: gerak kiri (hold) lebih lemah (~762 px/s^2) dibanding gerak kanan (release ~907 px/s^2)
                    stop_scale_th = max(0.5, stop_mult / 3.0)
                    brake_den = (1550.0 if rel_vel >= 0 else 1320.0) / stop_scale_th
                else:
                    brake_den = 1600.0
                control_out = pos_error + (rel_vel * ctr_look) + ((rel_vel * abs(rel_vel)) / brake_den)
                if control_out <= 0:
                    _actuate_right()
                else:
                    _actuate_left()
        elif pos_error < -stop_dist:
            _actuate_right()
        elif pos_error > stop_dist:
            _actuate_left()
        else:
            ctr_look = (config.KD / config.KP) if config.KP > 0 else 0.12
            ctr_max = 0.25 if is_note else 1.50
            ctr_look = max(0.02, min(ctr_max, ctr_look))
            control_out = pos_error + (rel_vel * ctr_look)
            if control_out <= 0:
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
        # State per side: index 0 tidak digunakan, index 1 = Side 1 (Left), index 2 = Side 2 (Right)
        self.prev_f = [0.0, 0.0, 0.0]
        self.prev_b = [0.0, 0.0, 0.0]
        self.prev_t = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.b_vel = [0.0, 0.0, 0.0]
        self.down = [False, False, False]
        self.side = [0, 0, 0]
        self.acc = [0.0, 0.0, 0.0]
        self.bias = [0.0, 0.0, 0.0]

    def reset(self):
        """Mereset kondisi controller saat minigame baru dimulai."""
        self.release()
        self.prev_f = [0.0, 0.0, 0.0]
        self.prev_b = [0.0, 0.0, 0.0]
        self.prev_t = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.b_vel = [0.0, 0.0, 0.0]
        self.side = [0, 0, 0]
        self.acc = [0.0, 0.0, 0.0]
        self.bias = [0.0, 0.0, 0.0]

    def set_button(self, sd, want):
        """
        Mengatur status tombol mouse untuk side yang diberikan (BellonaSet di AHK).
        sd = 1 -> Button.left (LButton)
        sd = 2 -> Button.right (RButton)
        """
        btn = Button.left if sd == 1 else Button.right
        if want and not self.down[sd]:
            self.mouse.press(btn)
            self.down[sd] = True
        elif not want and self.down[sd]:
            self.mouse.release(btn)
            self.down[sd] = False

    def release(self):
        """Melepas kedua tombol mouse LButton dan RButton (BellonaRelease di AHK)."""
        if self.down[1]:
            self.mouse.release(Button.left)
            self.down[1] = False
        if self.down[2]:
            self.mouse.release(Button.right)
            self.down[2] = False

    def drive_side(self, sd, ok, bar_a, bar_b, fish, window_width=None, now=None):
        """
        Menghitung kontrol actuasi per-side (BellonaDrive di AHK).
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
        if self.prev_t[sd] > 0:
            dt = now - self.prev_t[sd]
            if 0.0005 < dt < 0.5:
                self.vel[sd] = self.vel[sd] * 0.4 + ((fish - self.prev_f[sd]) / dt) * 0.6
                self.b_vel[sd] = self.b_vel[sd] * 0.4 + ((bar - self.prev_b[sd]) / dt) * 0.6

        self.prev_t[sd] = now
        self.prev_f[sd] = fish
        self.prev_b[sd] = bar

        e = bar - fish
        rel = self.b_vel[sd] - self.vel[sd]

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

        self.set_button(sd, want)
        return want

    def update(self, detection_info, window_width=None, now=None):
        """
        Menjalankan BellonaDrive untuk kedua side (Side 1 dan Side 2).
        Mendukung format 'side1'/'side2' dict maupun flat 'bel_ok', 'bel_a', 'bel_b', 'bel_f'.
        Mengembalikan tuple boolean (want_side1, want_side2).
        """
        if now is None:
            now = time.perf_counter()

        if window_width is None:
            fw = detection_info.get("frame_width", 0)
            if fw > 0:
                # Lebar bar Bellona adalah 90% layar (0.95 - 0.05 = 0.90)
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
    Black Fairy ability key controller (non-blocking Shift / Space actuation).
    Holds the ability key for ~50ms asynchronously so the PD ReelController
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
        """Properti kompatibilitas untuk status tombol ditahan."""
        return self.key_held

    @space_held.setter
    def space_held(self, value):
        self.key_held = bool(value)

    def set_key(self, key):
        """Mengatur tombol kemampuan yang digunakan ('shift' atau 'space')."""
        if self.key_held:
            self.release()
        if isinstance(key, Key):
            self.ability_key = key
            if key in (Key.shift, getattr(Key, 'shift_l', Key.shift), getattr(Key, 'shift_r', Key.shift)):
                self.key_name = "shift"
            elif key == Key.space:
                self.key_name = "space"
            else:
                self.key_name = str(key)
        else:
            k_str = str(key).strip().lower()
            if "space" in k_str:
                self.ability_key = Key.space
                self.key_name = "space"
            elif "shift" in k_str:
                self.ability_key = Key.shift
                self.key_name = "shift"
            else:
                self.ability_key = getattr(Key, k_str, Key.shift)
                self.key_name = k_str

    def reset(self):
        """Mereset status controller saat minigame baru dimulai."""
        self.release()
        self.key_held = False
        self.held_key = None
        self.key_up_t = 0.0
        self.last_press_t = None
        self.press_count = 0
        self.fired_t_arr = None

    def press_key(self, key=None, hold_duration=0.05, now=None):
        """
        Menekan tombol kemampuan (down) dan menjadwalkan pelepasan (up).
        Sesuai RodKeyPress di AHK:
            SendInput, {Key down}
            RodKeyHeld := Key
            RodKeyUpT := RodNow() + 0.05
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
        """Menekan tombol Space (kompatibilitas eksplisit)."""
        return self.press_key(key=Key.space, hold_duration=hold_duration, now=now)

    def press_shift(self, hold_duration=0.05, now=None):
        """Menekan tombol Shift."""
        return self.press_key(key=Key.shift, hold_duration=hold_duration, now=now)

    def release(self):
        """Melepas tombol kemampuan jika sedang ditekan (RodKeyEnd di AHK)."""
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
        Evaluasi apakah waktu penekanan kemampuan sudah tiba (FairyFire di AHK).
        Mengembalikan (should_fire: bool, status_code: int).
        status_code: 0=menunggu, 1=tembak, 3=terlewat (missed).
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
        Mengevaluasi hasil pemindaian Black Fairy pada setiap frame minigame.
        Jika flag 'fire_key' atau 'fire_space' aktif atau kondisi waktu tiba, tekan tombol kemampuan.
        Lalu jalankan tick() untuk pelepasan non-blocking.
        Mencegah double actuation pada pendekatan yang sama dan menghindari frame drop.
        """
        curr = time.perf_counter() if now is None else now
        kms = self.key_ms if key_ms is None else key_ms

        # Periksa apakah penahanan tombol sebelumnya sudah melewati durasi hold
        self.tick(now=curr)

        if isinstance(fairy_info, dict):
            t_arr = fairy_info.get("t_arr")
            # Reset memory fired_t_arr saat needle selesai atau tidak aktif
            if not fairy_info.get("fairy_active", fairy_info.get("active", True)) or (t_arr is None and fairy_info.get("fairy_done", 0) == 0):
                self.fired_t_arr = None

            already_fired = (self.fired_t_arr is not None and t_arr is not None and abs(t_arr - self.fired_t_arr) < 0.001)

            if not self.key_held and not already_fired:
                if fairy_info.get("fire_key") or fairy_info.get("fire_space"):
                    self.press_key(hold_duration=0.05, now=curr)
                    if t_arr is not None:
                        self.fired_t_arr = t_arr
                elif t_arr is not None and fairy_info.get("fairy_done", 0) == 0:
                    # Cek langsung timing jika t_arr tersedia dan belum dieksekusi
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


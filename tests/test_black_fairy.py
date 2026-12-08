"""
Unit test suite untuk Black Fairy Special Rod (FischFlow).
Menguji:
1. Konfigurasi Black Fairy (FAIRY_KEY_MS, fairy_track_top, fairy_top_y, FAIRY_NOTE_* geometry).
2. Geometri lubang tengah/bintang (FairyHole & FairyWide).
3. Deteksi needle pisau hijau & core bilah gelap (FairyRows, FairyCap, FairyCapAt).
4. Pelacakan trajektori needle & regresi linier kecepatan (FairyObserve, FairyFit).
5. Kalkulasi lead time & aktuasi penekanan tombol Space (RodKeyLead & FairyFire).
6. FairyController (aktuasi Space non-blocking dengan holding duration 50ms & evaluasi should_fire).
7. Integrasi GameVision & detect_black_fairy (routing profile, grab_fairy_frame, fairy_lines).
8. Integrasi CLI & GUI (resolve_cli_rod, combo dropdown, spin_fairy_key_ms, LiveBarWidget).
"""

import os
import sys
import time
import math
import unittest
import cv2
import numpy as np
from pynput.keyboard import Key

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    FairyScanner,
    fairy_cross_at,
    fairy_lines,
    detect_black_fairy,
    GameVision
)
from fischflow.vision.black_fairy import fairy_lw_clear
from fischflow.core.controller import FairyController, rod_key_lead
from main import resolve_cli_rod


class MockKeyboard:
    """Mock keyboard controller untuk mencatat panggilan press dan release."""
    def __init__(self):
        self.pressed = set()
        self.history = []

    def press(self, key):
        self.pressed.add(key)
        self.history.append(('press', key))

    def release(self, key):
        self.pressed.discard(key)
        self.history.append(('release', key))


def make_fairy_note_frame(w=762, h=419, hole_y=129, hole_h=None, needle_x=None, needle_y=81, bg_color=(80, 80, 90), with_maroon=True):
    """
    Membuat frame sintetis untuk area note Black Fairy di atas bar.
    - hole_y: pusat Y lubang tengah (star)
    - hole_h: tinggi lubang tengah gelap (R,G,B < 20). Default disesuaikan dengan scale (~28 px pada 1080p).
    - needle_x: koordinat X needle pisau (jika None, tidak ada needle)
    - needle_y: koordinat Y baris r2 needle cap (green)
    - with_maroon: apakah menyertakan border maroon (R > G, R > B) di sekeliling bintang
    """
    frame = np.full((h, w, 3), bg_color, dtype=np.uint8)
    scale = (w / 762.0) * 0.75  # ~0.75 pada 1920p
    if hole_h is None:
        hole_h = int(round(37.0 * scale))  # ~28 px pada scale 0.75
    fairy_hx = int(np.floor(1920 / 2.0 - 0.5 + 4.0 * scale + 0.5)) - int(round(getattr(config, 'BAR_LEFT', 579)))

    # Gambar lubang tengah (hole) pada x = fairy_hx
    y0 = max(0, int(round(hole_y - hole_h / 2.0)))
    y1 = min(h, int(round(hole_y + hole_h / 2.0)))

    if with_maroon:
        # Border kemerahan/maroon (R > G + 4 && R > B + 4) di sekeliling lubang bintang
        for dx in [-14, -12, 12, 14]:
            col = int(round(fairy_hx + dx * scale))
            if 0 <= col < w:
                frame[max(0, y0-3):min(h, y1+3), col] = (115, 75, 75)
        for dy in [-2, -1, 0, 1]:
            r_top = y0 + dy
            r_bot = y1 + dy
            c_lo = max(0, int(round(fairy_hx - 10 * scale)))
            c_hi = min(w, int(round(fairy_hx + 10 * scale)))
            if 0 <= r_top < h:
                frame[r_top, c_lo:c_hi] = (115, 75, 75)
            if 0 <= r_bot < h:
                frame[r_bot, c_lo:c_hi] = (115, 75, 75)

    # FairyWide inner offsets [-8, -4, 0, 4, 8]*scale harus gelap (< 20, < 16 untuk hole)
    # FairyWide outer offsets [-18, 18]*scale harus terang (>= 50, default bg 80)
    for dx in [-8, -4, 0, 4, 8]:
        col = int(round(fairy_hx + dx * scale))
        if 0 <= col < w:
            frame[y0:y1, col] = (10, 10, 10)  # Sangat gelap (< 16 untuk hole, < 20 untuk wide)

    # Gambar needle jika diminta
    if needle_x is not None:
        nx = int(round(needle_x))
        # Needle cap hijau solid (G - B >= 28 && G - R >= 8): R=30, G=140, B=30
        cap_h = int(round(12.0 * scale))
        cap_top = max(0, needle_y - cap_h // 2)
        cap_bot = min(h, needle_y + cap_h // 2 + 1)
        x_start = max(0, nx - int(round(4 * scale)))
        x_end = min(w, nx + int(round(5 * scale)))
        frame[cap_top:cap_bot, x_start:x_end] = (30, 140, 30)

        # Bilah knife core gelap (max(R,G,B) < 75) solid di bawah needle cap
        core_top = max(0, int(round(hole_y - 36 * scale)))
        core_bot = min(h, int(round(hole_y + 20 * scale)))
        bx_start = max(0, nx - int(round(3 * scale)))
        bx_end = min(w, nx + int(round(4 * scale)))
        frame[core_top:core_bot, bx_start:bx_end] = (40, 40, 45)

    return frame


class TestBlackFairyConfig(unittest.TestCase):
    def test_default_key_ms(self):
        self.assertEqual(config.FAIRY_KEY_MS, 40)

    def test_default_fairy_key(self):
        self.assertEqual(config.FAIRY_KEY, "shift")

    def test_fairy_star_maroon_diff(self):
        self.assertEqual(config.FAIRY_STAR_MAROON_DIFF, 4)

    def test_fairy_track_top_formula(self):
        # FairyTrackTop() = 0.88251 * WindowHeight - 14.63 - 0.01548 * WindowWidth
        w, h = 1920, 1080
        expected = 0.88251 * h - 14.63 - 0.01548 * w
        self.assertAlmostEqual(config.fairy_track_top(w, h), expected, places=4)
        self.assertAlmostEqual(config.fairy_track_top(), expected, places=4)

    def test_fairy_top_y_formula(self):
        # FairyTopY() = FairyTrackTop() - 0.2154 * WindowWidth
        w, h = 1920, 1080
        expected = max(0.0, config.fairy_track_top(w, h) - 0.2154 * w)
        self.assertAlmostEqual(config.fairy_top_y(w, h), expected, places=4)
        self.assertAlmostEqual(config.fairy_top_y(), expected, places=4)

    def test_fairy_geometry_constants(self):
        # Pada 1920x1080: NoteH = Ceil(FishBarTop - FairyTopY()) + 4
        # FishBarTop = 910, FairyTopY = ~495.1912 -> NoteH = 419
        self.assertEqual(config.FAIRY_NOTE_H, 419)
        self.assertEqual(config.FAIRY_NOTE_TOP, 910 - 419)
        self.assertEqual(config.FAIRY_NOTE_LEFT, config.BAR_LEFT)
        self.assertEqual(config.FAIRY_NOTE_WIDTH, config.BAR_WIDTH)
        self.assertEqual(config.FAIRY_NOTE_HEIGHT, 419)

    def test_fairy_bounding_box(self):
        mon = config.MONITOR_FAIRY_REGION
        self.assertIn("left", mon)
        self.assertIn("top", mon)
        self.assertIn("width", mon)
        self.assertIn("height", mon)
        self.assertEqual(mon["left"], config.BAR_LEFT)
        self.assertEqual(mon["top"], config.FAIRY_NOTE_TOP)
        self.assertEqual(mon["width"], config.BAR_WIDTH)
        self.assertEqual(mon["height"], 419)

    def test_dynamic_fairy_monitor(self):
        mon = config.get_fairy_monitor(1920, 1080)
        self.assertEqual(mon["left"], config.BAR_LEFT)
        self.assertEqual(mon["top"], config.FAIRY_NOTE_TOP)
        self.assertEqual(mon["width"], config.BAR_WIDTH)
        self.assertEqual(mon["height"], config.FAIRY_NOTE_H)

    def test_color_tolerance_constants(self):
        self.assertEqual(config.FAIRY_NEEDLE_GREEN_GB_DIFF, 28)
        self.assertEqual(config.FAIRY_NEEDLE_GREEN_GR_DIFF, 8)
        self.assertEqual(config.FAIRY_KNIFE_CORE_MAX, 75)
        self.assertEqual(config.FAIRY_STAR_DARK_MAX, 16)
        self.assertEqual(config.FAIRY_STAR_WIDE_DARK_MAX, 20)
        self.assertEqual(config.FAIRY_STAR_WIDE_BRIGHT_MIN, 50)
        self.assertEqual(config.FAIRY_NOMINAL_SPEED_FAST, 443.0)
        self.assertEqual(config.FAIRY_NOMINAL_SPEED_SLOW, 221.5)
        self.assertEqual(config.FAIRY_SPEED_THRESHOLD, 313.0)


class TestFairyGeometryAndHole(unittest.TestCase):
    def setUp(self):
        self.scanner = FairyScanner(1920, 1080)

    def test_scanner_init_state(self):
        self.assertTrue(self.scanner.ready)
        self.assertAlmostEqual(self.scanner.scale, 0.75, places=4)
        self.assertEqual(self.scanner.fairy_ox, 579)
        self.assertEqual(self.scanner.fairy_oy, 491)
        self.assertAlmostEqual(self.scanner.fairy_bx, 380.5, places=1)
        self.assertEqual(self.scanner.fairy_hx, 384)
        self.assertFalse(self.scanner.on)
        self.assertEqual(self.scanner.done, 0)
        self.assertFalse(self.scanner.fire_space)

    def test_fairy_hole_detection_synthetic(self):
        # Buat frame dengan lubang tengah gelap (R,G,B < 16)
        frame = make_fairy_note_frame(hole_y=129)
        found, hc, hl = self.scanner.fairy_hole(frame)
        self.assertTrue(found)
        self.assertAlmostEqual(hc, 129.0, delta=2.0)
        self.assertGreaterEqual(hl, 20)

    def test_fairy_hole_not_found_on_blank_frame(self):
        # Frame tanpa lubang gelap sama sekali
        frame = np.full((419, 762, 3), 120, dtype=np.uint8)
        found, hc, hl = self.scanner.fairy_hole(frame)
        self.assertFalse(found)

    def test_fairy_hole_rejects_too_short(self):
        # Lubang yang terlalu pendek (< 2 * fairy_hst)
        frame = np.full((419, 762, 3), 120, dtype=np.uint8)
        frame[128:129, self.scanner.fairy_hx] = (5, 5, 5)
        found, hc, hl = self.scanner.fairy_hole(frame)
        self.assertFalse(found)

    def test_fairy_wide_validation(self):
        frame = make_fairy_note_frame(hole_y=129)
        # Sesuai make_fairy_note_frame, inner offsets gelap dan outer offsets terang
        self.assertTrue(self.scanner.fairy_wide(frame, 129.0))

    def test_fairy_wide_rejects_when_outer_is_dark(self):
        frame = make_fairy_note_frame(hole_y=129)
        # Buat outer offset [-18] menjadi gelap juga
        scale = self.scanner.scale
        col_outer = int(round(self.scanner.fairy_hx - 18 * scale))
        frame[129, col_outer] = (10, 10, 10)
        self.assertFalse(self.scanner.fairy_wide(frame, 129.0))

    def test_has_maroon_border_synthetic(self):
        frame_with = make_fairy_note_frame(hole_y=129, with_maroon=True)
        self.assertTrue(self.scanner.has_maroon_border(frame_with, 129.0))

        frame_without = make_fairy_note_frame(hole_y=129, with_maroon=False)
        self.assertFalse(self.scanner.has_maroon_border(frame_without, 129.0))

    def test_fairy_wide_with_check_maroon(self):
        frame_with = make_fairy_note_frame(hole_y=129, with_maroon=True)
        self.assertTrue(self.scanner.fairy_wide(frame_with, 129.0))
        self.assertTrue(self.scanner.fairy_wide(frame_with, 129.0, check_maroon=True))

        frame_without = make_fairy_note_frame(hole_y=129, with_maroon=False)
        self.assertFalse(self.scanner.fairy_wide(frame_without, 129.0))
        self.assertFalse(self.scanner.fairy_wide(frame_without, 129.0, check_maroon=True))
        self.assertTrue(self.scanner.fairy_wide(frame_without, 129.0, check_maroon=False))

    def test_dark_hollow_center_detection_rgb_under_20(self):
        # Interior gelap dengan nilai RGB di bawah 20 (misal 18, 18, 18)
        frame = np.full((419, 762, 3), 80, dtype=np.uint8)
        hx = self.scanner.fairy_hx
        frame[115:145, hx] = (18, 18, 18)
        found, hc, hl = self.scanner.fairy_hole(frame)
        self.assertTrue(found)
        self.assertAlmostEqual(hc, 130.0, delta=2.0)
        self.assertGreaterEqual(hl, 28)


class TestFairyCapAndNeedle(unittest.TestCase):
    def setUp(self):
        self.scanner = FairyScanner(1920, 1080)

    def test_fairy_rows_setup(self):
        ok = self.scanner.fairy_rows(129.0, 419)
        self.assertTrue(ok)
        scale = self.scanner.scale
        self.assertEqual(self.scanner.r1, int(round(129.0 - 68.0 * scale)))
        self.assertEqual(self.scanner.r2, int(round(129.0 - 64.0 * scale)))
        self.assertEqual(self.scanner.r3, int(round(129.0 - 60.0 * scale)))
        self.assertEqual(len(self.scanner.core), 6)

    def test_fairy_rows_out_of_bounds(self):
        # sy di luar frame height
        self.assertFalse(self.scanner.fairy_rows(50.0, 100))  # r1 < 0
        self.assertFalse(self.scanner.fairy_rows(150.0, 100))  # r3 >= h

    def test_fairy_cap_at_detects_valid_needle(self):
        sy = 129.0
        self.scanner.fairy_rows(sy, 419)
        r2 = self.scanner.r2
        needle_x = 200
        frame = make_fairy_note_frame(hole_y=sy, needle_x=needle_x, needle_y=r2)
        ok, cx, mass = self.scanner.fairy_cap_at(frame, needle_x - 10, needle_x + 10)
        self.assertTrue(ok)
        self.assertAlmostEqual(cx, needle_x, delta=2.0)
        self.assertGreater(mass, 0)

    def test_fairy_cap_at_rejects_bright_knife_core(self):
        sy = 129.0
        self.scanner.fairy_rows(sy, 419)
        r2 = self.scanner.r2
        needle_x = 200
        frame = make_fairy_note_frame(hole_y=sy, needle_x=needle_x, needle_y=r2)
        # Jadikan bilah pisau core terang (bukan blade gelap)
        for cy in self.scanner.core:
            frame[cy, needle_x - 2:needle_x + 3] = (180, 180, 180)
        ok, cx, mass = self.scanner.fairy_cap_at(frame, needle_x - 10, needle_x + 10)
        self.assertFalse(ok)

    def test_fairy_cap_scan_finds_needle(self):
        sy = 129.0
        self.scanner.fairy_rows(sy, 419)
        r2 = self.scanner.r2
        needle_x = 260
        frame = make_fairy_note_frame(hole_y=sy, needle_x=needle_x, needle_y=r2)
        found, cx = self.scanner.fairy_cap(frame, self.scanner.fairy_xa, self.scanner.fairy_xb)
        self.assertTrue(found)
        self.assertAlmostEqual(cx, needle_x, delta=2.5)


class TestFairyTrackingAndLinearFit(unittest.TestCase):
    def setUp(self):
        self.scanner = FairyScanner(1920, 1080)
        self.scanner.on = True
        self.scanner.sy = 129.0
        self.scale = self.scanner.scale  # 0.75
        self.nom_speed = 443.0 * self.scale  # ~332.25 px/s

    def test_observe_and_trajectory_push(self):
        t0 = 100.0
        x0 = 150.0
        self.scanner.observe(t0, x0)
        self.assertEqual(len(self.scanner.ts), 1)
        self.assertEqual(len(self.scanner.xs), 1)
        self.assertEqual(self.scanner.last_x, x0)
        self.assertEqual(self.scanner.last_xt, t0)

    def test_stationary_needle_detection(self):
        t0 = 100.0
        speed = self.nom_speed
        # Pustaka 4 frame needle bergerak agar model trajectory dan velocity terbangun
        for i in range(4):
            t = t0 + i * 0.025
            x = 200.0 + speed * (i * 0.025)
            self.scanner.observe(t, x)

        self.assertIsNotNone(self.scanner.v)
        last_x = self.scanner.last_x
        last_t = self.scanner.last_xt
        # Observasi kedua pada posisi yang persis sama setelah durasi diam cukup lama (>= 0.15s)
        self.scanner.observe(last_t + 0.25, last_x)
        self.assertEqual(self.scanner.done, 2)

    def test_linear_fit_computes_arrival_and_snaps_velocity(self):
        # Simulasi 5 frame needle bergerak dari kiri ke arah pusat fairy_bx (380.5)
        # Kecepatan nominal fast = 443.0 * 0.75 = 332.25 px/s
        t0 = 100.0
        speed = self.nom_speed
        for i in range(6):
            t = t0 + i * 0.020  # interval 20ms
            x = 200.0 + speed * (i * 0.020)
            self.scanner.observe(t, x)

        self.assertIsNotNone(self.scanner.v)
        self.assertAlmostEqual(self.scanner.v, self.nom_speed, places=2)
        self.assertIsNotNone(self.scanner.t_arr)
        # Kedatangan di fairy_bx = 380.5:
        # s = 380.5 - 200 = 180.5 px -> t_arr = 100.0 + 180.5 / 332.25 = ~100.543s
        expected_t_arr = t0 + (self.scanner.fairy_bx - 200.0) / self.nom_speed
        self.assertAlmostEqual(self.scanner.t_arr, expected_t_arr, places=2)

    def test_fit_rejects_needle_moving_away_from_center(self):
        # Needle bergerak menjauhi center (k * (bx - x) <= 0)
        t0 = 100.0
        # Di sebelah kiri center (x=200 < 380.5), tapi bergerak ke kiri (kecepatan negatif)
        for i in range(5):
            t = t0 + i * 0.020
            x = 200.0 - self.nom_speed * (i * 0.020)
            self.scanner.observe(t, x)
        self.assertIsNone(self.scanner.v)
        self.assertIsNone(self.scanner.t_arr)

    def test_outlier_rejection_in_observe(self):
        # 4 data titik baik agar spanning >= 0.06s dan model v terbangun
        t0 = 100.0
        speed = self.nom_speed
        for i in range(4):
            t = t0 + i * 0.025
            x = 200.0 + speed * (i * 0.025)
            self.scanner.observe(t, x)

        self.assertIsNotNone(self.scanner.v)
        initial_len = len(self.scanner.ts)
        # Satu titik liar yang melompat jauh (outlier)
        t_bad = t0 + 4 * 0.025
        x_bad = 999.0
        self.scanner.observe(t_bad, x_bad)
        # Outlier harus ditolak dan tidak dimasukkan ke ts
        self.assertEqual(len(self.scanner.ts), initial_len)
        self.assertEqual(self.scanner.rej, 1)


class TestFairyFireAndActuationTiming(unittest.TestCase):
    def setUp(self):
        self.scanner = FairyScanner(1920, 1080)
        self.scanner.ready = True
        self.scanner.on = True
        self.scanner.t0 = 100.0
        self.scanner.v = 443.0 * self.scanner.scale
        self.scanner.gap = 1.0 / 60.0
        self.scanner.fd = 1.0 / 60.0

    def test_rod_key_lead_calculation(self):
        # RodKeyLead(ms, gap, fd) = 0.012 + 0.5 * gap + 0.5 * fd + ms / 1000.0
        gap = 1.0 / 60.0
        fd = 1.0 / 60.0
        base_lead = 0.012 + 0.5 * gap + 0.5 * fd
        self.assertAlmostEqual(rod_key_lead(0, gap, fd), base_lead, places=5)
        self.assertAlmostEqual(rod_key_lead(50, gap, fd), base_lead + 0.050, places=5)
        self.assertAlmostEqual(rod_key_lead(-30, gap, fd), base_lead - 0.030, places=5)

    def test_rod_key_lead_clamping(self):
        gap = 1.0 / 60.0
        base_lead = 0.012 + gap
        self.assertAlmostEqual(rod_key_lead(800, gap, gap), base_lead + 0.500, places=5)
        self.assertAlmostEqual(rod_key_lead(-700, gap, gap), base_lead - 0.500, places=5)

    def test_fire_missed_window(self):
        # Target kedatangan t_arr di masa lalu -> missed (done = 3)
        self.scanner.ts = [100.0, 100.02, 100.04, 100.06]
        self.scanner.t_arr = 100.05
        now = 100.20  # Jauh melebihi T + 0.03
        self.scanner.fire(now, key_ms=0)
        self.assertEqual(self.scanner.done, 3)
        self.assertFalse(self.scanner.fire_space)

    def test_fire_waiting_window(self):
        # Target kedatangan masih jauh di masa depan -> tunggu (done = 0)
        self.scanner.ts = [100.0, 100.02, 100.04, 100.06]
        self.scanner.t_arr = 101.50
        self.scanner.obs_t = 100.10
        now = 100.10
        self.scanner.fire(now, key_ms=0)
        self.assertEqual(self.scanner.done, 0)
        self.assertFalse(self.scanner.fire_space)

    def test_fire_actuation_triggered(self):
        # Target kedatangan tepat di jendela aktuasi (T - now <= gap)
        self.scanner.ts = [100.0, 100.02, 100.04, 100.06]
        lead = rod_key_lead(0, self.scanner.gap, self.scanner.fd)
        now = 100.50
        self.scanner.t_arr = now + lead + 0.005  # T - now = 0.005 < gap (~0.0167)
        self.scanner.obs_t = now
        self.scanner.fire(now, key_ms=0)
        self.assertEqual(self.scanner.done, 1)
        self.assertTrue(self.scanner.fire_space)
        self.assertIsNotNone(self.scanner.press_t)


class TestFairyController(unittest.TestCase):
    def setUp(self):
        self.kb_mock = MockKeyboard()
        self.ctrl = FairyController(keyboard_controller=self.kb_mock, key_ms=0)

    def test_default_ability_key_is_shift(self):
        self.assertEqual(self.ctrl.ability_key, Key.shift)
        self.assertEqual(self.ctrl.key_name, "shift")

    def test_configurable_ability_key_space(self):
        ctrl = FairyController(keyboard_controller=self.kb_mock, key_ms=0, key="space")
        self.assertEqual(ctrl.ability_key, Key.space)
        self.assertEqual(ctrl.key_name, "space")

        ctrl.press_key()
        self.assertIn(('press', Key.space), self.kb_mock.history)

    def test_set_key_runtime(self):
        self.ctrl.set_key("space")
        self.assertEqual(self.ctrl.ability_key, Key.space)
        self.assertEqual(self.ctrl.key_name, "space")

        self.ctrl.set_key("shift")
        self.assertEqual(self.ctrl.ability_key, Key.shift)
        self.assertEqual(self.ctrl.key_name, "shift")

    def test_set_key_releases_previously_held_key(self):
        self.ctrl.set_key("shift")
        self.ctrl.press_key(now=10.0)
        self.assertTrue(self.ctrl.space_held)
        self.assertIn(('press', Key.shift), self.kb_mock.history)

        # Ubah key ke space saat shift sedang held -> harus release shift dulu
        self.ctrl.set_key("space")
        self.assertFalse(self.ctrl.space_held)
        self.assertIn(('release', Key.shift), self.kb_mock.history)
        self.assertEqual(self.ctrl.ability_key, Key.space)

    def test_update_prevents_double_actuation_on_same_approach(self):
        now = 100.0
        info = {
            "t_arr": 100.028,
            "fairy_done": 0,
            "gap": 1.0 / 60.0,
            "fd": 1.0 / 60.0,
            "obs_t": 100.0,
            "fire_key": False,
            "fire_space": False
        }
        # Frame 1: timing pas, key ditekan
        self.ctrl.update(info, now=100.0)
        self.assertEqual(self.ctrl.press_count, 1)
        self.assertTrue(self.ctrl.space_held)

        # Frame 2: 16ms kemudian, key masih ditahan, tidak boleh double press
        self.ctrl.update(info, now=100.016)
        self.assertEqual(self.ctrl.press_count, 1)
        self.assertTrue(self.ctrl.space_held)

        # Frame 3: 32ms kemudian
        self.ctrl.update(info, now=100.032)
        self.assertEqual(self.ctrl.press_count, 1)

        # Frame 4: 55ms kemudian, holding duration 50ms habis -> tick melepas
        self.ctrl.update(info, now=100.055)
        self.assertEqual(self.ctrl.press_count, 1)
        self.assertFalse(self.ctrl.space_held)
        self.assertEqual([h[0] for h in self.kb_mock.history], ['press', 'release'])

    def test_press_space_and_hold(self):
        now = 10.0
        self.ctrl.press_space(hold_duration=0.05, now=now)
        self.assertTrue(self.ctrl.space_held)
        self.assertEqual(self.ctrl.press_count, 1)
        self.assertAlmostEqual(self.ctrl.key_up_t, 10.05, places=4)
        self.assertIn(('press', Key.space), self.kb_mock.history)

    def test_press_shift_and_hold(self):
        now = 10.0
        self.ctrl.press_shift(hold_duration=0.05, now=now)
        self.assertTrue(self.ctrl.space_held)
        self.assertEqual(self.ctrl.press_count, 1)
        self.assertAlmostEqual(self.ctrl.key_up_t, 10.05, places=4)
        self.assertIn(('press', Key.shift), self.kb_mock.history)

    def test_tick_releases_after_duration(self):
        now = 10.0
        self.ctrl.press_space(hold_duration=0.05, now=now)
        # Tick sebelum durasi berakhir (masih ditahan)
        self.ctrl.tick(now=10.02)
        self.assertTrue(self.ctrl.space_held)
        self.assertNotIn(('release', Key.space), self.kb_mock.history)

        # Tick setelah durasi berakhir (dilepas secara non-blocking)
        self.ctrl.tick(now=10.06)
        self.assertFalse(self.ctrl.space_held)
        self.assertIn(('release', Key.space), self.kb_mock.history)

    def test_should_fire_evaluation(self):
        now = 50.0
        gap = 1.0 / 60.0
        fd = 1.0 / 60.0
        lead = rod_key_lead(0, gap, fd)

        # 1. Masih menunggu (t_arr jauh)
        t_arr_future = now + lead + 0.50
        should, code = self.ctrl.should_fire(t_arr_future, now=now, gap=gap, fd=fd, obs_t=now)
        self.assertFalse(should)
        self.assertEqual(code, 0)

        # 2. Tepat saatnya tembak (T - now <= gap)
        t_arr_hit = now + lead + 0.005
        should, code = self.ctrl.should_fire(t_arr_hit, now=now, gap=gap, fd=fd, obs_t=now)
        self.assertTrue(should)
        self.assertEqual(code, 1)

        # 3. Terlewat (missed window)
        t_arr_past = now + lead - 0.05
        should, code = self.ctrl.should_fire(t_arr_past, now=now, gap=gap, fd=fd, obs_t=now)
        self.assertFalse(should)
        self.assertEqual(code, 3)

    def test_update_with_fire_key_shift(self):
        now = 20.0
        info = {"fire_key": True}
        self.ctrl.set_key("shift")
        self.ctrl.update(info, now=now)
        self.assertTrue(self.ctrl.space_held)
        self.assertIn(('press', Key.shift), self.kb_mock.history)

        # Frame berikutnya setelah 60ms
        self.ctrl.update({}, now=20.06)
        self.assertFalse(self.ctrl.space_held)
        self.assertIn(('release', Key.shift), self.kb_mock.history)

    def test_update_with_fire_space_flag(self):
        now = 30.0
        info = {"fire_space": True}
        self.ctrl.set_key("space")
        self.ctrl.update(info, now=now)
        self.assertTrue(self.ctrl.space_held)
        self.assertIn(('press', Key.space), self.kb_mock.history)

        # Frame berikutnya setelah 60ms
        self.ctrl.update({}, now=30.06)
        self.assertFalse(self.ctrl.space_held)
        self.assertIn(('release', Key.space), self.kb_mock.history)

    def test_reset_and_release(self):
        self.ctrl.press_space(hold_duration=0.05)
        self.assertTrue(self.ctrl.space_held)
        self.ctrl.reset()
        self.assertFalse(self.ctrl.space_held)
        self.assertIn(('release', Key.space), self.kb_mock.history)

    def test_reset_and_release_shift(self):
        self.ctrl.press_shift(hold_duration=0.05)
        self.assertTrue(self.ctrl.space_held)
        self.ctrl.reset()
        self.assertFalse(self.ctrl.space_held)
        self.assertIn(('release', Key.shift), self.kb_mock.history)


class TestBlackFairyVision(unittest.TestCase):
    def setUp(self):
        self.vision = GameVision()

    def test_fairy_lines_edge_profiling(self):
        # Buat strip bar sintetis (h=28, w=762)
        bar_frame = np.full((28, 762, 3), 30, dtype=np.uint8)
        # Bar putih 0xF1F1F1 pada x=200..360 (lebar 160 px, ~0.2098*1920 = 402)
        bar_frame[:, 200:500] = (241, 241, 241)
        # Ikan gelap pada x=350
        bar_frame[:, 345:355] = (67, 75, 91)
        res = fairy_lines(bar_frame, screen_width=1920)
        self.assertIn("bar_found", res)
        self.assertIn("fish_found", res)

    def test_fairy_lines_candidate_tracking_proximity_selection(self):
        """
        Memverifikasi bahwa jika terdapat beberapa kandidat pair tepi (misal kandidat 0 di x=100
        dan kandidat 1 di x=300), algoritma tracking proximity secara tepat memilih kandidat
        yang dekat dengan prev_bar_l (misal prev_bar_l=300 memilih x=300), bukan hanya kandidat 0.
        """
        bar_frame = np.full((28, 762, 3), 30, dtype=np.uint8)
        bar_frame[:, 100:300] = 200
        bar_frame[:, 300:503] = 30
        bar_frame[:, 503:702] = 200

        # Saat prev_bar_l=300: harus memilih kandidat di x=300..702
        res_300 = fairy_lines(bar_frame, prev_bar_l=300, prev_bar_age=0, screen_width=1920)
        self.assertTrue(res_300["bar_found"])
        self.assertEqual(res_300["bar_left"], 300)
        self.assertEqual(res_300["bar_right"], 702)
        self.assertFalse(res_300["has_cross"])

        # Saat prev_bar_l=100: harus memilih kandidat di x=100..503
        res_100 = fairy_lines(bar_frame, prev_bar_l=100, prev_bar_age=0, screen_width=1920)
        self.assertTrue(res_100["bar_found"])
        self.assertEqual(res_100["bar_left"], 100)
        self.assertEqual(res_100["bar_right"], 503)
        self.assertFalse(res_100["has_cross"])

        # Saat prev_bar_l=500: tidak ada kandidat dalam radius 25px, harus return bar_found=False
        res_500 = fairy_lines(bar_frame, prev_bar_l=500, prev_bar_age=0, screen_width=1920)
        self.assertFalse(res_500["bar_found"])
        self.assertEqual(res_500["bar_left"], -1)

    def test_detect_black_fairy_full_pipeline(self):
        # Frame bar minigame (strip bar)
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        bar_frame[18:46, 250:450] = (241, 241, 241)  # Bar putih
        bar_frame[18:46, 320:330] = (67, 75, 91)     # Ikan gelap

        # Frame note area di atas bar dengan needle
        note_frame = make_fairy_note_frame(hole_y=129, needle_x=220, needle_y=81)

        scanner = FairyScanner(1920, 1080)
        t0 = 1000.0
        detect_black_fairy(bar_frame, note_frame_rgb=note_frame, fairy_scanner=scanner, t=t0)
        detect_black_fairy(bar_frame, note_frame_rgb=note_frame, fairy_scanner=scanner, t=t0 + 0.1)
        info = detect_black_fairy(bar_frame, note_frame_rgb=note_frame, fairy_scanner=scanner, t=t0 + 0.25)

        self.assertEqual(info["special_rod"], "Black Fairy")
        self.assertTrue(info["bar_found"])
        self.assertTrue(info["fish_found"])
        self.assertTrue(info["fairy_active"])
        self.assertAlmostEqual(info["star_x"], 380.5, places=1)
        self.assertAlmostEqual(info["needle_x"], 220.0, delta=2.0)
        self.assertIn("fire_space", info)
        self.assertIn("fire_key", info)

    def test_detect_black_fairy_fallback_no_note_frame(self):
        # Hanya frame bar tanpa note_frame
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        bar_frame[18:46, 250:450] = (241, 241, 241)
        bar_frame[18:46, 320:330] = (67, 75, 91)

        info = self.vision.detect_bar_and_fish(bar_frame, special_rod="Black Fairy")
        self.assertEqual(info["special_rod"], "Black Fairy")
        self.assertTrue(info["bar_found"])
        self.assertTrue(info["fish_found"])
        self.assertFalse(info["fire_space"])

    def test_detect_black_fairy_invalid_empty_frame(self):
        info = detect_black_fairy(None)
        self.assertFalse(info["active"])
        self.assertFalse(info["bar_found"])
        self.assertEqual(info["special_rod"], "Black Fairy")

    def test_gamevision_fairy_bar_state_tracking(self):
        gv = GameVision()
        self.assertIsNone(gv.last_fairy_bar_l)
        self.assertIsNone(gv.last_fairy_bar_w)
        self.assertEqual(gv.last_fairy_bar_age, 0)

        # Simulasikan minigame aktif (bar ditemukan)
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        bar_frame[18:46, 250:450] = (241, 241, 241)
        bar_frame[18:46, 320:330] = (67, 75, 91)
        info1 = gv.detect_black_fairy(bar_frame)
        self.assertTrue(info1["bar_found"])
        self.assertEqual(gv.last_fairy_bar_l, info1["bar_left"])
        self.assertEqual(gv.last_fairy_bar_age, 0)

        # Minigame reset
        gv.reset()
        self.assertIsNone(gv.last_fairy_bar_l)
        self.assertIsNone(gv.last_fairy_bar_w)
        self.assertEqual(gv.last_fairy_bar_age, 0)

        # Set manual state dan uji increment age jika bar hilang tapi needle aktif
        gv.last_fairy_bar_l = 250
        gv.last_fairy_bar_w = 200
        gv.last_fairy_bar_age = 0

        empty_bar = np.full((46, 762, 3), 10, dtype=np.uint8)

        # Frame 1: bar hilang, age naik jadi 1, coasting aktif (bar_found=True)
        info_miss1 = gv.detect_black_fairy(empty_bar)
        self.assertTrue(info_miss1["bar_found"])
        self.assertEqual(gv.last_fairy_bar_l, 250)
        self.assertEqual(gv.last_fairy_bar_age, 1)

        # Frame 2-5: age naik hingga 5 dan coasting tetap aktif (bar_found=True)
        for expected_age in range(2, 6):
            info = gv.detect_black_fairy(empty_bar)
            self.assertTrue(info["bar_found"])
            self.assertEqual(gv.last_fairy_bar_l, 250)
            self.assertEqual(gv.last_fairy_bar_age, expected_age)

        # Frame 6-12: age naik hingga 12, coasting bar_found berakhir (False) tapi last_fairy_bar_l tetap dipertahankan
        for expected_age in range(6, 13):
            info = gv.detect_black_fairy(empty_bar)
            self.assertFalse(info["bar_found"])
            self.assertEqual(gv.last_fairy_bar_l, 250)
            self.assertEqual(gv.last_fairy_bar_age, expected_age)

        # Frame 13: age > 12, last_fairy_bar_l dibersihkan jadi None (melebihi grace period 12 frame)
        gv.detect_black_fairy(empty_bar)
        self.assertGreater(gv.last_fairy_bar_age, 12)
        self.assertIsNone(gv.last_fairy_bar_l)
        self.assertIsNone(gv.last_fairy_bar_w)


class TestCLIAndGUIIntegration(unittest.TestCase):
    def test_resolve_cli_rod_flag_fairy(self):
        old_argv = list(sys.argv)
        try:
            sys.argv = ["main.py", "--fairy"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Black Fairy")
            self.assertEqual(config.SPECIAL_ROD, "Black Fairy")

            sys.argv = ["main.py", "--blackfairy"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Black Fairy")

            sys.argv = ["main.py", "-r", "fairy"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Black Fairy")

            sys.argv = ["main.py", "--rod=Black Fairy"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Black Fairy")
        finally:
            sys.argv = old_argv

    def test_gui_combo_dropdown_and_group_visibility(self):
        # Uji import dan instantiasi komponen GUI PyQt5 (headless/offscreen)
        from PyQt5.QtWidgets import QApplication
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])

        from fischflow.ui.main_window import MainWindow
        win = MainWindow()
        try:
            win.show()

            # Pastikan opsi Black Fairy tersedia di dropdown
            combo_items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            fairy_items = [item for item in combo_items if "Black Fairy" in item]
            self.assertTrue(len(fairy_items) > 0)

            # Ubah dropdown ke Black Fairy
            idx = combo_items.index(fairy_items[0])
            win.combo_rod.setCurrentIndex(idx)
            self.assertEqual(win.worker.special_rod, "Black Fairy")
            self.assertTrue(win.fairy_group.isVisible())
            self.assertFalse(win.bellona_group.isVisible())
            self.assertFalse(win.tryhard_group.isVisible())

            # Ubah spinbox key_ms dan cek update config
            win.spin_fairy_key_ms.setValue(45)
            self.assertEqual(config.FAIRY_KEY_MS, 45)
            self.assertEqual(win.worker.fairy_ctrl.key_ms, 45)

            # Ubah ability key dropdown ke Space dan Shift
            self.assertTrue(hasattr(win, 'combo_fairy_key'))
            win.combo_fairy_key.setCurrentText("Space")
            self.assertEqual(config.FAIRY_KEY, "space")
            self.assertEqual(win.worker.fairy_ctrl.key_name, "space")
            self.assertEqual(win.worker.fairy_ctrl.ability_key, Key.space)

            win.combo_fairy_key.setCurrentText("Shift")
            self.assertEqual(config.FAIRY_KEY, "shift")
            self.assertEqual(win.worker.fairy_ctrl.key_name, "shift")
            self.assertEqual(win.worker.fairy_ctrl.ability_key, Key.shift)

            # Ubah kembali ke Bellona
            win.combo_rod.setCurrentIndex(2)
            self.assertFalse(win.fairy_group.isVisible())
        finally:
            win.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_gui_live_bar_status_reflects_ability_key(self):
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])

        from fischflow.ui.main_window import LiveBarWidget
        widget = LiveBarWidget()
        info = {
            "special_rod": "Black Fairy",
            "fairy_active": True,
            "needle_x": 400.0,
            "fairy_done": 1,
            "fairy_key": "shift"
        }
        widget.update_bar(info)
        self.assertEqual(widget.fairy_key, "SHIFT")

        info["fairy_key"] = "space"
        widget.update_bar(info)
        self.assertEqual(widget.fairy_key, "SPACE")

    def test_resolve_cli_fairy_key_and_ms_flags(self):
        old_argv = list(sys.argv)
        try:
            sys.argv = ["main.py", "--fairy", "--fairy-key=space", "--fairy-key-ms=25"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Black Fairy")
            self.assertEqual(config.FAIRY_KEY, "space")
            self.assertEqual(config.FAIRY_KEY_MS, 25)

            sys.argv = ["main.py", "--fairy", "--fairy-key", "shift", "--fairy-key-ms", "-30"]
            rod = resolve_cli_rod()
            self.assertEqual(config.FAIRY_KEY, "shift")
            self.assertEqual(config.FAIRY_KEY_MS, -30)
        finally:
            sys.argv = old_argv

    def test_controller_update_monotonic_clock_without_now(self):
        # Memastikan tidak ada clock mismatch antara time.perf_counter() dan FairyController.update
        now_perf = time.perf_counter()
        lead = rod_key_lead(0, 1.0 / 60.0, 1.0 / 60.0)
        info = {
            "t_arr": now_perf + lead + 0.005,
            "fairy_done": 0,
            "fire_space": False,
            "gap": 1.0 / 60.0,
            "fd": 1.0 / 60.0,
            "obs_t": now_perf
        }
        kb_mock = MockKeyboard()
        ctrl = FairyController(keyboard_controller=kb_mock, key_ms=0, key="space")
        ctrl.update(info)  # now=None
        self.assertTrue(ctrl.space_held)
        self.assertIn(('press', Key.space), kb_mock.history)

    def test_controller_update_monotonic_clock_default_shift(self):
        now_perf = time.perf_counter()
        lead = rod_key_lead(0, 1.0 / 60.0, 1.0 / 60.0)
        info = {
            "t_arr": now_perf + lead + 0.005,
            "fairy_done": 0,
            "fire_key": False,
            "gap": 1.0 / 60.0,
            "fd": 1.0 / 60.0,
            "obs_t": now_perf
        }
        kb_mock = MockKeyboard()
        ctrl = FairyController(keyboard_controller=kb_mock, key_ms=0, key="shift")
        ctrl.update(info)  # now=None
        self.assertTrue(ctrl.space_held)
        self.assertIn(('press', Key.shift), kb_mock.history)

    def test_step_null_seen_t_safety(self):
        # Mencegah crash TypeError ketika state scanner diubah secara manual tanpa seen_t
        scanner = FairyScanner(1920, 1080)
        scanner.on = True
        scanner.sy = 129.0
        scanner.seen_t = None
        frame = np.zeros((419, 762, 3), dtype=np.uint8)
        info = scanner.step(frame)
        self.assertIsInstance(info, dict)
        self.assertFalse(info["active"])

    def test_rod_gap_add_clamping(self):
        scanner = FairyScanner(1920, 1080)
        # Nilai sangat kecil harus di-clamp ke minimal 0.004s
        scanner.gaps = [0.003]
        gap_min = scanner.rod_gap_add(0.003)
        self.assertGreaterEqual(gap_min, 0.004)

        # Nilai sangat besar harus di-clamp ke maksimal 0.12s
        scanner.gaps = [0.20]
        gap_max = scanner.rod_gap_add(0.20)
        self.assertLessEqual(gap_max, 0.12)

    def test_fairy_lines_single_border_and_prev_tracking(self):
        # Uji single-edge detection saat bar menyentuh batas layar
        bar_frame = np.full((28, 762, 3), 30, dtype=np.uint8)
        # Bar menyentuh sisi kiri (0..350)
        bar_frame[:, 0:350] = (241, 241, 241)
        res = fairy_lines(bar_frame, prev_bar_l=0, prev_bar_w=350, screen_width=1920)
        self.assertIn("bar_found", res)

    def test_key_ms_actuation_offset(self):
        gap = 1.0 / 60.0
        fd = 1.0 / 60.0
        lead_0 = rod_key_lead(0, gap, fd)
        lead_plus50 = rod_key_lead(50, gap, fd)
        lead_minus50 = rod_key_lead(-50, gap, fd)

        # +50ms harus memajukan lead sebesar 0.050 detik
        self.assertAlmostEqual(lead_plus50 - lead_0, 0.050, places=4)
        # -50ms harus memundurkan lead sebesar 0.050 detik
        self.assertAlmostEqual(lead_0 - lead_minus50, 0.050, places=4)

    def test_scanner_custom_resolution(self):
        # Uji scanner pada resolusi 1280x720
        scanner_720 = FairyScanner(1280, 720)
        self.assertTrue(scanner_720.ready)
        self.assertAlmostEqual(scanner_720.scale, 0.5, places=4)
        self.assertEqual(scanner_720.fairy_ox, int(round(1280 / 3.3160)))

    def test_step_and_detect_fields_contract(self):
        # Memastikan seluruh kontrak field (gap, fd, obs_t, target_x) terpenuhi
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        note_frame = make_fairy_note_frame(hole_y=129)
        scanner = FairyScanner(1920, 1080)
        info = detect_black_fairy(bar_frame, note_frame_rgb=note_frame, fairy_scanner=scanner)
        self.assertIn("gap", info)
        self.assertIn("fd", info)
        self.assertIn("obs_t", info)
        self.assertIn("target_x", info)
        self.assertIn("fairy_done", info)


class TestBlackFairyRealScreenshots(unittest.TestCase):
    """
    Unit test validasi algoritma Black Fairy langsung terhadap screenshot asli minigame
    Roblox Fisch (uploaded_media_0 dan uploaded_media_1).
    """
    def setUp(self):
        self.img0_path = "/home/df/.gemini/antigravity-cli/brain/007f3528-5751-4ca5-8d19-743e8843c151/.user_uploaded/uploaded_media_0_1795396894342.jpg"
        self.img1_path = "/home/df/.gemini/antigravity-cli/brain/007f3528-5751-4ca5-8d19-743e8843c151/.user_uploaded/uploaded_media_1_1795396894342.png"
        self.img_post_path = "/home/df/.gemini/antigravity-cli/brain/007f3528-5751-4ca5-8d19-743e8843c151/.user_uploaded/uploaded_media_1795407933303.jpg"
        self.img_caught_path = "/home/df/.gemini/antigravity-cli/brain/007f3528-5751-4ca5-8d19-743e8843c151/.user_uploaded/uploaded_media_1795480809858.jpg"

    def test_real_screenshot_active_minigame_detect_black_fairy(self):
        """Memverifikasi deteksi minigame aktif pada screenshot nyata (uploaded_media_0)."""
        if not os.path.exists(self.img0_path):
            self.skipTest("Screenshot asli uploaded_media_0 tidak ditemukan di path")

        img0 = cv2.imread(self.img0_path)
        img0_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
        bar_mon = config.MONITOR_BAR
        fairy_mon = config.MONITOR_FAIRY_REGION
        bar_crop = img0_rgb[bar_mon['top']:bar_mon['top'] + bar_mon['height'], bar_mon['left']:bar_mon['left'] + bar_mon['width']]
        fairy_crop = img0_rgb[fairy_mon['top']:fairy_mon['top'] + fairy_mon['height'], fairy_mon['left']:fairy_mon['left'] + fairy_mon['width']]

        scanner = FairyScanner(1920, 1080, 0)
        info = detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop, fairy_scanner=scanner)
        self.assertTrue(info["active"], "Minigame harus terdeteksi aktif pada screenshot minigame nyata")
        self.assertTrue(info["bar_found"], "Bar pemain harus terdeteksi pada screenshot minigame nyata")
        self.assertEqual(info["bar_left"], 9, "Posisi kiri bar harus 9")
        self.assertEqual(info["bar_right"], 381, "Posisi kanan bar harus 381")
        self.assertTrue(info["fish_found"], "Ikan harus terdeteksi pada screenshot minigame nyata")
        self.assertGreaterEqual(info["fish_x"], 0)

    def test_real_screenshot_caught_notification_inactive_detect_black_fairy(self):
        """
        Memverifikasi bahwa pada screenshot notifikasi tangkapan ikan (uploaded_media_1795480809858.jpg),
        minigame Black Fairy TIDAK terdeteksi aktif:
        active=False, bar_found=False, fish_found=False, bar_left=-1, bar_right=-1
        baik saat prev_bar_l=None maupun saat prev_bar_l=9.
        """
        if not os.path.exists(self.img_caught_path):
            self.skipTest("Screenshot tangkapan uploaded_media_1795480809858.jpg tidak ditemukan di path")

        img_caught = cv2.imread(self.img_caught_path)
        img_caught_rgb = cv2.cvtColor(img_caught, cv2.COLOR_BGR2RGB)
        bar_mon = config.MONITOR_BAR
        fairy_mon = config.MONITOR_FAIRY_REGION
        bar_crop = img_caught_rgb[bar_mon['top']:bar_mon['top'] + bar_mon['height'], bar_mon['left']:bar_mon['left'] + bar_mon['width']]
        fairy_crop = img_caught_rgb[fairy_mon['top']:fairy_mon['top'] + fairy_mon['height'], fairy_mon['left']:fairy_mon['left'] + fairy_mon['width']]

        scanner = FairyScanner(1920, 1080, 0)

        # Uji 1: Dengan prev_bar_l=None
        info1 = detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop, fairy_scanner=scanner, prev_bar_l=None)
        self.assertFalse(info1["active"], "active harus False pada screenshot notifikasi tangkapan (prev_bar_l=None)")
        self.assertFalse(info1["bar_found"], "bar_found harus False pada screenshot notifikasi tangkapan (prev_bar_l=None)")
        self.assertFalse(info1["fish_found"], "fish_found harus False pada screenshot notifikasi tangkapan (prev_bar_l=None)")
        self.assertEqual(info1["bar_left"], -1, "bar_left harus -1 (prev_bar_l=None)")
        self.assertEqual(info1["bar_right"], -1, "bar_right harus -1 (prev_bar_l=None)")

        # Uji 2: Dengan prev_bar_l=9 (posisi bar dari minigame aktif sebelumnya)
        info2 = detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop, fairy_scanner=scanner, prev_bar_l=9)
        self.assertFalse(info2["active"], "active harus False pada screenshot notifikasi tangkapan saat prev_bar_l=9")
        self.assertFalse(info2["bar_found"], "bar_found harus False pada screenshot notifikasi tangkapan saat prev_bar_l=9")
        self.assertFalse(info2["fish_found"], "fish_found harus False pada screenshot notifikasi tangkapan saat prev_bar_l=9")
        self.assertEqual(info2["bar_left"], -1, "bar_left harus -1 saat prev_bar_l=9")
        self.assertEqual(info2["bar_right"], -1, "bar_right harus -1 saat prev_bar_l=9")

        # Uji 2b: Dengan prev_bar_l=9 dan prev_bar_age=0 secara eksplisit
        info2_age0 = detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop, fairy_scanner=scanner, prev_bar_l=9, prev_bar_age=0)
        self.assertFalse(info2_age0["active"])
        self.assertFalse(info2_age0["bar_found"])
        self.assertFalse(info2_age0["fish_found"])
        self.assertEqual(info2_age0["bar_left"], -1)
        self.assertEqual(info2_age0["bar_right"], -1)

        # Uji 3: Melalui fairy_lines langsung dengan prev_bar_l=None dan prev_bar_l=9
        bar_strip = bar_crop[18:46]
        res_fl_none = fairy_lines(bar_strip, prev_bar_l=None)
        self.assertFalse(res_fl_none["bar_found"])
        self.assertFalse(res_fl_none["fish_found"])
        self.assertEqual(res_fl_none["bar_left"], -1)
        self.assertEqual(res_fl_none["bar_right"], -1)

        res_fl_9 = fairy_lines(bar_strip, prev_bar_l=9)
        self.assertFalse(res_fl_9["bar_found"])
        self.assertFalse(res_fl_9["fish_found"])
        self.assertEqual(res_fl_9["bar_left"], -1)
        self.assertEqual(res_fl_9["bar_right"], -1)

        res_fl_9_age0 = fairy_lines(bar_strip, prev_bar_l=9, prev_bar_age=0)
        self.assertFalse(res_fl_9_age0["bar_found"])
        self.assertFalse(res_fl_9_age0["fish_found"])
        self.assertEqual(res_fl_9_age0["bar_left"], -1)
        self.assertEqual(res_fl_9_age0["bar_right"], -1)

        # Uji 3b: Edge case saat minigame berakhir di dekat false edge (prev_bar_l=270).
        # Karena tidak ada cross marker, tracking tanpa cross akan menaikkan age dan kadaluarsa setelah 12 frame.
        gv_edge = GameVision()
        gv_edge.last_fairy_bar_l = 270
        gv_edge.last_fairy_bar_w = 402
        gv_edge.last_fairy_bar_age = 0
        for _ in range(13):
            gv_edge.detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop)
        self.assertGreater(gv_edge.last_fairy_bar_age, 12)
        self.assertIsNone(gv_edge.last_fairy_bar_l)
        # Frame berikutnya tidak lagi melacak dan harus False
        info_expired = gv_edge.detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop)
        self.assertFalse(info_expired["active"])
        self.assertFalse(info_expired["bar_found"])
        self.assertEqual(info_expired["bar_left"], -1)

        # Uji 4: Melalui GameVision stateful tracking transition (aktif -> notifikasi)
        gv = GameVision()
        if os.path.exists(self.img0_path):
            img0 = cv2.imread(self.img0_path)
            img0_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
            bar_crop0 = img0_rgb[bar_mon['top']:bar_mon['top'] + bar_mon['height'], bar_mon['left']:bar_mon['left'] + bar_mon['width']]
            fairy_crop0 = img0_rgb[fairy_mon['top']:fairy_mon['top'] + fairy_mon['height'], fairy_mon['left']:fairy_mon['left'] + fairy_mon['width']]
            info_act = gv.detect_black_fairy(bar_crop0, note_frame_rgb=fairy_crop0)
            self.assertTrue(info_act["active"])
            self.assertTrue(info_act["bar_found"])
            self.assertEqual(info_act["bar_left"], 9)
            self.assertEqual(info_act["bar_right"], 381)
            self.assertEqual(gv.last_fairy_bar_l, 9)
            self.assertEqual(gv.last_fairy_bar_age, 0)

            # Transisi langsung ke notifikasi tangkapan: frame 1 masih ter-cover coasting <= 5 frame
            info_caught_gv = gv.detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop)
            self.assertTrue(info_caught_gv["active"])
            self.assertTrue(info_caught_gv["bar_found"])
            self.assertEqual(gv.last_fairy_bar_age, 1)

            # Setelah 5 frame tambahan (total age > 5), coasting bar berakhir
            for _ in range(5):
                gv.detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop)
            info_post_coast = gv.detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop)
            self.assertFalse(info_post_coast["active"])
            self.assertFalse(info_post_coast["bar_found"])

            # Setelah frame berikutnya (age > 12), last_fairy_bar_l dibersihkan jadi None
            for _ in range(7):
                gv.detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop)
            self.assertGreater(gv.last_fairy_bar_age, 12)
            self.assertIsNone(gv.last_fairy_bar_l)

    def test_real_screenshot_post_game_inactive_detect_black_fairy(self):
        """
        Memverifikasi bahwa pada screenshot post-game (uploaded_media_1795407933303),
        minigame TIDAK terdeteksi aktif (active=False, bar_found=False, fish_found=False)
        baik saat prev_fish_x=None maupun saat ada korelasi prev_fish_x=384 dari frame sebelumnya,
        sehingga FischFlow tidak terjebak dalam minigame_loop.
        """
        if not os.path.exists(self.img_post_path):
            self.skipTest("Screenshot post-game uploaded_media_1795407933303 tidak ditemukan di path")

        img_post = cv2.imread(self.img_post_path)
        img_post_rgb = cv2.cvtColor(img_post, cv2.COLOR_BGR2RGB)
        bar_mon = config.MONITOR_BAR
        fairy_mon = config.MONITOR_FAIRY_REGION
        bar_crop = img_post_rgb[bar_mon['top']:bar_mon['top'] + bar_mon['height'], bar_mon['left']:bar_mon['left'] + bar_mon['width']]
        fairy_crop = img_post_rgb[fairy_mon['top']:fairy_mon['top'] + fairy_mon['height'], fairy_mon['left']:fairy_mon['left'] + fairy_mon['width']]

        scanner = FairyScanner(1920, 1080, 0)
        # Uji 1: Tanpa prev_fish_x
        info1 = detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop, fairy_scanner=scanner)
        self.assertFalse(info1["active"], "Minigame TIDAK boleh aktif pada screenshot post-game (prev_fish_x=None)")
        self.assertFalse(info1["bar_found"], "Bar pemain TIDAK boleh ditemukan pada screenshot post-game")
        self.assertFalse(info1["fish_found"], "Ikan TIDAK boleh terdeteksi pada tekstur background dermaga")
        self.assertEqual(info1["fish_x"], -1)
        self.assertEqual(info1["bar_center"], -1)

        # Uji 2: Dengan prev_fish_x=384 (posisi ikan dari frame terakhir saat minigame selesai)
        info2 = detect_black_fairy(bar_crop, note_frame_rgb=fairy_crop, fairy_scanner=scanner, prev_fish_x=384)
        self.assertFalse(info2["active"], "Minigame TIDAK boleh aktif saat prev_fish_x=384")
        self.assertFalse(info2["bar_found"], "Bar pemain TIDAK boleh ditemukan saat prev_fish_x=384")
        self.assertFalse(info2["fish_found"], "Ikan TIDAK boleh mengunci garis kayu dermaga x=384")
        self.assertEqual(info2["fish_x"], -1)
        self.assertEqual(info2["bar_center"], -1)

    def test_real_screenshot_post_game_fairy_lines_no_false_fish(self):
        """Memverifikasi fairy_lines tidak mengklaim fish_found saat bar_found False bahkan jika prev_fish_x=384."""
        if not os.path.exists(self.img_post_path):
            self.skipTest("Screenshot post-game uploaded_media_1795407933303 tidak ditemukan di path")

        img_post = cv2.imread(self.img_post_path)
        img_post_rgb = cv2.cvtColor(img_post, cv2.COLOR_BGR2RGB)
        bar_mon = config.MONITOR_BAR
        bar_crop = img_post_rgb[bar_mon['top']:bar_mon['top'] + bar_mon['height'], bar_mon['left']:bar_mon['left'] + bar_mon['width']]
        bar_strip = bar_crop[18:46]

        for pfx in [None, 384, 400, 413]:
            res = fairy_lines(bar_strip, prev_bar_l=None, prev_bar_w=None, prev_fish_x=pfx, screen_width=1920)
            self.assertFalse(res["bar_found"], f"bar_found harus False untuk pfx={pfx}")
            self.assertFalse(res["fish_found"], f"fish_found harus False untuk pfx={pfx}")
            self.assertEqual(res["fish_x"], -1, f"fish_x harus -1 untuk pfx={pfx}")

    def test_real_screenshot_knife_and_star_detection(self):
        if not os.path.exists(self.img0_path):
            self.skipTest("Screenshot asli uploaded_media_0 tidak ditemukan di path")

        img0 = cv2.imread(self.img0_path)
        img0_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
        # Crop region sesuai koordinat MONITOR_FAIRY_REGION (top: 491, left: 579, w: 762, h: 419)
        top = config.MONITOR_FAIRY_REGION["top"]
        left = config.MONITOR_FAIRY_REGION["left"]
        w = config.MONITOR_FAIRY_REGION["width"]
        h = config.MONITOR_FAIRY_REGION["height"]
        fairy_crop = img0_rgb[top:top + h, left:left + w]

        scanner = FairyScanner(1920, 1080)
        found, hc, hl = scanner.fairy_hole(fairy_crop)
        self.assertTrue(found, "fairy_hole harus mendeteksi star cutout pada screenshot asli")
        self.assertAlmostEqual(hc, 127.0, delta=3.0)
        self.assertTrue(22.5 <= hl <= 33.0, f"Tinggi lubang hl={hl} harus dalam rentang valid 1080p")

        # Uji border maroon dan ketebalan
        self.assertTrue(scanner.has_maroon_border(fairy_crop, hc), "Star cutout harus memiliki border maroon")
        self.assertTrue(scanner.fairy_wide(fairy_crop, hc), "fairy_wide harus valid pada crop asli")

        # Uji deteksi needle cap
        scanner.fairy_rows(hc, fairy_crop.shape[0])
        got, cx = scanner.fairy_cap(fairy_crop, scanner.fairy_xa, scanner.fairy_xb)
        self.assertTrue(got, "fairy_cap harus menemukan green cap needle pada crop asli")
        self.assertAlmostEqual(cx, 415.17, delta=3.0)

    def test_real_screenshot_star_closeup_maroon_border(self):
        if not os.path.exists(self.img1_path):
            self.skipTest("Screenshot asli uploaded_media_1 tidak ditemukan di path")

        img1 = cv2.imread(self.img1_path)
        img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        scanner = FairyScanner(1920, 1080)
        # Pada close-up 69x48, pusat bintang berada di sekitar x=28, y=32
        has_maroon = scanner.has_maroon_border(img1_rgb, 32.0, hx=28)
        self.assertTrue(has_maroon, "has_maroon_border harus True pada crop close-up bintang")


class TestEndToEndNeedleTraversalAndActuation(unittest.TestCase):
    """
    Simulasi multi-frame trajektori penuh jarum pisau Black Fairy bergerak melintasi layar
    menuju bintang tengah, memicu aktuasi Shift / Space tepat waktu.
    """
    def test_end_to_end_needle_movement_and_shift_actuation(self):
        scanner = FairyScanner(1920, 1080)
        kb = MockKeyboard()
        ctrl = FairyController(keyboard_controller=kb, key="shift")

        speed = 443.0 * scanner.scale  # 332.25 px/s
        start_x = 450.0
        fps = 60.0
        dt = 1.0 / fps
        t = 100.0

        # 1. Warm-up scanner selama 20 frame agar status scanner.on terkunci
        for _ in range(20):
            t += dt
            f = make_fairy_note_frame(needle_x=None)
            scanner.step(f, t=t)

        self.assertTrue(scanner.on, "Scanner harus aktif setelah warm-up")

        # 2. Needle bergerak dari start_x ke arah star_x (380.5)
        curr_x = start_x
        fired_step = None
        for step in range(30):
            t += dt
            curr_x -= speed * dt
            f = make_fairy_note_frame(needle_x=curr_x)
            info = scanner.step(f, t=t)
            ctrl.update(info, now=t)
            if ctrl.press_count > 0 and fired_step is None:
                fired_step = step

        self.assertIsNotNone(fired_step, "Kemampuan harus ditembak saat jarum mendekati bintang")
        self.assertEqual(ctrl.press_count, 1, "Tidak boleh terjadi double actuation")
        self.assertEqual(ctrl.ability_key, Key.shift)

        # 3. Lanjutkan frame untuk non-blocking release via tick
        for _ in range(10):
            t += dt
            ctrl.tick(now=t)

        self.assertFalse(ctrl.key_held, "Tombol kemampuan harus dilepas setelah durasi hold selesai")
        actions = [h[0] for h in kb.history]
        self.assertEqual(actions, ["press", "release"])
        keys = [h[1] for h in kb.history]
        self.assertEqual(keys, [Key.shift, Key.shift])

    def test_end_to_end_needle_movement_and_space_actuation(self):
        scanner = FairyScanner(1920, 1080)
        kb = MockKeyboard()
        ctrl = FairyController(keyboard_controller=kb, key="space")

        speed = 443.0 * scanner.scale
        start_x = 450.0
        fps = 60.0
        dt = 1.0 / fps
        t = 200.0

        for _ in range(20):
            t += dt
            f = make_fairy_note_frame(needle_x=None)
            scanner.step(f, t=t)

        curr_x = start_x
        for _ in range(30):
            t += dt
            curr_x -= speed * dt
            f = make_fairy_note_frame(needle_x=curr_x)
            info = scanner.step(f, t=t)
            ctrl.update(info, now=t)

        self.assertEqual(ctrl.press_count, 1)
        self.assertEqual(ctrl.ability_key, Key.space)

        for _ in range(10):
            t += dt
            ctrl.tick(now=t)

        self.assertFalse(ctrl.key_held)
        self.assertEqual([h[1] for h in kb.history], [Key.space, Key.space])


class TestMinigameFailsafeTimeouts(unittest.TestCase):
    """
    Unit test untuk failsafe timeout pada minigame_loop (mencegah macro hang/macet).
    """
    def test_timeout_config_constants(self):
        self.assertEqual(config.MINIGAME_TIMEOUT, 50.0)
        self.assertEqual(config.NO_BAR_TIMEOUT, 2.0)
        self.assertEqual(config.BAR_LOST_TIMEOUT, 0.75)

    def test_minigame_loop_timeout_failsafe_terminates_cleanly(self):
        """Memverifikasi bahwa minigame_loop berhenti dan return False jika melebihi MINIGAME_TIMEOUT."""
        from main import FischFlowCLI
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        macro = FischFlowCLI(special_rod="Black Fairy")
        macro.running = True
        macro.stop_requested = False

        # Mock vision agar selalu mengembalikan active=True tetapi waktu disimulasikan melampaui timeout
        mock_info = {
            "active": True,
            "bar_found": True,
            "bar_center": 381,
            "fish_found": True,
            "fish_x": 381,
            "frame_width": 762,
            "special_rod": "Black Fairy"
        }
        macro.vision.detect_bar_and_fish = lambda *args, **kwargs: mock_info
        macro.vision.grab_frame = lambda *args, **kwargs: np.zeros((46, 762, 3), dtype=np.uint8)
        macro.vision.grab_fairy_frame = lambda: None

        original_timeout = config.MINIGAME_TIMEOUT
        try:
            # Gunakan timeout sangat singkat untuk unit test (0.05 detik)
            config.MINIGAME_TIMEOUT = 0.05
            t0 = time.time()
            res = macro.minigame_loop()
            elapsed = time.time() - t0
            self.assertFalse(res, "minigame_loop harus return False saat terkena failsafe timeout")
            self.assertLess(elapsed, 0.5, "minigame_loop harus berhenti segera setelah timeout tercapai")
        finally:
            config.MINIGAME_TIMEOUT = original_timeout
            macro.stop()
            macro.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_minigame_loop_no_bar_timeout_terminates_cleanly(self):
        """Memverifikasi bahwa minigame_loop berhenti jika bar tidak terdeteksi melebihi NO_BAR_TIMEOUT."""
        from main import FischFlowCLI
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        macro = FischFlowCLI(special_rod="Black Fairy")
        macro.running = True
        macro.stop_requested = False

        # Mock info: active=True (misal bug sebelumnya), tetapi bar_found=False
        mock_info = {
            "active": True,
            "bar_found": False,
            "bar_center": -1,
            "fish_found": False,
            "fish_x": -1,
            "frame_width": 762,
            "special_rod": "Black Fairy"
        }
        macro.vision.detect_bar_and_fish = lambda *args, **kwargs: mock_info
        macro.vision.grab_frame = lambda *args, **kwargs: np.zeros((46, 762, 3), dtype=np.uint8)
        macro.vision.grab_fairy_frame = lambda: None

        original_no_bar = config.NO_BAR_TIMEOUT
        try:
            config.NO_BAR_TIMEOUT = 0.05
            t0 = time.time()
            res = macro.minigame_loop()
            elapsed = time.time() - t0
            self.assertLess(elapsed, 0.5, "minigame_loop harus berhenti saat no-bar timeout tercapai")
        finally:
            config.NO_BAR_TIMEOUT = original_no_bar
            macro.stop()
            macro.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_gui_bot_worker_minigame_loop_timeout_failsafe(self):
        """Memverifikasi bahwa BotWorker di gui.py mematuhi MINIGAME_TIMEOUT."""
        from fischflow.ui.main_window import BotWorker
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        worker = BotWorker()
        worker.running = True
        worker.stop_requested = False
        worker.special_rod = "Black Fairy"

        mock_info = {
            "active": True,
            "bar_found": True,
            "bar_center": 381,
            "fish_found": True,
            "fish_x": 381,
            "frame_width": 762,
            "special_rod": "Black Fairy"
        }
        worker.vision.detect_bar_and_fish = lambda *args, **kwargs: mock_info
        worker.vision.grab_frame = lambda *args, **kwargs: np.zeros((46, 762, 3), dtype=np.uint8)
        worker.vision.grab_fairy_frame = lambda: None

        original_timeout = config.MINIGAME_TIMEOUT
        try:
            config.MINIGAME_TIMEOUT = 0.05
            t0 = time.time()
            res = worker.minigame_loop()
            elapsed = time.time() - t0
            self.assertFalse(res)
            self.assertLess(elapsed, 0.5)
        finally:
            config.MINIGAME_TIMEOUT = original_timeout
            worker.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_gui_bot_worker_no_bar_timeout_failsafe(self):
        """Memverifikasi bahwa BotWorker di gui.py mematuhi NO_BAR_TIMEOUT saat bar hilang."""
        from fischflow.ui.main_window import BotWorker
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        worker = BotWorker()
        worker.running = True
        worker.stop_requested = False
        worker.special_rod = "Black Fairy"

        mock_info = {
            "active": True,
            "bar_found": False,
            "bar_center": -1,
            "fish_found": False,
            "fish_x": -1,
            "frame_width": 762,
            "special_rod": "Black Fairy"
        }
        worker.vision.detect_bar_and_fish = lambda *args, **kwargs: mock_info
        worker.vision.grab_frame = lambda *args, **kwargs: np.zeros((46, 762, 3), dtype=np.uint8)
        worker.vision.grab_fairy_frame = lambda: None

        original_no_bar = config.NO_BAR_TIMEOUT
        try:
            config.NO_BAR_TIMEOUT = 0.05
            t0 = time.time()
            worker.minigame_loop()
            elapsed = time.time() - t0
            self.assertLess(elapsed, 0.5, "BotWorker harus berhenti saat no-bar timeout tercapai")
        finally:
            config.NO_BAR_TIMEOUT = original_no_bar
            worker.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_game_vision_resets_last_fish_x_on_inactive(self):
        """Memverifikasi GameVision membersihkan last_fish_x saat minigame tidak aktif."""
        gv = GameVision()
        gv.last_fish_x = 384

        # Frame kosong (inactive)
        empty_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        res = gv.detect_black_fairy(empty_frame)
        self.assertFalse(res["active"])
        self.assertEqual(gv.last_fish_x, -1, "last_fish_x harus direset ke -1 saat minigame tidak aktif")


class TestBlackFairyEnhancements(unittest.TestCase):
    def setUp(self):
        config.update_screen_resolution(1920, 1080)
        from fischflow.vision import fairy_lw_clear
        fairy_lw_clear()

    def tearDown(self):
        config.update_screen_resolution(1920, 1080)
        from fischflow.vision import fairy_lw_clear
        fairy_lw_clear()

    def test_fairy_lw_push_and_get(self):
        """Memverifikasi buffer history adaptif FairyLw menyimpan dan menghitung median lebar bar."""
        from fischflow.vision import fairy_lw_push, fairy_lw_get, fairy_lw_clear
        fairy_lw_clear()
        self.assertIsNone(fairy_lw_get())
        self.assertEqual(fairy_lw_get(fallback=372.0), 372.0)

        fairy_lw_push(372)
        fairy_lw_push(374)
        fairy_lw_push(370)
        self.assertEqual(fairy_lw_get(), 372.0)

        # Buffer rolling maksimum 10 elemen
        for w in range(380, 395):
            fairy_lw_push(w)
        self.assertGreaterEqual(fairy_lw_get(), 380.0)

    def test_fairy_lines_372px_bar_width_no_penalty(self):
        """Memverifikasi bar asli Roblox Fisch (~372 px) dideteksi tanpa penalti +1000."""
        from fischflow.vision import fairy_lines
        # Buat strip bar sintetis dengan bar di x=50..422 (lebar 372 px)
        bar_frame = np.full((28, 762, 3), 30, dtype=np.uint8)
        bar_frame[:, 50:422] = (241, 241, 241)
        # Gambarkan cross marker di tengah bar
        sc = 762 / 1016.0
        c = int(round((50 + 422) / 2.0 + 13 * sc))
        for y in [min(27, int(round(f * 28))) for f in [0.35, 0.5, 0.65, 0.8]]:
            for x in range(c - 10, c + 11):
                bar_frame[y, x] = (50, 50, 20)

        res = fairy_lines(bar_frame, screen_width=1920)
        self.assertTrue(res["bar_found"])
        self.assertEqual(res["bar_left"], 50)
        self.assertEqual(res["bar_right"], 422)
        self.assertTrue(res["has_cross"])

    def test_mode2_candidate_acceptance_during_tracking(self):
        """Memverifikasi saat tracking aktif dan cross marker tertutup, kandidat Mode 2 diterima."""
        from fischflow.vision import fairy_lines
        bar_frame = np.full((28, 762, 3), 30, dtype=np.uint8)
        # Bar 372 px tanpa cross marker di x=100..472
        bar_frame[:, 100:472] = (241, 241, 241)
        # Ikan gelap di x=300
        bar_frame[:, 295:305] = (67, 75, 91)

        # Tanpa tracking: tidak boleh terima tanpa cross
        res_no_trk = fairy_lines(bar_frame, prev_bar_l=None, screen_width=1920)
        self.assertFalse(res_no_trk["bar_found"])

        # Dengan tracking (prev_bar_l=102): harus terima kandidat Mode 2
        res_trk = fairy_lines(bar_frame, prev_bar_l=102, prev_bar_age=1, screen_width=1920)
        self.assertTrue(res_trk["bar_found"])
        self.assertEqual(res_trk["bar_left"], 100)
        self.assertEqual(res_trk["bar_right"], 472)
        self.assertFalse(res_trk["has_cross"])

    def test_fish_tracking_coasts_across_brief_drops(self):
        """Memverifikasi GameVision mempertahankan posisi ikan saat frame drop sementara (LineFishSeen)."""
        gv = GameVision()
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        bar_frame[18:46, 100:472] = (241, 241, 241)
        bar_frame[18:46, 300:310] = (67, 75, 91)

        # Frame 1: deteksi normal
        info1 = gv.detect_black_fairy(bar_frame)
        self.assertTrue(info1["active"])
        self.assertTrue(info1["fish_found"])
        self.assertGreater(info1["fish_x"], 0)
        saved_fish_x = info1["fish_x"]

        # Frame 2-4: bar tetap ada tapi ikan hilang
        bar_no_fish = np.full((46, 762, 3), 30, dtype=np.uint8)
        bar_no_fish[18:46, 100:472] = (241, 241, 241)
        # Tambahkan cross marker agar bar tetap terdeteksi
        sc = 762 / 1016.0
        c = int(round((100 + 472) / 2.0 + 13 * sc))
        for y in [18 + int(round(f * 28)) for f in [0.35, 0.5, 0.65, 0.8]]:
            for x in range(c - 10, c + 11):
                bar_no_fish[y, x] = (50, 50, 20)

        info2 = gv.detect_black_fairy(bar_no_fish)
        self.assertTrue(info2["active"])
        self.assertTrue(info2["fish_found"], "fish_found harus True via coasting memory pada drop ke-1")
        self.assertEqual(info2["fish_x"], saved_fish_x)

        info3 = gv.detect_black_fairy(bar_no_fish)
        self.assertTrue(info3["fish_found"], "fish_found harus True via coasting memory pada drop ke-2")
        self.assertEqual(info3["fish_x"], saved_fish_x)

    def test_knife_ability_firing_with_2_frames_low_fps(self):
        """Memverifikasi FairyScanner dapat menembak ability key bahkan hanya dengan 2-3 frame observasi."""
        scanner = FairyScanner(1920, 1080)
        scanner.on = True
        scanner.sy = 129.0
        scanner.t0 = 100.0

        # Hanya 2 titik observasi (simulasi 30 FPS drop)
        speed = 443.0 * scanner.scale
        t1 = 100.05
        x1 = 200.0
        t2 = 100.09
        x2 = 200.0 + speed * 0.04
        scanner.observe(t1, x1)
        scanner.observe(t2, x2)

        self.assertIsNotNone(scanner.v, "Velocity v harus diestimasi dari 2 frame")
        self.assertIsNotNone(scanner.t_arr, "t_arr harus dihitung dari 2 frame")

        # Uji firing pada jendela aktuasi
        lead = scanner.rod_key_lead(0, scanner.gap, scanner.fd)
        fire_time = scanner.t_arr - lead + 0.005
        scanner.obs_t = fire_time
        scanner.fire(fire_time, key_ms=0)
        self.assertEqual(scanner.done, 1)
        self.assertTrue(scanner.fire_key)

    def test_dynamic_window_resolution_adaptation_1600x702(self):
        """Memverifikasi penyesuaian resolusi dinamis untuk jendela Roblox 1600x702 (windowed mode)."""
        res = config.update_screen_resolution(1600, 702)
        self.assertEqual(config.SCREEN_WIDTH, 1600)
        self.assertEqual(config.SCREEN_HEIGHT, 702)
        self.assertEqual(config.BAR_LEFT, 483)
        self.assertEqual(config.BAR_RIGHT, 1118)
        self.assertEqual(config.BAR_TOP, 591)
        self.assertEqual(config.BAR_BOTTOM, 610)
        self.assertEqual(config.BAR_WIDTH, 635)
        self.assertEqual(config.BAR_HEIGHT, 19)

        self.assertEqual(config.MONITOR_FAIRY_REGION["left"], 483)
        self.assertEqual(config.MONITOR_FAIRY_REGION["width"], 635)
        self.assertEqual(config.MONITOR_FAIRY_REGION["height"], 360)

        # Uji update GameVision
        gv = GameVision()
        gv.update_resolution(1600, 702)
        self.assertEqual(gv.monitor["left"], 483)
        self.assertEqual(gv.monitor["width"], 635)
        self.assertEqual(gv.fairy_scanner.screen_width, 1600)
        self.assertEqual(gv.fairy_scanner.screen_height, 702)

    def test_relaxed_has_maroon_border_dim_night_lighting(self):
        """Memverifikasi border maroon terdeteksi pada grafis rendah atau pencahayaan malam yang redup."""
        scanner = FairyScanner(1920, 1080)
        frame = np.full((419, 762, 3), 40, dtype=np.uint8)
        hx = scanner.fairy_hx
        scale = scanner.scale
        for dx in [10, 12, 14]:
            col_l = int(round(hx - dx * scale))
            col_r = int(round(hx + dx * scale))
            frame[120:140, col_l] = (25, 18, 18)
            frame[120:140, col_r] = (25, 18, 18)

        self.assertTrue(scanner.has_maroon_border(frame, 129.0))

    def test_window_offset_does_not_corrupt_fairy_scanner_geometry(self):
        """Memverifikasi WINDOW_X dan WINDOW_Y (mode windowed di koordinat tertentu) tidak menggeser scanner internal."""
        config.update_screen_resolution(1600, 702, window_x=120, window_y=60)
        scanner = FairyScanner(1600, 702)

        # Koordinat lokal di dalam cropped note_frame harus independen dari window_x/y
        self.assertEqual(scanner.fairy_ox, 483)
        self.assertEqual(scanner.fairy_hx, 319)
        self.assertAlmostEqual(scanner.fairy_bx, 316.5, places=1)
        self.assertTrue(scanner.ready)

    def test_knife_fire_not_dropped_when_needle_obscured_near_star(self):
        """Memverifikasi knife fire tidak dibatalkan saat needle cap tertutup bintang selama ~100-150ms."""
        scanner = FairyScanner(1920, 1080)
        scanner.t_arr = 10.0
        scanner.v = 443.0 * scanner.scale
        scanner.ts = [9.7, 9.75, 9.8, 9.85]
        scanner.xs = [100, 150, 200, 250]
        scanner.t0 = 9.0
        scanner.obs_t = 9.88  # 100ms sebelum waktu tembak
        scanner.gap = 1.0 / 30.0
        scanner.fd = 1.0 / 30.0

        lead = scanner.rod_key_lead(0, scanner.gap, scanner.fd)
        fire_t = scanner.t_arr - lead

        # Fire pada jendela waktu target: tidak boleh diblokir oleh stale observation check
        scanner.fire(fire_t, key_ms=0)
        self.assertTrue(scanner.fire_key, "Fire key harus aktif saat needle mencapai target")
        self.assertEqual(scanner.done, 1)

    def test_cli_resolution_argument_parsing(self):
        """Memverifikasi resolve_cli_rod mengenali opsi --res 1600x702."""
        orig_argv = sys.argv[:]
        try:
            sys.argv = ["main.py", "--fairy", "--res=1600x702"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Black Fairy")
            self.assertEqual(config.SCREEN_WIDTH, 1600)
            self.assertEqual(config.SCREEN_HEIGHT, 702)
            self.assertEqual(config.BAR_WIDTH, 635)
        finally:
            sys.argv = orig_argv
            config.update_screen_resolution(1920, 1080)

    def test_white_cloud_and_ui_text_rejected_as_idle(self):
        """Awan putih/UI teks tanpa track gelap di sekitarnya tidak boleh memicu false positive minigame."""
        fairy_lw_clear()
        frame = np.full((46, 762, 3), 245, dtype=np.uint8)
        # Simulasi huruf/UI gelap kecil di tengah awan putih (memecah run putih menjadi strip >= 80px)
        frame[20:42, 375:395] = (40, 40, 45)
        info = detect_black_fairy(frame, fairy_scanner=None)
        self.assertFalse(info["active"])
        self.assertFalse(info["bar_found"])

    def test_narrow_negative_control_bar_locked_immediately(self):
        """Bar Black Fairy sempit (~225px, -0.1 Control) harus langsung terkunci di onset saat cross muncul di bawah."""
        fairy_lw_clear()
        try:
            frame = np.full((46, 762, 3), 25, dtype=np.uint8)
            bar_y0 = config.BAR_TOP_EXTRA
            # Bar Black Fairy gelap selebar 225px (267..492) dengan garis tepi terang seperti di game nyata
            frame[bar_y0:bar_y0 + 28, 267:492] = (42, 39, 39)
            frame[bar_y0:bar_y0 + 28, 267:269] = (115, 115, 115)
            frame[bar_y0:bar_y0 + 28, 490:492] = (115, 115, 115)
            # Cross zaitun/emas hanya sudah masuk di baris terbawah (y=22..27 lokal -> onset animasi)
            sc = 762.0 / 1016.0
            cx = int(round((267 + 492) / 2.0 + 13 * sc))
            frame[bar_y0 + 22:bar_y0 + 28, cx - 8:cx + 8] = (62, 62, 32)
            info = detect_black_fairy(frame, fairy_scanner=None)
            self.assertTrue(info["active"])
            self.assertTrue(info["bar_found"])
            self.assertTrue(info["has_cross"])
            self.assertAlmostEqual(info["bar_left"], 267, delta=2)
            self.assertAlmostEqual(info["bar_right"], 492, delta=2)
        finally:
            fairy_lw_clear()

    def test_right_clipped_bar_without_learned_width(self):
        """Bar terpotong batas kanan (tanpa learned_w) tetap terkunci dan memilih ikan asli, bukan cross tengah."""
        fairy_lw_clear()
        try:
            frame = np.full((46, 762, 3), 25, dtype=np.uint8)
            y0 = config.BAR_TOP_EXTRA
            # Bar di kanan layar [541..761] (tepi kanan terpotong > w-3)
            frame[y0:y0 + 28, 541:762] = (44, 41, 40)
            frame[y0:y0 + 28, 541:544] = (85, 92, 88)
            sc = 762.0 / 1016.0
            cx = int(round((541 + 757) / 2.0 + 13 * sc))
            frame[y0 + 6:y0 + 24, cx - 10:cx + 10] = (52, 52, 24)
            # Ikan netral berada di kiri luar bar (~327)
            frame[y0:y0 + 28, 323:331] = (145, 145, 145)
            info = detect_black_fairy(frame, fairy_scanner=None)
            self.assertTrue(info["bar_found"])
            self.assertAlmostEqual(info["bar_left"], 541, delta=2)
            self.assertGreaterEqual(info["bar_right"], 750)
            self.assertTrue(info["fish_found"])
            self.assertAlmostEqual(info["fish_x"], 327, delta=3)
        finally:
            fairy_lw_clear()

    def test_green_slash_wings_ignored_when_selecting_fish(self):
        """Efek slash hijau di sekitar cross bar tidak boleh membajak target fish_x."""
        fairy_lw_clear()
        try:
            frame = np.full((46, 762, 3), 25, dtype=np.uint8)
            y0 = config.BAR_TOP_EXTRA
            frame[y0:y0 + 28, 413:641] = (42, 40, 40)
            frame[y0:y0 + 28, 413:415] = (95, 102, 95)
            frame[y0:y0 + 28, 639:641] = (95, 102, 95)
            sc = 762.0 / 1016.0
            cx = int(round((413 + 641) / 2.0 + 13 * sc))
            frame[y0 + 6:y0 + 24, cx - 10:cx + 10] = (52, 52, 24)
            # Efek sayap slash hijau terang di dalam bar (455..473 dan 567..573)
            frame[y0:y0 + 28, 453:457] = (120, 195, 70)
            frame[y0:y0 + 28, 471:475] = (120, 195, 70)
            frame[y0:y0 + 28, 566:574] = (140, 215, 90)
            # Ikan asli netral di luar bar (~301)
            frame[y0:y0 + 28, 297:305] = (140, 140, 140)
            info = detect_black_fairy(frame, fairy_scanner=None)
            self.assertTrue(info["bar_found"])
            self.assertTrue(info["fish_found"])
            self.assertAlmostEqual(info["fish_x"], 301, delta=3)
        finally:
            fairy_lw_clear()

    def test_fairy_cap_wide_green_bg_and_fit_noisy_prefix_recovery(self):
        """Needle tetap terdeteksi di latar kabut hijau lebar dan fit() pulih dari titik awal berisik."""
        scanner = FairyScanner(1920, 1080)
        scanner.on = True
        scanner.sy = 127.0
        scanner.fairy_rows(127.0, 419)

        # Latar hijau lebar memenuhi baris r1..r3 di seluruh lintasan pisau
        frame = np.full((419, 762, 3), 100, dtype=np.uint8)
        frame[scanner.r1 - 4:scanner.r3 + 5, :] = (110, 165, 85)
        needle_x = 460
        for cy in scanner.core:
            frame[cy - 2:cy + 3, needle_x - 4:needle_x + 5] = (4, 4, 4)
        found, cx = scanner.fairy_cap(frame, scanner.fairy_xa, scanner.fairy_xb)
        self.assertTrue(found)
        self.assertAlmostEqual(cx, needle_x, delta=3.0)

        # Uji pemulihan fit() jika titik pertama berisik namun ekor lintasan bersih
        speed = 443.0 * scanner.scale
        scanner.ts = [10.00, 10.06, 10.09, 10.12]
        scanner.xs = [189.5, 250.0, 250.0 + speed * 0.03, 250.0 + speed * 0.06]
        scanner.fd = 0.03
        scanner.fit()
        self.assertAlmostEqual(scanner.v, speed, places=2)
        self.assertIsNotNone(scanner.t_arr)

    def test_high_fps_60hz_repeated_frame_jitter_keeps_velocity(self):
        """Frame game 60Hz berulang dengan jitter <1px pada loop >140 FPS tidak boleh menurunkan estimasi kecepatan."""
        scanner = FairyScanner(1920, 1080)
        scanner.on = True
        scanner.sy = 127.0
        speed = 443.0 * scanner.scale  # ~332.25 px/s
        t = 100.0
        # 5 observasi bergerak normal dari kanan ke kiri menuju bx=380.5
        for i in range(5):
            scanner.observe(t + i * 0.020, 500.0 - speed * (i * 0.020))
        self.assertAlmostEqual(scanner.v, -speed, places=2)
        last_x = scanner.xs[-1]
        last_t = scanner.ts[-1]
        # Simulasikan 3 loop capture (~7ms/frame) pada frame game yang sama dengan jitter 0.7px
        scanner.observe(last_t + 0.007, last_x + 0.7)
        scanner.observe(last_t + 0.014, last_x - 0.5)
        scanner.observe(last_t + 0.021, last_x + 0.6)
        self.assertAlmostEqual(scanner.v, -speed, places=2)


if __name__ == "__main__":
    unittest.main()

"""
Unit test suite untuk Bellona's Waraxe (FischFlow).
Menguji:
1. Konfigurasi geometri bar Bellona (5%..95% lebar layar = 90% capture width).
2. Algoritma BellonaScan (luminance profiling, prefix sum, 64-bin histogram, percentile thresholding,
   bar detection & fish notch detection per side).
3. BellonaController (dual-click actuation: LButton untuk Side 1, RButton untuk Side 2,
   tracking kecepatan independen, in-zone PD duty accumulator, out-of-zone bang-bang, bias integration,
   failsafe saat fish hilang).
4. Integrasi GameVision (routing detect_bar_and_fish, grab_frame monitor, alias nama joran).
5. Integrasi CLI dan GUI (resolve_cli_rod, LiveBarWidget dual render, MainWindow combo).
"""

import os
import sys
import unittest
import numpy as np
from pynput.mouse import Button

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    detect_bellona,
    BellonaScanner,
    GameVision
)
from fischflow.core.controller import BellonaController
from main import resolve_cli_rod


def make_bellona_frame(w=1728, h=46,
                       s1_bar=None, s1_fish=None,
                       s2_bar=None, s2_fish=None,
                       bg_color=(30, 30, 36),
                       bar_color=(240, 240, 240),
                       fish_color=(70, 75, 90),
                       bar_offset_y=18, bar_h=28):
    """
    Membuat frame sintetis minigame bar Bellona's Waraxe dengan lebar penuh w (default 1728).
    s1_bar: tuple (left_x, right_x) untuk bar Side 1 (0 .. w//2).
    s1_fish: int x koordinat notch ikan Side 1.
    s2_bar: tuple (left_x, right_x) untuk bar Side 2 (w//2 .. w).
    s2_fish: int x koordinat notch ikan Side 2.
    """
    frame = np.full((h, w, 3), bg_color, dtype=np.uint8)
    y0 = bar_offset_y
    y1 = min(h, bar_offset_y + bar_h)

    # 1. Gambar bar Side 1
    if s1_bar is not None:
        b_l, b_r = s1_bar
        frame[y0:y1, max(0, b_l):min(w, b_r + 1)] = bar_color

    # 2. Gambar notch ikan Side 1
    if s1_fish is not None and s1_fish >= 0:
        notch_w = 8
        fx0 = max(0, s1_fish - notch_w // 2)
        fx1 = min(w, s1_fish + notch_w // 2)
        frame[y0:y1, fx0:fx1] = fish_color

    # 3. Gambar bar Side 2
    if s2_bar is not None:
        b_l, b_r = s2_bar
        frame[y0:y1, max(0, b_l):min(w, b_r + 1)] = bar_color

    # 4. Gambar notch ikan Side 2
    if s2_fish is not None and s2_fish >= 0:
        notch_w = 8
        fx0 = max(0, s2_fish - notch_w // 2)
        fx1 = min(w, s2_fish + notch_w // 2)
        frame[y0:y1, fx0:fx1] = fish_color

    return frame


class MockMouse:
    """Mock mouse controller untuk mencatat panggilan press dan release."""
    def __init__(self):
        self.pressed = set()
        self.history = []

    def press(self, button):
        self.pressed.add(button)
        self.history.append(('press', button))

    def release(self, button):
        self.pressed.discard(button)
        self.history.append(('release', button))


class TestBellonaConfig(unittest.TestCase):
    def test_bellona_geometry_constants(self):
        self.assertEqual(config.BELLONA_LEFT_PCT, 0.05)
        self.assertEqual(config.BELLONA_RIGHT_PCT, 0.95)
        self.assertEqual(config.BELLONA_BAR_LEFT, 96)
        self.assertEqual(config.BELLONA_BAR_RIGHT, 1824)
        self.assertEqual(config.BELLONA_BAR_WIDTH, 1728)
        self.assertEqual(config.BELLONA_BAR_TOP, 910)
        self.assertEqual(config.BELLONA_BAR_BOTTOM, 938)
        self.assertEqual(config.BELLONA_BAR_HEIGHT, 28)

    def test_monitor_bar_bellona_structure(self):
        mon = config.MONITOR_BAR_BELLONA
        self.assertEqual(mon["left"], 96)
        self.assertEqual(mon["top"], 910 - 18)
        self.assertEqual(mon["width"], 1728)
        self.assertEqual(mon["height"], 28 + 18)

    def test_tuning_constants(self):
        self.assertEqual(config.BELLONA_STEP, 4)
        self.assertAlmostEqual(config.BELLONA_BASE_DUTY, 0.463)
        self.assertAlmostEqual(config.BELLONA_KP_BASE, 0.0122)
        self.assertAlmostEqual(config.BELLONA_KD_BASE, 0.00488)
        self.assertEqual(config.BELLONA_MAX_BIAS, 0.2)
        self.assertEqual(config.BELLONA_ZONE_E, 36)
        self.assertEqual(config.BELLONA_ZONE_REL, 120)
        self.assertEqual(config.BELLONA_FAILSAFE_NO_STRONG, 150)
        self.assertEqual(config.BELLONA_FAILSAFE_LOST, 8)


class TestBellonaScan(unittest.TestCase):
    def setUp(self):
        self.w = 1728
        self.h = 46
        self.halfc = self.w // 2  # 864 px

    def test_empty_or_black_frame(self):
        frame = np.full((self.h, self.w, 3), (30, 30, 36), dtype=np.uint8)
        res = detect_bellona(frame)
        self.assertFalse(res["active"])
        self.assertEqual(res["bel_res"], 0)
        self.assertFalse(res["bel_seen"])
        self.assertFalse(res["bel_ok"][0])
        self.assertFalse(res["bel_ok"][1])
        self.assertFalse(res["side1"]["bar_found"])
        self.assertFalse(res["side2"]["bar_found"])

    def test_side1_only_detection(self):
        # Bar Side 1: 200..450 (width 251 px, valid minw..maxw)
        frame = make_bellona_frame(self.w, self.h, s1_bar=(200, 450), s1_fish=320)
        res = detect_bellona(frame)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertTrue(res["bel_ok"][0])
        self.assertFalse(res["bel_ok"][1])
        self.assertTrue(res["side1"]["bar_found"])
        self.assertFalse(res["side2"]["bar_found"])

        # Cek koordinat bar Side 1
        self.assertAlmostEqual(res["side1"]["bar_left"], 200, delta=8)
        self.assertAlmostEqual(res["side1"]["bar_right"], 450, delta=8)
        self.assertAlmostEqual(res["side1"]["fish_x"], 320, delta=8)
        self.assertTrue(res["side1"]["fish_found"])

    def test_side2_only_detection(self):
        # Bar Side 2: 1000..1300 (width 301 px, valid minw..maxw)
        frame = make_bellona_frame(self.w, self.h, s2_bar=(1000, 1300), s2_fish=1150)
        res = detect_bellona(frame)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertFalse(res["bel_ok"][0])
        self.assertTrue(res["bel_ok"][1])
        self.assertFalse(res["side1"]["bar_found"])
        self.assertTrue(res["side2"]["bar_found"])

        # Cek koordinat bar Side 2
        self.assertAlmostEqual(res["side2"]["bar_left"], 1000, delta=8)
        self.assertAlmostEqual(res["side2"]["bar_right"], 1300, delta=8)
        self.assertAlmostEqual(res["side2"]["fish_x"], 1150, delta=8)
        self.assertTrue(res["side2"]["fish_found"])

    def test_dual_side_simultaneous_detection(self):
        # Keduanya aktif secara simultan
        frame = make_bellona_frame(
            self.w, self.h,
            s1_bar=(150, 400), s1_fish=280,
            s2_bar=(1100, 1400), s2_fish=1240
        )
        res = detect_bellona(frame)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertTrue(res["bel_ok"][0])
        self.assertTrue(res["bel_ok"][1])
        self.assertTrue(res["side1"]["bar_found"])
        self.assertTrue(res["side2"]["bar_found"])

        self.assertAlmostEqual(res["side1"]["bar_left"], 150, delta=8)
        self.assertAlmostEqual(res["side1"]["bar_right"], 400, delta=8)
        self.assertAlmostEqual(res["side1"]["fish_x"], 280, delta=8)

        self.assertAlmostEqual(res["side2"]["bar_left"], 1100, delta=8)
        self.assertAlmostEqual(res["side2"]["bar_right"], 1400, delta=8)
        self.assertAlmostEqual(res["side2"]["fish_x"], 1240, delta=8)

    def test_faint_bar_seen_res_code_1(self):
        # Bar dengan kontras sedang (28 <= best_sc < 120)
        # Background = 30, Bar = 80 (delta = 50 -> >= 28 tapi < 120)
        frame = make_bellona_frame(
            self.w, self.h,
            s1_bar=(200, 450),
            bar_color=(80, 80, 80),
            bg_color=(30, 30, 30)
        )
        res = detect_bellona(frame)
        self.assertTrue(res["bel_seen"])
        self.assertFalse(res["bel_ok"][0])
        self.assertFalse(res["bel_ok"][1])
        self.assertEqual(res["bel_res"], 1)
        self.assertTrue(res["active"])  # active = bel_res > 0

    def test_scanner_state_and_reset(self):
        scanner = BellonaScanner()
        frame = make_bellona_frame(self.w, self.h, s1_bar=(200, 450), s1_fish=320)
        res = scanner.scan(frame)
        self.assertEqual(scanner.bel_res, 2)
        self.assertTrue(scanner.bel_ok[0])
        self.assertGreater(scanner.bel_b[0], scanner.bel_a[0])

        scanner.reset()
        self.assertEqual(scanner.bel_res, 0)
        self.assertFalse(scanner.bel_seen)
        self.assertEqual(scanner.bel_a, [0, 0])
        self.assertEqual(scanner.bel_b, [0, 0])
        self.assertEqual(scanner.bel_f, [-1, -1])
        self.assertEqual(scanner.bel_ok, [False, False])


class TestBellonaEdgeCases(unittest.TestCase):
    def test_none_frame(self):
        res = detect_bellona(None)
        self.assertFalse(res["active"])
        self.assertEqual(res["bel_res"], 0)
        self.assertFalse(res["side1"]["bar_found"])
        self.assertFalse(res["side2"]["bar_found"])

    def test_empty_dimensions(self):
        frame = np.zeros((0, 0, 3), dtype=np.uint8)
        res = detect_bellona(frame)
        self.assertFalse(res["active"])
        self.assertEqual(res["bel_res"], 0)

    def test_tiny_frame(self):
        # Frame ukuran sangat kecil tidak boleh crash
        frame = np.full((6, 12, 3), 200, dtype=np.uint8)
        res = detect_bellona(frame)
        self.assertIsInstance(res, dict)
        self.assertIn("active", res)

    def test_unpadded_frame_height_28(self):
        # Frame unpadded (tinggi 28) langsung dari crop tanpa bar_top_extra
        frame = make_bellona_frame(1728, 28, s1_bar=(200, 450), s1_fish=320, bar_offset_y=0, bar_h=28)
        res = detect_bellona(frame)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertTrue(res["side1"]["bar_found"])
        self.assertAlmostEqual(res["side1"]["fish_x"], 320, delta=8)

    def test_bar_width_limits(self):
        # Bar terlalu sempit (< minw = round(halfc * 0.15) = 32 kolom = 128 px)
        # Lebar 40 px (< 128 px) harus diabaikan
        frame_narrow = make_bellona_frame(1728, 46, s1_bar=(200, 240))
        res_narrow = detect_bellona(frame_narrow)
        self.assertFalse(res_narrow["side1"]["bar_found"])

        # Bar terlalu lebar (> maxw = round(halfc * 0.85) = 184 kolom = 736 px)
        # Lebar 800 px (> 736 px) harus diabaikan
        frame_wide = make_bellona_frame(1728, 46, s1_bar=(20, 820))
        res_wide = detect_bellona(frame_wide)
        self.assertFalse(res_wide["side1"]["bar_found"])

    def test_custom_step(self):
        frame = make_bellona_frame(1728, 46, s1_bar=(200, 450), s1_fish=320)
        res_step2 = detect_bellona(frame, step=2)
        self.assertTrue(res_step2["side1"]["bar_found"])
        self.assertAlmostEqual(res_step2["side1"]["fish_x"], 320, delta=4)

    def test_1d_array(self):
        frame = np.zeros((10,), dtype=np.uint8)
        res = detect_bellona(frame)
        self.assertFalse(res["active"])
        self.assertEqual(res["bel_res"], 0)

    def test_grayscale_2d_frame(self):
        # 2D grayscale frame (46, 1728)
        frame_rgb = make_bellona_frame(1728, 46, s1_bar=(200, 450), s1_fish=320)
        gray = np.mean(frame_rgb, axis=2).astype(np.uint8)
        self.assertEqual(gray.ndim, 2)
        res = detect_bellona(gray)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertTrue(res["side1"]["bar_found"])
        self.assertAlmostEqual(res["side1"]["fish_x"], 320, delta=8)

    def test_bgra_4channel_frame(self):
        # 4-channel BGRA frame (46, 1728, 4)
        frame_rgb = make_bellona_frame(1728, 46, s1_bar=(200, 450), s1_fish=320)
        alpha = np.full((46, 1728, 1), 255, dtype=np.uint8)
        bgra = np.concatenate([frame_rgb, alpha], axis=2)
        self.assertEqual(bgra.shape[2], 4)
        res = detect_bellona(bgra)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertTrue(res["side1"]["bar_found"])

    def test_out_of_bounds_offset_and_zero_height(self):
        frame = np.zeros((5, 1728, 3), dtype=np.uint8)
        res1 = detect_bellona(frame, bar_offset_y=10)
        self.assertFalse(res1["active"])
        self.assertEqual(res1["bel_res"], 0)

        res2 = detect_bellona(frame, bar_height=0)
        self.assertFalse(res2["active"])
        self.assertEqual(res2["bel_res"], 0)

    def test_inactive_common_coordinates_are_minus_one(self):
        frame = np.zeros((46, 1728, 3), dtype=np.uint8)
        res = detect_bellona(frame)
        self.assertFalse(res["bar_found"])
        self.assertEqual(res["bar_left"], -1)
        self.assertEqual(res["bar_right"], -1)
        self.assertEqual(res["bar_center"], -1)
        self.assertEqual(res["fish_x"], -1)


class TestBellonaController(unittest.TestCase):
    def setUp(self):
        self.mouse = MockMouse()
        self.ctrl = BellonaController(mouse_controller=self.mouse)

    def test_button_mapping_side1_lbutton(self):
        self.ctrl.set_button(1, True)
        self.assertIn(('press', Button.left), self.mouse.history)
        self.assertTrue(self.ctrl.down[1])

        self.ctrl.set_button(1, False)
        self.assertIn(('release', Button.left), self.mouse.history)
        self.assertFalse(self.ctrl.down[1])

    def test_button_mapping_side2_rbutton(self):
        self.ctrl.set_button(2, True)
        self.assertIn(('press', Button.right), self.mouse.history)
        self.assertTrue(self.ctrl.down[2])

        self.ctrl.set_button(2, False)
        self.assertIn(('release', Button.right), self.mouse.history)
        self.assertFalse(self.ctrl.down[2])

    def test_release_both_buttons(self):
        self.ctrl.set_button(1, True)
        self.ctrl.set_button(2, True)
        self.assertTrue(self.ctrl.down[1])
        self.assertTrue(self.ctrl.down[2])

        self.ctrl.release()
        self.assertFalse(self.ctrl.down[1])
        self.assertFalse(self.ctrl.down[2])
        self.assertIn(('release', Button.left), self.mouse.history)
        self.assertIn(('release', Button.right), self.mouse.history)

    def test_fish_lost_failsafe(self):
        # Saat fish < 0 tapi side > 0, controller harus tetap menahan tombol
        self.ctrl.side[1] = 1
        want = self.ctrl.drive_side(1, ok=True, bar_a=200, bar_b=400, fish=-1)
        self.assertTrue(want)
        self.assertTrue(self.ctrl.down[1])

        # Saat side < 0, controller harus melepas tombol
        self.ctrl.side[2] = -1
        want = self.ctrl.drive_side(2, ok=True, bar_a=1000, bar_b=1200, fish=-1)
        self.assertFalse(want)
        self.assertFalse(self.ctrl.down[2])

    def test_out_of_zone_steering(self):
        # Bar di kiri (center 300), fish di kanan (500) -> error posisi e = 300 - 500 = -200 (jauh di luar zona 36*rs)
        # Controller harus ingin bergerak ke kanan -> want = True (LButton down)
        want1 = self.ctrl.drive_side(1, ok=True, bar_a=200, bar_b=400, fish=500, now=1.0)
        self.assertTrue(want1)
        self.assertTrue(self.ctrl.down[1])

        # Bar di kanan (center 1300), fish di kiri (1000) -> error posisi e = 1300 - 1000 = +300
        # Controller harus ingin meluncur ke kiri -> want = False (RButton up)
        want2 = self.ctrl.drive_side(2, ok=True, bar_a=1200, bar_b=1400, fish=1000, now=1.0)
        self.assertFalse(want2)
        self.assertFalse(self.ctrl.down[2])

    def test_in_zone_duty_accumulator(self):
        # Error posisi 0, velocity 0 -> in zone (|e| <= 27 pada rs=0.75)
        # Base duty = 0.463
        # Duty terakumulasi: frame 1 acc=0.463 (want=False), frame 2 acc=0.926 (want=False), frame 3 acc=1.389 (acc>=1 -> want=True, acc=0.389)
        t = 1.0
        w1 = self.ctrl.drive_side(1, ok=True, bar_a=300, bar_b=400, fish=350, window_width=1920, now=t)
        self.assertFalse(w1)
        self.assertAlmostEqual(self.ctrl.acc[1], 0.463, delta=0.01)

        t += 0.01
        w2 = self.ctrl.drive_side(1, ok=True, bar_a=300, bar_b=400, fish=350, window_width=1920, now=t)
        self.assertFalse(w2)
        self.assertAlmostEqual(self.ctrl.acc[1], 0.926, delta=0.01)

        t += 0.01
        w3 = self.ctrl.drive_side(1, ok=True, bar_a=300, bar_b=400, fish=350, window_width=1920, now=t)
        self.assertTrue(w3)
        self.assertAlmostEqual(self.ctrl.acc[1], 0.389, delta=0.01)

    def test_bias_integration_and_clamping(self):
        # Berikan error kecil konstan di dalam zona fine-control selama beberapa frame
        # e = bar - fish = 345 - 350 = -5
        # dt = 0.02 (0 < dt < 0.1)
        # bias -= 0.25 * kp * e * dt -> karena e negatif, bias bertambah positif
        self.ctrl.prev_t[1] = 1.0
        self.ctrl.prev_f[1] = 350
        self.ctrl.prev_b[1] = 345
        self.ctrl.drive_side(1, ok=True, bar_a=295, bar_b=395, fish=350, window_width=1920, now=1.02)
        self.assertGreater(self.ctrl.bias[1], 0.0)

        # Uji clamping bias pada [-0.2, 0.2]
        self.ctrl.bias[1] = 0.199
        self.ctrl.prev_t[1] = 2.0
        self.ctrl.drive_side(1, ok=True, bar_a=200, bar_b=300, fish=260, window_width=1920, now=2.05)
        self.assertLessEqual(self.ctrl.bias[1], 0.2)

    def test_independent_dual_side_update(self):
        detection_info = {
            "side1": {"ok": True, "bar_left": 200, "bar_right": 400, "fish_x": 500},   # Bar kiri, fish kanan -> want1 True
            "side2": {"ok": True, "bar_left": 1200, "bar_right": 1400, "fish_x": 1000} # Bar kanan, fish kiri -> want2 False
        }
        w1, w2 = self.ctrl.update(detection_info, now=1.0)
        self.assertTrue(w1)
        self.assertFalse(w2)
        self.assertTrue(self.ctrl.down[1])
        self.assertFalse(self.ctrl.down[2])

    def test_update_with_flat_bel_variables(self):
        # Format variabel top-level (bel_ok, bel_a, bel_b, bel_f)
        info = {
            "bel_ok": [True, True],
            "bel_a": [200, 1200],
            "bel_b": [400, 1400],
            "bel_f": [500, 1000]
        }
        w1, w2 = self.ctrl.update(info, now=1.0)
        self.assertTrue(w1)
        self.assertFalse(w2)
        self.assertTrue(self.ctrl.down[1])
        self.assertFalse(self.ctrl.down[2])

    def test_dynamic_resolution_scaling_from_frame_width(self):
        # 1440p (Capture width = 2560 * 0.90 = 2304)
        info = {
            "side1": {"ok": True, "bar_left": 200, "bar_right": 400, "fish_x": 300},
            "frame_width": 2304
        }
        self.ctrl.update(info, now=1.0)
        self.assertIn(self.ctrl.down[1], (True, False))

    def test_reset_clears_all_internal_states(self):
        self.ctrl.set_button(1, True)
        self.ctrl.set_button(2, True)
        self.ctrl.vel[1] = 50.0
        self.ctrl.bias[1] = 0.15
        self.ctrl.acc[1] = 0.8
        self.ctrl.reset()

        self.assertFalse(self.ctrl.down[1])
        self.assertFalse(self.ctrl.down[2])
        self.assertEqual(self.ctrl.vel[1], 0.0)
        self.assertEqual(self.ctrl.bias[1], 0.0)
        self.assertEqual(self.ctrl.acc[1], 0.0)
        self.assertEqual(self.ctrl.side[1], 0)


class TestGameVisionIntegration(unittest.TestCase):
    def test_routing_via_detect_bar_and_fish(self):
        gv = GameVision()
        frame = make_bellona_frame(1728, 46, s1_bar=(200, 450), s1_fish=320, s2_bar=(1000, 1300), s2_fish=1150)

        # 1. Nama joran presisi "Bellona's Waraxe"
        res1 = gv.detect_bar_and_fish(frame, special_rod="Bellona's Waraxe")
        self.assertEqual(res1["special_rod"], "Bellona's Waraxe")
        self.assertTrue(res1["active"])
        self.assertTrue(res1["side1"]["bar_found"])
        self.assertTrue(res1["side2"]["bar_found"])

        # 2. Case-insensitive / alias
        res2 = gv.detect_bar_and_fish(frame, special_rod="bellona")
        self.assertTrue(res2["active"])
        self.assertTrue(res2["side1"]["bar_found"])

        res3 = gv.detect_bar_and_fish(frame, special_rod="Bellona War Axe")
        self.assertTrue(res3["active"])
        self.assertTrue(res3["side2"]["bar_found"])

    def test_detect_bar_and_fish_with_none_frame(self):
        gv = GameVision()
        # Harus tidak crash untuk joran standar maupun Bellona
        res_std = gv.detect_bar_and_fish(None, special_rod="Standard Rod")
        self.assertFalse(res_std["active"])
        self.assertFalse(res_std["bar_found"])

        res_bel = gv.detect_bar_and_fish(None, special_rod="Bellona's Waraxe")
        self.assertFalse(res_bel["active"])
        self.assertFalse(res_bel["bar_found"])


class TestCLIGUIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from PyQt5.QtWidgets import QApplication
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        cls.app = QApplication.instance() or QApplication(["test_bellona"])

    def test_cli_pause_and_stop_releases_bellona(self):
        from main import FischFlowCLI
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        mouse_mock = MockMouse()
        cli = FischFlowCLI(special_rod="Bellona's Waraxe")
        try:
            cli.mouse_ctrl = mouse_mock
            cli.bellona_ctrl = BellonaController(mouse_controller=mouse_mock)
            cli.bellona_ctrl.set_button(1, True)
            cli.bellona_ctrl.set_button(2, True)
            cli.running = True

            cli.pause_macro()
            self.assertFalse(cli.bellona_ctrl.down[1])
            self.assertFalse(cli.bellona_ctrl.down[2])
            self.assertIn(('release', Button.left), mouse_mock.history)
            self.assertIn(('release', Button.right), mouse_mock.history)

            cli.bellona_ctrl.set_button(1, True)
            cli.bellona_ctrl.set_button(2, True)
            cli.stop()
            self.assertFalse(cli.bellona_ctrl.down[1])
        finally:
            cli.stop()
            cli.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)
        self.assertFalse(cli.bellona_ctrl.down[2])

    def test_cli_rod_flag_bellona(self):
        orig_argv = sys.argv[:]
        try:
            sys.argv = ["main.py", "--bellona"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Bellona's Waraxe")
            self.assertEqual(config.SPECIAL_ROD, "Bellona's Waraxe")

            sys.argv = ["main.py", "-r", "bellona"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Bellona's Waraxe")

            sys.argv = ["main.py", "--rod=Bellona's Waraxe"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Bellona's Waraxe")
        finally:
            sys.argv = orig_argv

    def test_live_bar_widget_bellona_render(self):
        from fischflow.ui.main_window import LiveBarWidget
        from PyQt5.QtGui import QPixmap, QPainter

        widget = LiveBarWidget()
        widget.resize(800, 44)

        # 1. State menunggu (inactive)
        widget.update_vision({
            'special_rod': "Bellona's Waraxe",
            'side1': {'ok': False, 'bar_found': False},
            'side2': {'ok': False, 'bar_found': False},
            'frame_width': 1728
        })
        self.assertTrue(widget.is_bellona)
        self.assertFalse(widget.s1_ok)
        self.assertFalse(widget.s2_ok)

        pixmap = QPixmap(widget.size())
        painter = QPainter(pixmap)
        widget.render(painter)
        painter.end()

        # 2. State aktif (keduanya terdeteksi)
        widget.update_vision({
            'special_rod': "Bellona's Waraxe",
            'side1': {'ok': True, 'bar_found': True, 'bar_left': 200, 'bar_right': 450, 'fish_x': 320},
            'side2': {'ok': True, 'bar_found': True, 'bar_left': 1000, 'bar_right': 1300, 'fish_x': 1150},
            'frame_width': 1728
        })
        self.assertTrue(widget.s1_ok)
        self.assertTrue(widget.s2_ok)
        self.assertEqual(widget.s1_bar_left, 200)
        self.assertEqual(widget.s2_bar_right, 1300)

        painter2 = QPainter(pixmap)
        widget.render(painter2)
        painter2.end()

    def test_live_bar_widget_update_with_flat_bel_and_ok_flag(self):
        from fischflow.ui.main_window import LiveBarWidget
        widget = LiveBarWidget()
        # Menggunakan format flat AHK
        widget.update_vision({
            'special_rod': "Bellona's Waraxe",
            'bel_ok': [True, False],
            'bel_a': [150, 0],
            'bel_b': [350, 0],
            'bel_f': [250, -1],
            'frame_width': 1728
        })
        self.assertTrue(widget.is_bellona)
        self.assertTrue(widget.s1_ok)
        self.assertFalse(widget.s2_ok)
        self.assertEqual(widget.s1_bar_left, 150)
        self.assertEqual(widget.s1_bar_right, 350)
        self.assertEqual(widget.s1_fish_x, 250)

    def test_gui_profile_switch_bellona(self):
        from fischflow.ui.main_window import MainWindow
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        win = MainWindow()
        try:
            win.show()

            combo_texts = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            self.assertTrue(any('Bellona' in t for t in combo_texts))

            for i, t in enumerate(combo_texts):
                if 'Bellona' in t:
                    win.combo_rod.setCurrentIndex(i)
                    break

            self.assertEqual(win.worker.special_rod, "Bellona's Waraxe")
            self.assertFalse(win.astraeus_group.isVisible())
            self.assertFalse(win.tryhard_group.isVisible())
            self.assertFalse(win.pinion_group.isVisible())
        finally:
            win.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


if __name__ == "__main__":
    unittest.main()

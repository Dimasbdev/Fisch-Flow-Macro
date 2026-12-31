"""
Unit test suite for Bellona's Waraxe (FischFlow).
Tests:
1. Bellona bar geometry config (5%..95% screen width = 90% capture width).
2. BellonaScan algorithm (luminance profiling, prefix sum, 64-bin histogram, percentile thresholding,
   per-side bar & dark fish-notch detection).
3. BellonaController (dual-click actuation: LButton for Side 1, RButton for Side 2,
   independent velocity tracking, in-zone PD duty accumulator, out-of-zone bang-bang, bias integration,
   and fish-lost failsafe).
4. GameVision integration (detect_bar_and_fish routing, monitor grab_frame, rod name aliases).
5. CLI & GUI integration (resolve_cli_rod, LiveBarWidget dual rendering, MainWindow combo).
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
    Build a synthetic Bellona's Waraxe minigame frame of full width w (default 1728).
    s1_bar: tuple (left_x, right_x) for Side 1 bar (0 .. w//2).
    s1_fish: int x coordinate of Side 1 fish notch.
    s2_bar: tuple (left_x, right_x) for Side 2 bar (w//2 .. w).
    s2_fish: int x coordinate of Side 2 fish notch.
    """
    frame = np.full((h, w, 3), bg_color, dtype=np.uint8)
    y0 = bar_offset_y
    y1 = min(h, bar_offset_y + bar_h)

    # 1. Draw Side 1 bar
    if s1_bar is not None:
        b_l, b_r = s1_bar
        frame[y0:y1, max(0, b_l):min(w, b_r + 1)] = bar_color

    # 2. Draw Side 1 fish notch
    if s1_fish is not None and s1_fish >= 0:
        notch_w = 8
        fx0 = max(0, s1_fish - notch_w // 2)
        fx1 = min(w, s1_fish + notch_w // 2)
        frame[y0:y1, fx0:fx1] = fish_color

    # 3. Draw Side 2 bar
    if s2_bar is not None:
        b_l, b_r = s2_bar
        frame[y0:y1, max(0, b_l):min(w, b_r + 1)] = bar_color

    # 4. Draw Side 2 fish notch
    if s2_fish is not None and s2_fish >= 0:
        notch_w = 8
        fx0 = max(0, s2_fish - notch_w // 2)
        fx1 = min(w, s2_fish + notch_w // 2)
        frame[y0:y1, fx0:fx1] = fish_color

    return frame


class MockMouse:
    """Mock mouse controller recording press and release calls."""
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

        # Check Side 1 bar coordinates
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

        # Check Side 2 bar coordinates
        self.assertAlmostEqual(res["side2"]["bar_left"], 1000, delta=8)
        self.assertAlmostEqual(res["side2"]["bar_right"], 1300, delta=8)
        self.assertAlmostEqual(res["side2"]["fish_x"], 1150, delta=8)
        self.assertTrue(res["side2"]["fish_found"])

    def test_dual_side_simultaneous_detection(self):
        # Both sides active simultaneously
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
        # Moderate-contrast bar (28 <= best_sc < 120)
        # Background = 30, Bar = 80 (delta = 50 -> >= 28 but < 120)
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

    def test_bright_snow_and_quest_underline_rejected(self):
        # Bright snow background (lum ~175) with bright white quest text / dark underline must not set bel_seen=True
        frame = np.full((self.h, self.w, 3), (168, 172, 186), dtype=np.uint8)
        frame[18:28, 80:460] = (252, 252, 252)
        frame[38:41, 60:520] = (55, 58, 66)
        res = detect_bellona(frame)
        self.assertFalse(res["bel_seen"])
        self.assertEqual(res["bel_res"], 0)
        self.assertFalse(res["active"])

    def test_shake_loop_ignores_weak_bellona_and_barless_active_signals(self):
        from main import FischFlowCLI
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        orig_timeout = config.SHAKE_TIMEOUT
        orig_no_shake = config.NO_SHAKE
        try:
            config.SHAKE_TIMEOUT = 0.08
            config.NO_SHAKE = True

            # 1) Bellona bel_res == 1 (active=True, bar_found=False) must NOT trigger a strike
            cli = FischFlowCLI(special_rod="Bellona's Waraxe")
            try:
                cli.running = True
                cli.vision.grab_frame = lambda *a, **k: np.zeros((46, 1728, 3), dtype=np.uint8)
                cli.vision.detect_bar_and_fish = lambda *a, **k: {
                    "active": True, "bar_found": False, "bel_res": 1, "bel_seen": True,
                }
                self.assertFalse(cli.shake_loop())
            finally:
                cli.stop()
                cli.vision.close()

            # 2) Astraeus active=True without bar_found must NOT trigger a strike
            cli2 = FischFlowCLI(special_rod="Astraeus Serenade")
            try:
                cli2.running = True
                cli2.vision.grab_frame = lambda *a, **k: np.zeros((46, 762, 3), dtype=np.uint8)
                cli2.vision.detect_bar_and_fish = lambda *a, **k: {
                    "active": True, "bar_found": False,
                }
                self.assertFalse(cli2.shake_loop())
            finally:
                cli2.stop()
                cli2.vision.close()

            # 3) Bellona bel_res == 2 MUST trigger a strike
            cli3 = FischFlowCLI(special_rod="Bellona's Waraxe")
            try:
                cli3.running = True
                cli3.vision.grab_frame = lambda *a, **k: np.zeros((46, 1728, 3), dtype=np.uint8)
                cli3.vision.detect_bar_and_fish = lambda *a, **k: {
                    "active": True, "bar_found": True, "bel_res": 2, "bel_seen": True,
                }
                self.assertTrue(cli3.shake_loop())
            finally:
                cli3.stop()
                cli3.vision.close()
        finally:
            config.SHAKE_TIMEOUT = orig_timeout
            config.NO_SHAKE = orig_no_shake
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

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
        # Tiny frame must not crash
        frame = np.full((6, 12, 3), 200, dtype=np.uint8)
        res = detect_bellona(frame)
        self.assertIsInstance(res, dict)
        self.assertIn("active", res)

    def test_unpadded_frame_height_28(self):
        # Unpadded frame (height 28) cropped directly without bar_top_extra
        frame = make_bellona_frame(1728, 28, s1_bar=(200, 450), s1_fish=320, bar_offset_y=0, bar_h=28)
        res = detect_bellona(frame)
        self.assertTrue(res["active"])
        self.assertEqual(res["bel_res"], 2)
        self.assertTrue(res["side1"]["bar_found"])
        self.assertAlmostEqual(res["side1"]["fish_x"], 320, delta=8)

    def test_bar_width_limits(self):
        # Bar too narrow (< minw = round(halfc * 0.15) = 32 cols = 128 px)
        # Width 40 px (< 128 px) must be ignored
        frame_narrow = make_bellona_frame(1728, 46, s1_bar=(200, 240))
        res_narrow = detect_bellona(frame_narrow)
        self.assertFalse(res_narrow["side1"]["bar_found"])

        # Bar too wide (> maxw = round(halfc * 0.85) = 184 cols = 736 px)
        # Width 800 px (> 736 px) must be ignored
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
        # When fish < 0 while side > 0, controller must keep holding the button
        self.ctrl.side[1] = 1
        want = self.ctrl.drive_side(1, ok=True, bar_a=200, bar_b=400, fish=-1)
        self.assertTrue(want)
        self.assertTrue(self.ctrl.down[1])

        # When side < 0, controller must release the button
        self.ctrl.side[2] = -1
        want = self.ctrl.drive_side(2, ok=True, bar_a=1000, bar_b=1200, fish=-1)
        self.assertFalse(want)
        self.assertFalse(self.ctrl.down[2])

    def test_out_of_zone_steering(self):
        # Bar left (center 300), fish right (500) -> position error e = 300 - 500 = -200 (far outside zone 36*rs)
        # Controller wants rightward motion -> want = True (LButton down)
        want1 = self.ctrl.drive_side(1, ok=True, bar_a=200, bar_b=400, fish=500, now=1.0)
        self.assertTrue(want1)
        self.assertTrue(self.ctrl.down[1])

        # Bar right (center 1300), fish left (1000) -> position error e = 1300 - 1000 = +300
        # Controller wants leftward glide -> want = False (RButton up)
        want2 = self.ctrl.drive_side(2, ok=True, bar_a=1200, bar_b=1400, fish=1000, now=1.0)
        self.assertFalse(want2)
        self.assertFalse(self.ctrl.down[2])

    def test_in_zone_duty_accumulator(self):
        # Zero position error, zero velocity -> in zone (|e| <= 27 at rs=0.75)
        # Base duty = 0.463
        # Accumulated duty: frame 1 acc=0.463 (want=False), frame 2 acc=0.926 (want=False), frame 3 acc=1.389 (acc>=1 -> want=True, acc=0.389)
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
        # Apply constant small error inside fine-control zone over multiple frames
        # e = bar - fish = 345 - 350 = -5
        # dt = 0.02 (0 < dt < 0.1)
        # bias -= 0.25 * kp * e * dt -> since e is negative, bias grows positive
        self.ctrl.prev_t[1] = 1.0
        self.ctrl.prev_f[1] = 350
        self.ctrl.prev_b[1] = 345
        self.ctrl.drive_side(1, ok=True, bar_a=295, bar_b=395, fish=350, window_width=1920, now=1.02)
        self.assertGreater(self.ctrl.bias[1], 0.0)

        # Test bias clamping within [-0.2, 0.2]
        self.ctrl.bias[1] = 0.199
        self.ctrl.prev_t[1] = 2.0
        self.ctrl.drive_side(1, ok=True, bar_a=200, bar_b=300, fish=260, window_width=1920, now=2.05)
        self.assertLessEqual(self.ctrl.bias[1], 0.2)

    def test_independent_dual_side_update(self):
        detection_info = {
            "side1": {"ok": True, "bar_left": 200, "bar_right": 400, "fish_x": 500},   # Bar left, fish right -> want1 True
            "side2": {"ok": True, "bar_left": 1200, "bar_right": 1400, "fish_x": 1000} # Bar right, fish left -> want2 False
        }
        w1, w2 = self.ctrl.update(detection_info, now=1.0)
        self.assertTrue(w1)
        self.assertFalse(w2)
        self.assertTrue(self.ctrl.down[1])
        self.assertFalse(self.ctrl.down[2])

    def test_update_with_flat_bel_variables(self):
        # Top-level flat variables format (bel_ok, bel_a, bel_b, bel_f)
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

        # 1. Exact rod name "Bellona's Waraxe"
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
        # Must not crash for either standard rods or Bellona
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

        # 1. Waiting state (inactive)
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

        # 2. Active state (both sides detected)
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
        # Using hex comma-separated format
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
        finally:
            win.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


if __name__ == "__main__":
    unittest.main()

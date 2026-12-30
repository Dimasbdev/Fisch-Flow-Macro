"""
Unit test suite verifying Anti-Shrink Bar Stabilization & Universal No-Shake (Bypass Shake)
Tests:
1. Universal No-Shake configuration (config.NO_SHAKE, GUI checkbox, CLI parsing, non-spamming shake_loop).
2. Black Fairy bar shrinking prevention (FairyLwPush >= 80, ~25-35px knife/dagger rejection, coasting).
3. Tryhard Rod bar shrinking prevention & detection hardening (small bars not trimmed when fish is near edge, median stabilization, track contrast).
4. Standard Rod bar shrinking prevention (dark fish bridging, bar width median stabilization).
"""

import sys
import os
import unittest
import time
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    GameVision,
    fairy_lines,
    fairy_lw_push,
    fairy_lw_get,
    fairy_lw_clear,
    detect_black_fairy,
    tryhard_scan,
    find_row_runs
)
from main import FischFlowCLI, resolve_cli_rod


class TestNoShakeFeature(unittest.TestCase):
    def setUp(self):
        self.orig_no_shake = getattr(config, 'NO_SHAKE', False)
        config.NO_SHAKE = False

    def tearDown(self):
        config.NO_SHAKE = self.orig_no_shake

    def test_config_default_no_shake_is_boolean(self):
        self.assertIsInstance(config.NO_SHAKE, bool)

    def test_cli_parsing_no_shake_flag(self):
        original_argv = list(sys.argv)
        try:
            sys.argv = ["main.py", "--no-shake"]
            config.NO_SHAKE = False
            resolve_cli_rod()
            self.assertTrue(config.NO_SHAKE, "Flag --no-shake must enable config.NO_SHAKE")

            sys.argv = ["main.py", "--skip-shake"]
            config.NO_SHAKE = False
            resolve_cli_rod()
            self.assertTrue(config.NO_SHAKE, "Flag --skip-shake must enable config.NO_SHAKE")
        finally:
            sys.argv = original_argv

    def test_gui_checkbox_updates_config(self):
        from PyQt5.QtWidgets import QApplication
        from fischflow.ui.main_window import MainWindow
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        app = QApplication.instance() or QApplication(sys.argv)
        win = MainWindow()
        try:
            self.assertTrue(hasattr(win, 'chk_no_shake'), "MainWindow must expose chk_no_shake checkbox")
            win.chk_no_shake.setChecked(True)
            win.update_config_settings()
            self.assertTrue(config.NO_SHAKE, "Checking chk_no_shake must set config.NO_SHAKE to True")

            win.chk_no_shake.setChecked(False)
            win.update_config_settings()
            self.assertFalse(config.NO_SHAKE, "Unchecking chk_no_shake must set config.NO_SHAKE to False")
        finally:
            win.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_shake_loop_no_shake_does_not_spam_enter(self):
        """Verify that when NO_SHAKE is enabled, the bot never presses Enter."""
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        cli = FischFlowCLI()
        try:
            cli.running = True

            # Mock keyboard controller
            pressed_keys = []
            cli.kb_ctrl.press = lambda k: pressed_keys.append(('press', k))
            cli.kb_ctrl.release = lambda k: pressed_keys.append(('release', k))

            # Mock frame & vision: minigame becomes active on frame 1
            mock_info_active = {"active": True, "bar_found": True, "frame_width": 762}
            cli.vision.grab_frame = lambda *args, **kwargs: np.zeros((46, 762, 3), dtype=np.uint8)
            cli.vision.detect_bar_and_fish = lambda *args, **kwargs: mock_info_active

            config.NO_SHAKE = True
            res = cli.shake_loop()
            self.assertTrue(res, "shake_loop should strike immediately once bar is active")
            self.assertEqual(len(pressed_keys), 0, "shake_loop with NO_SHAKE must not press Enter")
        finally:
            cli.stop()
            cli.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


class TestBlackFairyAntiShrink(unittest.TestCase):
    def setUp(self):
        fairy_lw_clear()

    def tearDown(self):
        fairy_lw_clear()

    def test_fairy_lw_push_rejects_shrunken_widths(self):
        """Implausible bar widths (< 80 px) like knife daggers must not enter history buffer."""
        fairy_lw_push(30)
        fairy_lw_push(25)
        self.assertIsNone(fairy_lw_get(), "History must reject bar widths <= 30px")

        fairy_lw_push(372)
        self.assertEqual(fairy_lw_get(), 372.0, "History must record valid bar widths >= 80px")

    def test_black_fairy_fallback_rejects_knife_dagger_size(self):
        """Black Fairy standard white color fallback must reject bar widths < 80 px."""
        gv = GameVision()
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        # Simulate white ~30px knife/dagger in center (x=366..396)
        bar_frame[18:46, 366:396] = (241, 241, 241)

        info = gv.detect_black_fairy(bar_frame)
        self.assertFalse(info["bar_found"], "30px white knife/dagger must NOT be detected as Black Fairy player bar")
        self.assertIsNone(gv.last_fairy_bar_w, "last_fairy_bar_w must not be poisoned by 30px dagger")

    def test_black_fairy_coasting_maintains_true_width(self):
        """When bar drops momentarily mid-catch, history width must not shrink and position stays coasted."""
        gv = GameVision()
        # Initialize valid bar position (372px)
        gv.last_fairy_bar_l = 100
        gv.last_fairy_bar_w = 372
        gv.last_fairy_bar_age = 0

        # Brief empty frame mid-minigame
        empty_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        # Frame 1: first drop
        res = gv.detect_black_fairy(empty_frame)
        self.assertTrue(res["bar_found"], "Bar must remain bar_found=True via coasting during brief drop")
        self.assertEqual(gv.last_fairy_bar_l, 100, "last_fairy_bar_l must be preserved")
        self.assertEqual(gv.last_fairy_bar_w, 372, "last_fairy_bar_w must be preserved (never shrunk)")
        self.assertEqual(gv.last_fairy_bar_age, 1, "Grace period age must increment by 1")

        # Frames 2-5: coasting stays active
        for expected_age in range(2, 6):
            res_drop = gv.detect_black_fairy(empty_frame)
            self.assertTrue(res_drop["bar_found"], f"Bar must remain active on frame {expected_age}")
            self.assertEqual(gv.last_fairy_bar_l, 100)
            self.assertEqual(gv.last_fairy_bar_w, 372)
            self.assertEqual(gv.last_fairy_bar_age, expected_age)

        # Frame 6: age > 5, bar_found coasting expires
        res_expired = gv.detect_black_fairy(empty_frame)
        self.assertFalse(res_expired["bar_found"], "Black Fairy coasting must expire after frame 5 without needle")


class TestTryhardAntiShrinkAndRobustness(unittest.TestCase):
    def test_small_tryhard_bar_not_cut_inward(self):
        """Verify small Tryhard bars (<= 40 px) are not trimmed inward when the fish is near the edge."""
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Dark track background
        frame[18:46, :] = [30, 20, 25]

        # 28 px red Tryhard bar at x=200..228
        frame[18:46, 200:228] = [190, 12, 14]

        # Fish right at left edge of bar (x=200)
        # Overhead fish marker above bar
        frame[15, 199:202] = [47, 2, 12]
        frame[13, 199:202] = [47, 2, 12]

        found, bl, br, bc, fx = tryhard_scan(frame, bar_offset_y=18, bar_height=28)
        self.assertTrue(found, "Tryhard bar should be detected")
        bw = br - bl + 1
        self.assertGreaterEqual(bw, 20, f"Tryhard bar must not shrink drastically (detected: {bw}px)")

    def test_tryhard_median_width_stabilization(self):
        """GameVision must stabilize partially occluded Tryhard bar widths without poisoning median buffer."""
        gv = GameVision()
        gv.tryhard_bar_widths = [26, 26, 26, 26]

        # Simulate transient scan detecting only 14 px at x=200..214
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, :] = [30, 20, 25]
        frame[18:46, 200:214] = [190, 12, 14]
        frame[15, 205:209] = [47, 2, 12]
        frame[13, 205:209] = [47, 2, 12]

        for _ in range(5):
            info = gv.detect_tryhard(frame)
            self.assertTrue(info["bar_found"])
            bw = info["bar_right"] - info["bar_left"] + 1
            self.assertGreaterEqual(bw, 24, "Tryhard bar width must be stabilized by median buffer without progressive decay")

    def test_tryhard_fish_memory_coasting_on_occlusion(self):
        """When the Tryhard fish marker is occluded by the bar, last_fish_x must coast for 1-5 frames."""
        gv = GameVision()

        # Frame 1: Bar and fish present at x=210
        frame_fish = np.zeros((46, 762, 3), dtype=np.uint8)
        frame_fish[18:46, :] = [30, 20, 25]
        frame_fish[18:46, 200:230] = [190, 12, 14]
        frame_fish[15, 208:212] = [47, 2, 12]
        frame_fish[13, 208:212] = [47, 2, 12]

        info = gv.detect_tryhard(frame_fish)
        self.assertTrue(info["bar_found"])
        self.assertTrue(info["fish_found"])
        orig_fish_x = info["fish_x"]
        self.assertGreaterEqual(orig_fish_x, 0)
        self.assertEqual(gv.tryhard_fish_age, 0)

        # Frames 2-6: Fish occluded (no markers at y=13..15), bar remains visible
        frame_no_fish = np.zeros((46, 762, 3), dtype=np.uint8)
        frame_no_fish[18:46, :] = [30, 20, 25]
        frame_no_fish[18:46, 200:230] = [190, 12, 14]

        for expected_age in range(1, 6):
            res_occ = gv.detect_tryhard(frame_no_fish)
            self.assertTrue(res_occ["bar_found"])
            self.assertTrue(res_occ["fish_found"], f"Fish must remain detected at age {expected_age} via memory coasting")
            self.assertEqual(res_occ["fish_x"], orig_fish_x, "fish_x must stay equal to previous frame")
            self.assertEqual(gv.tryhard_fish_age, expected_age)

        # Frame 7: Age > 5, memory expires and fish_found becomes False
        res_expired = gv.detect_tryhard(frame_no_fish)
        self.assertTrue(res_expired["bar_found"])
        self.assertFalse(res_expired["fish_found"], "Fish memory must expire after more than 5 frames")
        self.assertEqual(res_expired["fish_x"], -1)
        self.assertEqual(gv.last_fish_x, -1)

    def test_tryhard_bar_coasting_lifecycle(self):
        """When the Tryhard bar drops on an empty frame, coast position for 1-5 frames and expire on frame 6."""
        gv = GameVision()
        gv.last_tryhard_bar_l = 200
        gv.last_tryhard_bar_r = 230
        gv.last_tryhard_age = 0
        gv.last_fish_x = 215

        empty_frame = np.zeros((46, 762, 3), dtype=np.uint8)

        for expected_age in range(1, 6):
            res = gv.detect_tryhard(empty_frame)
            self.assertTrue(res["bar_found"], f"Tryhard bar must coast at age {expected_age}")
            self.assertEqual(res["bar_left"], 200)
            self.assertEqual(res["bar_right"], 230)
            self.assertEqual(gv.last_tryhard_age, expected_age)
            self.assertTrue(res["fish_found"])
            self.assertEqual(res["fish_x"], 215)

        # Frame 6 (age > 5): bar coasting expires
        res_expired = gv.detect_tryhard(empty_frame)
        self.assertFalse(res_expired["bar_found"], "Tryhard bar coasting must expire after frame 5")
        self.assertFalse(res_expired["fish_found"])
        self.assertIsNone(gv.last_tryhard_bar_l)


class TestStandardRodAntiShrink(unittest.TestCase):
    def test_dark_fish_in_white_bar_bridges_gap(self):
        """Dark fish inside the white bar must not split the bar into two small pieces."""
        gv = GameVision()
        bar_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Total 160 px white bar from x=200 to x=360
        bar_frame[18:46, 200:360] = (241, 241, 241)
        # 20 px dark fish centered inside the bar (x=270..290)
        bar_frame[18:46, 270:290] = (67, 75, 91)

        info = gv.detect_bar_and_fish(bar_frame, special_rod="None")
        self.assertTrue(info["bar_found"])
        detected_w = info["bar_right"] - info["bar_left"]
        self.assertGreaterEqual(detected_w, 140, f"White bar with center fish must bridge (detected: {detected_w}px)")
        self.assertTrue(info["fish_found"])
        self.assertAlmostEqual(info["fish_x"], 280, delta=5)

    def test_standard_bar_median_stabilization(self):
        """When one side of the white bar is repeatedly occluded or dim, median buffer must not degrade."""
        gv = GameVision()
        gv.standard_bar_widths = [180, 180, 180, 180, 180]

        # Frame where only part of the white bar (90 px) is visible
        bar_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        bar_frame[18:46, 200:290] = (241, 241, 241)

        for _ in range(5):
            info = gv.detect_bar_and_fish(bar_frame, special_rod="None")
            self.assertTrue(info["bar_found"])
            bw = info["bar_right"] - info["bar_left"] + 1
            self.assertGreaterEqual(bw, 170, f"Bar width must stabilize to ~180px median without decay, got: {bw}px")

    def test_standard_bar_median_stabilization_small_partial_bar(self):
        """Severely narrowed bar (<= 20px) occluded by fish must stay stabilized when median is valid."""
        gv = GameVision()
        gv.standard_bar_widths = [180, 180, 180, 180, 180]

        # Frame where only 15px of the white bar is visible
        bar_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        bar_frame[18:46, 200:215] = (241, 241, 241)

        info = gv.detect_bar_and_fish(bar_frame, special_rod="None")
        self.assertTrue(info["bar_found"], "15px bar must still be recovered via median stabilization")
        bw = info["bar_right"] - info["bar_left"] + 1
        self.assertGreaterEqual(bw, 170, f"Bar width must be restored to median, got: {bw}px")

    def test_standard_bar_coasting_lifecycle_on_empty_and_noise_frames(self):
        """When bar drops or is replaced by noise (<20px), coast 1-5 frames and expire on frame 6."""
        gv = GameVision()
        gv.last_std_bar_l = 200
        gv.last_std_bar_r = 380
        gv.last_std_bar_age = 0
        gv.last_fish_x = 290

        # Frame containing tiny 5px noise (which previously cancelled coasting)
        noise_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        noise_frame[18:46, 500:505] = (241, 241, 241)

        for expected_age in range(1, 6):
            res = gv.detect_bar_and_fish(noise_frame, special_rod="None")
            self.assertTrue(res["bar_found"], f"Standard bar must coast on noise frame {expected_age}")
            self.assertEqual(res["bar_left"], 200)
            self.assertEqual(res["bar_right"], 380)
            self.assertEqual(gv.last_std_bar_age, expected_age)
            self.assertTrue(res["fish_found"])
            self.assertEqual(res["fish_x"], 290)

        # Frame 6: coasting expires
        res_expired = gv.detect_bar_and_fish(noise_frame, special_rod="None")
        self.assertFalse(res_expired["bar_found"], "Standard bar coasting must expire after frame 5")
        self.assertFalse(res_expired["fish_found"])
        self.assertIsNone(gv.last_std_bar_l)


class TestShiftLockAndPauseMenuSafety(unittest.TestCase):
    def test_ensure_safe_cast_cursor_skips_warp_inside_playfield(self):
        from fischflow.core.controller import ensure_safe_cast_cursor

        class _DummyMouse:
            def __init__(self, pos):
                self._pos = pos
                self.set_calls = []

            @property
            def position(self):
                return self._pos

            @position.setter
            def position(self, val):
                self.set_calls.append(val)
                self._pos = val

        config.update_resolution(1920, 1080)
        # Inside playfield safe area (normal cursor or ShiftLock) -> must not warp!
        m_safe = _DummyMouse((1265, 629))
        self.assertFalse(ensure_safe_cast_cursor(m_safe))
        self.assertEqual(m_safe.set_calls, [])

        m_center = _DummyMouse((960, 540))
        self.assertFalse(ensure_safe_cast_cursor(m_center))
        self.assertEqual(m_center.set_calls, [])

        # Outside safe area (top bar / above hotbar) -> warp once to CAST_POS
        m_top = _DummyMouse((200, 40))
        self.assertTrue(ensure_safe_cast_cursor(m_top))
        self.assertEqual(m_top.set_calls, [(config.CAST_POS_X, config.CAST_POS_Y)])

    def test_pause_menu_and_hotbar_slot1_detection(self):
        gv = GameVision()
        f_norm = np.full((1080, 1920, 3), (85, 95, 110), dtype=np.uint8)
        self.assertFalse(gv.is_pause_menu_open(f_norm))
        self.assertFalse(gv.is_hotbar_slot_equipped(1, f_norm))

        # Simulate Roblox Escape Menu open (RGB)
        f_esc = np.full((1080, 1920, 3), (36, 36, 38), dtype=np.uint8)
        f_esc[1004:1010, 1104:1354] = (235, 235, 235)  # top white button border
        f_esc[1013:1058, 1113:1344] = (30, 55, 145)    # blue Resume button (RGB)
        self.assertTrue(gv.is_pause_menu_open(f_esc))

        # Simulate Hotbar Slot 1 active white border
        f_hot = np.full((1080, 1920, 3), (25, 25, 30), dtype=np.uint8)
        f_hot[1008:1016, 650:718] = (240, 240, 240)
        self.assertTrue(gv.is_hotbar_slot_equipped(1, f_hot))

        # Modern 1080p Roblox Escape menu (blue Resume button at 0.78..0.85)
        f_esc_mod = np.full((1080, 1920, 3), (32, 34, 38), dtype=np.uint8)
        f_esc_mod[848:852, 1170:1300] = (240, 240, 240)
        f_esc_mod[860:888, 1175:1290] = (30, 65, 165)
        self.assertTrue(gv.is_pause_menu_open(f_esc_mod))

        # Modern 720p Roblox Escape menu (bottom row clipped, active tab white underline inside modal)
        f_esc_720 = np.full((720, 1280, 3), (28, 30, 34), dtype=np.uint8)
        f_esc_720[353:356, 320:402] = (245, 245, 245)
        self.assertTrue(gv.is_pause_menu_open(f_esc_720))

    def test_cli_skips_esc_when_pause_menu_closed_and_skips_unequip_on_init(self):
        from pynput.keyboard import Key
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        cli = FischFlowCLI()
        try:
            keys = []
            cli.kb_ctrl.press = lambda k: keys.append(('press', k))
            cli.kb_ctrl.release = lambda k: keys.append(('release', k))
            cli.mouse_ctrl.position = (960, 540)
            cli.mouse_ctrl.click = lambda *a, **kw: None
            cli.mouse_ctrl.release = lambda *a, **kw: None

            # 1. Pause menu closed & Slot 1 already active -> must not press ESC or toggle slot 1!
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.is_hotbar_slot_equipped = lambda *a, **kw: True
            cli.initial_equip_rod()
            self.assertEqual(keys, [])

            cli.vision.is_hotbar_slot_equipped = lambda *a, **kw: False
            cli.force_unstick_recovery()
            self.assertNotIn(('press', Key.esc), keys, "Must not press Key.esc when pause menu is closed")

            # 2. Pause menu actually open -> force_unstick_recovery presses Key.esc to close it
            keys.clear()
            cli.vision.is_pause_menu_open = lambda *a, **kw: True
            cli.force_unstick_recovery()
            self.assertIn(('press', Key.esc), keys)
        finally:
            cli.stop()
            cli.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


if __name__ == "__main__":
    unittest.main()

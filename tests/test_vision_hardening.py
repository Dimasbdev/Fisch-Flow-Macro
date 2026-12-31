"""
Regression & hardening test suite for FischFlow:
1. Standard rod: stray white noise rejection (no min/max sweep), phantom fish rejection (no global median),
   and 1-5 frame fish occlusion coasting.
2. Astraeus Serenade: anti-shrink history protection, arrow-fallback run selection, inactive state reset.
3. Black Fairy: run-based fallback fish selection immune to distant phantoms.
4. BarOverlay: strictly paints below CV capture area (non-overlapping) & repaint throttling.
5. Config: update_screen_resolution synchronizes MONITOR_FAIRY_REGION & BELLONA_BAR_* globals.
6. ReelController: velocity-spike clamping across small dt or long gaps.
"""

import os
import sys
import time
import unittest
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    GameVision,
    detect_astraeus,
    detect_black_fairy,
)
from fischflow.core.controller import ReelController


class TestStandardRodHardening(unittest.TestCase):
    def test_stray_white_block_does_not_stretch_bar(self):
        """Stray white block on right strip edge must not stretch bar_right to x=759."""
        gv = GameVision()
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, 100:400] = (241, 241, 241)
        frame[18:46, 700:760] = (241, 241, 241)
        frame[18:46, 245:250] = (67, 75, 91)

        info = gv.detect_bar_and_fish(frame, special_rod="None")
        self.assertTrue(info["bar_found"])
        self.assertEqual(info["bar_left"], 100)
        self.assertEqual(info["bar_right"], 399)
        self.assertAlmostEqual(info["bar_center"], 249, delta=2)

    def test_phantom_fish_does_not_pull_median(self):
        """Two dark stripes (real fish x=121 + phantom x=601) must not average to median x=361."""
        gv = GameVision()
        f1 = np.zeros((46, 762, 3), dtype=np.uint8)
        f1[18:46, 100:400] = (241, 241, 241)
        f1[18:46, 119:124] = (67, 75, 91)
        info1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertAlmostEqual(info1["fish_x"], 121, delta=2)

        f2 = f1.copy()
        f2[18:46, 599:604] = (67, 75, 91)
        info2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(info2["fish_found"])
        self.assertAlmostEqual(info2["fish_x"], 121, delta=3)

    def test_fish_occlusion_coasting_while_bar_visible(self):
        """While bar stays visible and fish is occluded 1-5 frames, keep fish position then expire on frame 6."""
        gv = GameVision()
        f_with_fish = np.zeros((46, 762, 3), dtype=np.uint8)
        f_with_fish[18:46, 200:360] = (241, 241, 241)
        f_with_fish[18:46, 278:283] = (67, 75, 91)
        info1 = gv.detect_bar_and_fish(f_with_fish, special_rod="None")
        self.assertTrue(info1["fish_found"])
        self.assertAlmostEqual(info1["fish_x"], 280, delta=2)

        f_occluded = np.zeros((46, 762, 3), dtype=np.uint8)
        f_occluded[18:46, 200:360] = (241, 241, 241)
        for _ in range(5):
            res = gv.detect_bar_and_fish(f_occluded, special_rod="None")
            self.assertTrue(res["bar_found"])
            self.assertTrue(res["fish_found"])
            self.assertAlmostEqual(res["fish_x"], 280, delta=2)

        res_exp = gv.detect_bar_and_fish(f_occluded, special_rod="None")
        self.assertTrue(res_exp["bar_found"])
        self.assertFalse(res_exp["fish_found"])
        self.assertEqual(res_exp["fish_x"], -1)

    def test_standard_rod_rejects_snow_and_wide_track_borders(self):
        """Bluish snow above bar & wide horizontal track borders must not disrupt bar/fish detection."""
        gv = GameVision()
        # Simulate extended 90x762 capture (y=892..982):
        # Upper rows (0..45) contain bluish snow [214, 218, 244]
        # Lower rows (45..85) contain dark track & neutral white bar [241, 241, 241] at x=250..598
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[0:45, 50:700] = (214, 218, 244)  # bluish snow
        frame[45:85, :] = (32, 34, 42)          # dark track
        frame[45:85, 250:599] = (241, 241, 241) # neutral white bar
        # Horizontal COLOR_FISH-like track borders on left & right ends (width 55-60 px, height 3 px)
        frame[46:49, 0:55] = (67, 75, 91)
        frame[46:49, 700:760] = (67, 75, 91)
        # True narrow full-height vertical fish line at x=316..320
        frame[47:83, 316:321] = (67, 75, 91)

        info = gv.detect_bar_and_fish(frame, special_rod="None")
        self.assertTrue(info["bar_found"])
        self.assertAlmostEqual(info["bar_left"], 250, delta=2)
        self.assertAlmostEqual(info["bar_right"], 598, delta=2)
        self.assertTrue(info["fish_found"])
        self.assertAlmostEqual(info["fish_x"], 318, delta=2)

        # If true fish is lost (occluded by slash), wide borders at x=0..55 and x=700..760 must NOT be picked
        frame_no_fish = frame.copy()
        frame_no_fish[47:83, 316:321] = (241, 241, 241)
        gv_fresh = GameVision()
        info_nf = gv_fresh.detect_bar_and_fish(frame_no_fish, special_rod="None")
        self.assertTrue(info_nf["bar_found"])
        self.assertFalse(info_nf["fish_found"], "Wide horizontal border must not be selected as fish")

    def test_standard_rod_translucent_bar_recovery_and_progress_bar_rejection(self):
        """When fish exits standard bar turning it olive/brown + white slash appears, keep bar tracked and reject lower progress bar."""
        gv = GameVision()
        f1 = np.full((90, 762, 3), (32, 40, 48), dtype=np.uint8)
        f1[18:48, 50:390] = (241, 241, 241)
        f1[85:90, 171:700] = (255, 255, 255)
        f1[12:52, 220:224] = (67, 75, 91)
        r1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertTrue(r1["bar_found"])
        self.assertLessEqual(abs(r1["bar_left"] - 50), 2)
        self.assertLessEqual(abs(r1["bar_right"] - 389), 2)

        f2 = np.full((90, 762, 3), (32, 40, 48), dtype=np.uint8)
        f2[18:48, 25:365] = (81, 76, 62)
        f2[18:48, 390:405] = (250, 250, 250)
        f2[85:90, 171:700] = (255, 255, 255)
        f2[6:17, 329:332] = (67, 75, 91)  # upper fish tip above bar (+108px)
        r2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(r2["bar_found"])
        self.assertLessEqual(abs(r2["bar_left"] - 25), 3)
        self.assertLessEqual(abs(r2["bar_right"] - 364), 3)
        self.assertTrue(r2["fish_found"])
        self.assertLessEqual(abs(r2["fish_x"] - 330), 3)

        # Frame 3: minigame finished (no dark track, only bright snow + orange "Grants infinite Strength" tooltip)
        f3 = np.full((90, 762, 3), (215, 222, 232), dtype=np.uint8)
        f3[24:44, 150:600] = (230, 100, 20)
        for _ in range(6):
            r3 = gv.detect_bar_and_fish(f3, special_rod="None")
        self.assertFalse(r3["bar_found"], "Post-catch tooltip without dark track must not stall minigame loop")

    def test_standard_rod_rejects_post_catch_bait_tooltip_band(self):
        """Post-catch bait tooltip strip (14px height + snow/brown rock) must not lock a false _std_band."""
        gv = GameVision()
        gv.standard_bar_widths = [342] * 6
        f_bait = np.full((90, 762, 3), (120, 118, 112), dtype=np.uint8)
        f_bait[:, :280] = (72, 48, 42)  # dark left-side rock (<75,<75,<85 but >65)
        # Thin 14px lower text strip (similar to "Current Bait: Seaweed")
        f_bait[76:90, 360:435] = (230, 230, 230)
        res = gv.detect_bar_and_fish(f_bait, special_rod="None")
        self.assertFalse(res["bar_found"], "Thin <=15px post-catch tooltip text must not be detected as bar")

    def test_standard_rod_rejects_multiline_colored_bait_tooltip_over_black_water(self):
        """Post-catch colorful bait tooltip lines over dark water must not keep warm standard bar locked active."""
        gv = GameVision()
        gv.standard_bar_widths = [440] * 6
        gv.last_std_bar_l = 100
        gv.last_std_bar_r = 540
        gv._std_band = (0, 30)

        f_tip = np.zeros((90, 762, 3), dtype=np.uint8)
        # Simulated multi-line colored bait tooltip text with dark horizontal gaps
        f_tip[22:28, 120:520] = (180, 120, 150)
        f_tip[34:40, 160:470] = (200, 120, 60)
        f_tip[46:52, 110:560] = (80, 150, 210)
        for _ in range(7):
            res = gv.detect_bar_and_fish(f_tip, special_rod="None")
        self.assertFalse(res["active"], "Multi-line colored bait tooltip must not trap standard rod in REELING")

    def test_standard_rod_reacquires_brown_bar_after_blink(self):
        """If bar blinks >5 frames then reappears brown (heavy fish outside bar), vision must reacquire the brown bar."""
        gv = GameVision()
        gv.standard_bar_widths = [349] * 6
        f_brown = np.full((90, 762, 3), (125, 118, 108), dtype=np.uint8)
        f_brown[18:48, :] = (28, 30, 34)  # dark minigame track
        f_brown[18:48, 195:544] = (102, 78, 68)  # translucent brown bar
        f_brown[14:48, 150:155] = (67, 75, 91)  # dark fish outside bar
        res = gv.detect_bar_and_fish(f_brown, special_rod="None")
        self.assertTrue(res["bar_found"], "Brown bar over dark track must re-lock after blink")
        self.assertAlmostEqual(res["bar_left"], 195, delta=3)
        self.assertAlmostEqual(res["bar_right"], 543, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 152, delta=3)

        # Ensure uniform dark night background (without discrete horizontal track) NEVER false-locks
        gv_night = GameVision()
        gv_night.standard_bar_widths = [349] * 6
        f_night = np.full((90, 762, 3), (22, 26, 34), dtype=np.uint8)
        f_night[18:48, 195:544] = (102, 78, 68)
        res_n = gv_night.detect_bar_and_fish(f_night, special_rod="None")
        self.assertFalse(res_n["bar_found"], "Full-crop night darkness must not trigger false lock")

    def test_standard_rod_ignores_bottom_overhang_rock_when_stab_occludes_fish(self):
        """When lower overhang of bar band contains fish-colored soil on the right edge, trim overhang to track true fish."""
        gv = GameVision()
        f1 = np.zeros((90, 762, 3), dtype=np.uint8)
        f1[25:53, :] = (26, 30, 35)
        f1[25:53, 180:528] = (241, 241, 241)  # 28px bar (y=7..34 in sub_std)
        f1[53:59, 180:528] = (241, 241, 241)  # only to stretch initial _std_band to 34px
        f1[25:53, 348:353] = (67, 75, 91)     # real fish at x=350
        r1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertTrue(r1["fish_found"])
        self.assertAlmostEqual(r1["fish_x"], 350, delta=3)

        # Next frame: lower band (53:59) contains fish-colored background ground at x=754..759
        f2 = np.zeros((90, 762, 3), dtype=np.uint8)
        f2[25:53, :] = (26, 30, 35)
        f2[25:53, 180:528] = (241, 241, 241)
        f2[25:53, 348:353] = (67, 75, 91)
        f2[53:59, 754:760] = (66, 78, 92)
        r2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(r2["fish_found"])
        self.assertAlmostEqual(r2["fish_x"], 350, delta=3)

    def test_standard_rod_reacquires_vertical_bar_shift_over_snow(self):
        """When bar spawns higher up, stale band cache must not lock onto bright gray snow underneath."""
        gv = GameVision()
        f1 = np.full((90, 762, 3), (125, 118, 108), dtype=np.uint8)
        f1[58:88, :] = (24, 28, 32)
        f1[58:88, 207:555] = (241, 241, 241)
        f1[58:88, 378:382] = (67, 75, 91)
        r1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertTrue(r1["bar_found"])
        self.assertEqual(r1["bar_left"], 207)

        # Next frame: bar shifts up to rows 25..55, while rows 58..88 hold bright gray snow at x=391..691
        f2 = np.full((90, 762, 3), (125, 118, 108), dtype=np.uint8)
        f2[25:55, :] = (24, 28, 32)
        f2[25:55, 207:555] = (241, 241, 241)
        f2[25:55, 378:382] = (67, 75, 91)
        f2[58:88, 391:691] = (155, 152, 148)
        r2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(r2["bar_found"])
        self.assertAlmostEqual(r2["bar_left"], 207, delta=3)
        self.assertAlmostEqual(r2["bar_right"], 554, delta=3)

    def test_rejects_background_rocks_and_bar_arrows_across_standard_and_siblings(self):
        """Gray background rocks [63,63,75] above/below bar & white-bar arrows must never hijack fish_x."""
        frame = np.full((90, 762, 3), (63, 63, 75), dtype=np.uint8)
        frame[18:50, :] = (20, 20, 26)
        frame[18:50, 183:578] = (241, 241, 241)
        frame[28:42, 212:226] = config.COLOR_ARROW
        frame[28:42, 536:550] = config.COLOR_ARROW
        frame[18:50, 377:384] = (67, 75, 91)

        for rod in ("None", "Dreambreaker", "Igneous Rupturer", "Ruinous Oath", "Toxinburst"):
            gv = GameVision()
            gv.last_fish_x = 540  # simulate previous right-side position forcing >122px snap test
            res = None
            n_frames = 13 if rod == "Ruinous Oath" else 6
            for _ in range(n_frames):
                res = gv.detect_bar_and_fish(frame, special_rod=rod)
                self.assertTrue(res["bar_found"], f"{rod} lost bar")
                # Must NEVER lock onto background rocks at x=440..600 or arrows at 219/543
                if res["fish_found"] and res["fish_x"] != 540:
                    self.assertAlmostEqual(res["fish_x"], 380, delta=3, msg=f"{rod} latched wrong X: {res['fish_x']}")
            self.assertAlmostEqual(res["fish_x"], 380, delta=3, msg=f"{rod} did not settle on real fish")

        # Also verify white-bar arrows alone never falsely register as a fish when fish is absent
        frame_no_fish = frame.copy()
        frame_no_fish[18:50, 377:384] = (241, 241, 241)
        gv_nf = GameVision()
        r_nf = gv_nf.detect_bar_and_fish(frame_no_fish, special_rod="None")
        self.assertTrue(r_nf["bar_found"])
        self.assertFalse(r_nf["fish_found"])


class TestAstraeusAndFairyHardening(unittest.TestCase):
    def test_astraeus_anti_shrink_and_inactive_reset(self):
        gv = GameVision()
        gv.astraeus_bar_widths = [180, 180, 180]
        gv.last_fish_x = 300

        empty = np.zeros((46, 762, 3), dtype=np.uint8)
        res = gv.detect_bar_and_fish(empty, special_rod="Astraeus Serenade")
        self.assertFalse(res["active"])
        self.assertEqual(gv.last_fish_x, -1)

    def test_black_fairy_fallback_rejects_distant_phantom_fish(self):
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, 150:450] = (241, 241, 241)
        frame[18:46, 200:206] = (67, 75, 91)  # real fish (6px, thick)
        frame[18:46, 650:652] = (67, 75, 91)  # thin phantom (2px) outside bar
        res = detect_black_fairy(frame, prev_fish_x=202)
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 202, delta=3)


class TestOverlayNonOverlappingAndConfig(unittest.TestCase):
    def test_bar_overlay_paints_below_cv_capture_region(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QPainter, QImage
        from fischflow.ui.overlay import BarOverlay

        _app = QApplication.instance() or QApplication(sys.argv)
        bar = BarOverlay()
        try:
            bar.set_special_rod("None")
            bar.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 265,
                "frame_width": 762,
                "special_rod": "None"
            })
            img = QImage(bar.size(), QImage.Format_ARGB32)
            img.fill(0)
            painter = QPainter(img)
            bar.render(painter)
            painter.end()

            capture_bottom = bar.bar_y_offset + bar.bar_height
            # No non-transparent pixels inside the CV capture area [0 .. capture_bottom]
            ptr = img.bits()
            ptr.setsize(img.byteCount())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4))
            cv_region_alpha = arr[:capture_bottom + 1, :, 3]
            self.assertEqual(int(np.max(cv_region_alpha)), 0,
                             "BarOverlay must not draw any pixels inside the CV capture area!")
            # Must draw content in the HUD band below the bar
            hud_region_alpha = arr[capture_bottom + 2:, :, 3]
            self.assertGreater(int(np.max(hud_region_alpha)), 0)

            # BarOverlay vertical position must stay consistent across Standard, Astraeus, and Black Fairy
            y_positions = {}
            for rod_name in ("None", "Astraeus Serenade", "Black Fairy", "Halibut Harpoon"):
                bar.set_special_rod(rod_name)
                bar.update_vision({
                    "active": True,
                    "bar_found": True,
                    "bar_left": 180,
                    "bar_right": 340,
                    "bar_center": 260,
                    "fish_found": True,
                    "fish_x": 265,
                    "frame_width": 762,
                    "special_rod": rod_name,
                })
                r_img = QImage(bar.size(), QImage.Format_ARGB32)
                r_img.fill(0)
                p = QPainter(r_img)
                bar.render(p)
                p.end()
                y_positions[rod_name] = int(round(bar._hud_bar_y))
            self.assertEqual(len(set(y_positions.values())), 1, f"Inconsistent overlay Y across rods: {y_positions}")
        finally:
            bar.close()

    def test_update_screen_resolution_syncs_fairy_and_bellona_globals(self):
        orig = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)
        try:
            config.update_screen_resolution(1920, 1080, window_x=0, window_y=0)
            self.assertEqual(config.MONITOR_BAR["width"], 762)
            self.assertEqual(config.MONITOR_BAR["height"], 46)
            self.assertEqual(config.MONITOR_BAR_STANDARD["height"], 90)
            self.assertEqual(config.MONITOR_BAR_RUINOUS["height"], 58)

            config.update_screen_resolution(1280, 720, window_x=10, window_y=20)
            self.assertEqual(config.BELLONA_BAR_LEFT, 10 + int(round(1280 * 0.05)))
            self.assertEqual(config.MONITOR_FAIRY_REGION["left"], config.FAIRY_NOTE_LEFT)
            self.assertEqual(config.MONITOR_FAIRY_REGION["width"], config.FAIRY_NOTE_WIDTH)
            self.assertEqual(config.MONITOR_FAIRY_REGION["height"], config.FAIRY_NOTE_HEIGHT)
            # Smaller/windowed screens pad X margins on standard/themed crops & keep minimum bar height
            self.assertEqual(config.MONITOR_BAR["left"], config.BAR_LEFT)
            self.assertGreaterEqual(config.MONITOR_BAR["height"], 54)
            self.assertLessEqual(config.MONITOR_BAR_STANDARD["left"], 10 + 381)
            self.assertGreaterEqual(config.MONITOR_BAR_STANDARD["left"] + config.MONITOR_BAR_STANDARD["width"], 10 + 899)
            self.assertGreaterEqual(config.MONITOR_BAR_STANDARD["height"], 80)
        finally:
            config.update_screen_resolution(orig[0], orig[1], orig[2], orig[3])

    def test_reel_controller_clamps_tiny_dt_velocity_spike(self):
        ctrl = ReelController()
        ctrl.prev_bar_x = 200.0
        ctrl.prev_fish_x = 200.0
        ctrl.prev_time = time.perf_counter() - 0.00001  # 10 us jitter
        ctrl.update(204.0, 200.0, frame_width=762, bar_left=150, bar_right=250)
        # With dt >= 0.004 clamp, raw_bar_vel <= 1000 -> bar_vel <= 200 (not 400,000!)
        self.assertLessEqual(abs(ctrl.bar_vel), 250.0)

    def test_reel_controller_does_not_brake_prematurely_at_far_target(self):
        """When fish is far right (69px) and bar moves moderately (150px/s), controller must HOLD rather than release."""
        ctrl = ReelController()
        ctrl.prev_bar_x = 373.5
        ctrl.prev_fish_x = 450.0
        ctrl.bar_vel = 150.0
        ctrl.fish_vel = 0.0
        ctrl.prev_time = time.perf_counter() - 0.05
        # bar_center = 381, fish = 450 -> pos_error = -69 (must HOLD to catch up quickly)
        ctrl.update(381.0, 450.0, frame_width=762, bar_left=321, bar_right=441)
        self.assertTrue(ctrl.is_holding, "Controller must not release 69px short of reaching the fish")

    def test_reel_controller_resets_opposing_velocity_on_direction_flip(self):
        """When fish direction reverses abruptly, old fish_vel must clear immediately so click response stays crisp."""
        ctrl = ReelController()
        now = time.perf_counter()
        ctrl.prev_bar_x = 380.0
        ctrl.prev_fish_x = 380.0
        ctrl.prev_time = now - 0.015
        ctrl.last_bar_move_t = now - 0.015
        ctrl.last_fish_move_t = now - 0.015
        ctrl.fish_vel = 350.0  # Fish was previously darting fast right

        # Now fish reverses left (-12px)
        ctrl.update(380.0, 368.0, frame_width=762, bar_left=300, bar_right=460)
        self.assertLess(ctrl.fish_vel, 0.0, "fish_vel must immediately turn negative when fish reverses left")
        self.assertFalse(ctrl.is_holding, "Must release immediately to chase left")

    def test_reel_controller_ctrhold_pwm_center_lock(self):
        """Stay released during stationary opening lock, then pulse CtrHold PWM once motion begins."""
        released = []
        class _DummyMouse:
            def press(self, btn): pass
            def release(self, btn): released.append(btn)

        ctrl = ReelController(mouse_controller=_DummyMouse())
        # Stationary opening lock: must stay cleanly released without spamming pulses or drifting bias
        for _ in range(8):
            ctrl.update(bar_center=381.0, fish_x=381.0, frame_width=762, bar_left=207, bar_right=555)
            self.assertFalse(ctrl.is_holding)
        self.assertEqual(ctrl.ctr_bias, 0.0)

        # reset() must force-release even if is_holding was already False (clears stuck OS button)
        released.clear()
        ctrl.reset()
        self.assertEqual(len(released), 1)

        # Once motion begins (>=3px), center-lock PWM must alternate hold & release pulses
        ctrl.update(bar_center=377.0, fish_x=381.0, frame_width=762, bar_left=203, bar_right=551)
        ctrl.bar_vel = 0.0
        ctrl.fish_vel = 0.0
        ctrl.prev_bar_x = 381.0
        states = []
        for _ in range(12):
            ctrl._last_pwm_t = 0.0
            ctrl.prev_time = time.perf_counter() - 0.02
            ctrl.update(bar_center=381.0, fish_x=381.0, frame_width=762, bar_left=207, bar_right=555)
            states.append(ctrl.is_holding)
        self.assertIn(True, states)
        self.assertIn(False, states)

        # If fish stays slightly right of bar center (pos_error < 0), ctr_bias must grow positive
        ctrl.reset()
        for _ in range(10):
            ctrl.prev_time = time.perf_counter() - 0.015
            ctrl.update(bar_center=370.0, fish_x=381.0, frame_width=762, bar_left=200, bar_right=540)
        self.assertGreater(ctrl.ctr_bias, 0.0)

    def test_reel_controller_zeroes_inward_velocity_at_left_wall(self):
        """When bar hits left wall (bar_left=0), negative bar_vel must zero out to prevent holding and bouncing."""
        ctrl = ReelController()
        ctrl.prev_bar_x = 180.0
        ctrl.prev_fish_x = 180.0
        ctrl.bar_vel = -840.0
        ctrl.fish_vel = -100.0
        ctrl.prev_time = time.perf_counter() - 0.01
        ctrl.last_bar_move_t = ctrl.prev_time
        ctrl.last_fish_move_t = ctrl.prev_time
        ctrl.update(bar_center=170.0, fish_x=179.0, frame_width=762, bar_left=0, bar_right=341, special_rod="None")
        self.assertEqual(ctrl.bar_vel, 0.0)
        self.assertFalse(ctrl.is_holding, "When bar hits left wall and fish moves left, controller must release click")

    def test_bar_overlay_displays_true_worker_fps_when_provided(self):
        from PyQt5.QtWidgets import QApplication
        from fischflow.ui.overlay import BarOverlay

        _app = QApplication.instance() or QApplication(sys.argv)
        bar = BarOverlay()
        try:
            bar.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 265,
                "frame_width": 762,
                "fps": 185.4
            })
            self.assertAlmostEqual(bar.fps, 185.4, delta=0.1)
        finally:
            bar.close()

    def test_grab_fairy_combined_dimensions(self):
        orig_w, orig_h, orig_wx, orig_wy = (
            config.SCREEN_WIDTH,
            config.SCREEN_HEIGHT,
            config.WINDOW_X,
            config.WINDOW_Y,
        )
        gv = GameVision(screen_width=1920, screen_height=1080)
        try:
            class _FakeSct:
                def grab(self, mon):
                    # Synthetic BGRA buffer so combined capture slicing runs headlessly without X11/Xvfb size limits
                    return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

            gv.sct = _FakeSct()
            bf, nf = gv.grab_fairy_combined()
            self.assertIsNotNone(bf)
            self.assertIsNotNone(nf)
            self.assertEqual(bf.shape[1], config.MONITOR_BAR["width"])
            self.assertEqual(bf.shape[0], config.MONITOR_BAR["height"])
            self.assertEqual(nf.shape[1], config.MONITOR_FAIRY_REGION["width"])
            self.assertEqual(nf.shape[0], config.MONITOR_FAIRY_REGION["height"])
        finally:
            gv.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_all_controllers_jitter_suppression_and_stuck_release_recovery(self):
        from pynput.mouse import Button
        from fischflow.core.controller import BellonaController

        class _RecMouse:
            def __init__(self):
                self.events = []
            def press(self, btn):
                self.events.append(("press", btn))
            def release(self, btn):
                self.events.append(("release", btn))

        # 1. ReelController: 3-sample median ignores single-frame ±4px jitter spike in bar_vel
        from unittest.mock import patch
        rm = _RecMouse()
        rc = ReelController(mouse_controller=rm)
        t0 = 100.0
        with patch("fischflow.core.controller.time.perf_counter", side_effect=lambda: t_box[0]):
            t_box = [t0]
            rc.reset()
            rc.update(300, 300, 762, bar_left=220, bar_right=380)
            t_box[0] = t0 + 0.01
            rc.update(300, 300, 762, bar_left=220, bar_right=380)
            t_box[0] = t0 + 0.02
            rc.update(304, 300, 762, bar_left=224, bar_right=384)
            t_box[0] = t0 + 0.03
            rc.update(300, 300, 762, bar_left=220, bar_right=380)
            self.assertEqual(rc.bar_vel, 0.0)

            # 2. ReelController: stuck-release recovery forces release when bar speeds right while not holding
            rc.reset()
            rm.events.clear()
            rc.is_holding = False
            rc.prev_bar_x = 400
            rc.prev_fish_x = 300
            rc._last_raw_bar_x = 400
            rc._last_raw_fish_x = 300
            rc._vel_bar_x = 400.0
            rc._vel_fish_x = 300.0
            rc._bar_hist = [400.0, 400.0, 400.0]
            rc._fish_hist = [300.0, 300.0, 300.0]
            rc.bar_vel = 260.0
            rc.prev_time = t_box[0] - 0.01
            rc.last_bar_move_t = rc.prev_time
            rc.last_fish_move_t = rc.prev_time
            rc._last_forced_rel_t = 0.0
            rc.update(400, 300, 762, bar_left=320, bar_right=480)
            self.assertIn(("release", Button.left), rm.events)

            # 3. ReelController: deceleration guard prevents dropping hold when bar is actively slowing down
            rc.reset()
            rm.events.clear()
            rc.is_holding = True
            rc._hold_sent_at = t_box[0] - 0.30
            rc.prev_bar_x = 260
            rc.prev_fish_x = 320
            rc._last_raw_bar_x = 260
            rc._last_raw_fish_x = 320
            rc._vel_bar_x = 260.0
            rc._vel_fish_x = 320.0
            rc._bar_hist = [260.0, 260.0, 260.0]
            rc._fish_hist = [320.0, 320.0, 320.0]
            rc.bar_vel = -360.0
            rc.prev_time = t_box[0] - 0.016
            rc.last_bar_move_t = rc.prev_time
            rc.last_fish_move_t = rc.prev_time
            t_box[0] += 0.016
            # Moving left more slowly (-360 -> ~-250 px/s) means braking is working; must stay holding
            rc.update(257, 320, 762, bar_left=177, bar_right=337)
            self.assertTrue(rc.is_holding)
            self.assertNotIn(("release", Button.left), rm.events)

            # 4. ReelController: tie-breaker control_out == 0 defaults to release (not hold-right)
            rc.reset()
            rc.is_holding = False
            rc._saw_motion = True
            rc.prev_bar_x = 380
            rc.prev_fish_x = 380
            rc.bar_vel = 200.0
            rc.fish_vel = 200.0
            rc.prev_time = t_box[0] - 0.01
            # Force outside center zone by setting high bar/fish velocities while rel_vel == 0 & pos_error == 0
            rc.update(380, 380, 762, bar_left=-1, bar_right=-1)
            self.assertFalse(rc.is_holding)


        # 6. BellonaController: force-release on reset & stuck-release recovery per side + velocity clamp
        bm = _RecMouse()
        bc = BellonaController(mouse_controller=bm)
        bc.down = [False, False, False]
        bc.reset()
        self.assertIn(("release", Button.left), bm.events)
        self.assertIn(("release", Button.right), bm.events)

        bm.events.clear()
        bc.prev_t[1] = 99.99
        bc.prev_f[1] = 300.0
        bc.prev_b[1] = 400.0
        bc._vel_f[1] = 300.0
        bc._vel_b[1] = 400.0
        bc._bar_hist[1] = [400.0, 400.0, 400.0]
        bc._fish_hist[1] = [300.0, 300.0, 300.0]
        bc.b_vel[1] = 320.0
        bc.drive_side(1, ok=True, bar_a=320, bar_b=480, fish=300, window_width=1920, now=100.0)
        self.assertIn(("release", Button.left), bm.events)

        bc.reset()
        bc.drive_side(2, ok=True, bar_a=1100, bar_b=1300, fish=1200, window_width=1920, now=10.0)
        bc.drive_side(2, ok=True, bar_a=1400, bar_b=1600, fish=1200, window_width=1920, now=10.001)
        self.assertLessEqual(abs(bc.b_vel[2]), 1920 * 4.0)


if __name__ == "__main__":
    unittest.main()


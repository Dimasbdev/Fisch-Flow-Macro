"""
Unit test suite for the Ruinous Oath special rod profile:
1. Ruinous Oath configuration (RUINOUS_MIN_BAR_WIDTH, RUINOUS_STOPPING_DISTANCE_MULTIPLIER).
2. Multi-state bar detection (White -> Pink/Salmon -> Deep crimson Perfect Catch) & snow rejection.
3. Real-time bar shrinking tracking without anti-shrink clamping.
4. Diagonal slash gap bridging and fish-line isolation.
5. 1-5 frame coasting & frame 6 expiration, plus reset() state clearing.
6. Integration with ReelController, BarOverlay, CLI (--ruinous / --oath), and GUI combo_rod.
"""

import os
import sys
import unittest
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import GameVision
from fischflow.core.controller import ReelController


class TestRuinousConfig(unittest.TestCase):
    def test_ruinous_config_defaults(self):
        self.assertTrue(hasattr(config, 'RUINOUS_MIN_BAR_WIDTH'))
        self.assertGreaterEqual(config.RUINOUS_MIN_BAR_WIDTH, 6)
        self.assertTrue(hasattr(config, 'RUINOUS_STOPPING_DISTANCE_MULTIPLIER'))
        self.assertGreater(config.RUINOUS_STOPPING_DISTANCE_MULTIPLIER, 0)


class TestRuinousVision(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()

    def test_detects_white_pink_and_crimson_shrinking_bar(self):
        """Ruinous bar must read cleanly across white, pink/salmon, and deep red shrink phases."""
        # 1. Initial white (w=294: 236..529)
        f_white = np.zeros((46, 762, 3), dtype=np.uint8)
        f_white[18:46, 236:530] = (241, 241, 241)
        f_white[18:46, 380:385] = (67, 75, 91)
        r1 = self.gv.detect_bar_and_fish(f_white, special_rod="Ruinous Oath")
        self.assertTrue(r1["bar_found"])
        self.assertFalse(r1["ruinous_active"])
        self.assertAlmostEqual(r1["bar_right"] - r1["bar_left"] + 1, 294, delta=2)
        self.assertAlmostEqual(r1["fish_x"], 382, delta=2)

        # 2. Transition pink (w=200: 260..459)
        f_pink = np.zeros((46, 762, 3), dtype=np.uint8)
        f_pink[18:46, 260:460] = (245, 140, 139)
        f_pink[18:46, 340:345] = (67, 75, 91)
        r2 = self.gv.detect_bar_and_fish(f_pink, special_rod="Ruinous Oath")
        self.assertTrue(r2["bar_found"])
        self.assertTrue(r2["ruinous_active"])
        self.assertAlmostEqual(r2["bar_right"] - r2["bar_left"] + 1, 200, delta=2)
        self.assertAlmostEqual(r2["fish_x"], 342, delta=2)

        # 3. Shrunk Perfect Catch deep crimson (w=116: 173..288)
        f_red = np.zeros((46, 762, 3), dtype=np.uint8)
        f_red[18:46, 173:289] = (252, 0, 0)
        f_red[18:46, 230:235] = (67, 75, 91)
        r3 = self.gv.detect_bar_and_fish(f_red, special_rod="Ruinous Oath")
        self.assertTrue(r3["bar_found"])
        self.assertTrue(r3["ruinous_active"])
        # Bar width MUST NOT be clamped back to 294 px; it must track actual shrink (~116 px)
        self.assertAlmostEqual(r3["bar_left"], 173, delta=2)
        self.assertAlmostEqual(r3["bar_right"], 288, delta=2)
        self.assertAlmostEqual(r3["fish_x"], 232, delta=2)

    def test_tiny_shrunken_dark_red_bar_with_arrow_and_fish(self):
        """Very small & dim red shrunken bar (20-24px) with arrow + fish inside must remain detected."""
        gv = GameVision()
        f_small = np.zeros((90, 762, 3), dtype=np.uint8)
        f_small[45:85, :] = (28, 30, 38)
        # Small 24px red bar (300..323) with slightly dim translucent red (145, 22, 28)
        f_small[45:85, 300:324] = (145, 22, 28)
        # Gray arrow inside bar left + fish line in bar center
        f_small[58:72, 303:310] = (132, 133, 135)
        f_small[45:85, 312:317] = (67, 75, 91)

        res = gv.detect_bar_and_fish(f_small, special_rod="Ruinous Oath")
        self.assertTrue(res["bar_found"], "Small 24px red bar must still be detected")
        self.assertTrue(res["ruinous_active"])
        self.assertAlmostEqual(res["bar_left"], 300, delta=3)
        self.assertAlmostEqual(res["bar_right"], 323, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 314, delta=3)

    def test_slash_gap_bridging_and_snow_rejection(self):
        """Dark diagonal slash across red bar center must not split bar; bluish snow must be rejected."""
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[0:45, 40:720] = (214, 218, 244)  # Bluish snow above
        frame[45:85, 220:360] = (252, 0, 0)    # Shrunken red bar (140 px)
        # Dark diagonal slash splitting bar across columns 280..287 (8 px wide)
        frame[45:85, 280:288] = (25, 0, 0)
        # Vertical fish line at columns 292..296
        frame[47:83, 292:297] = (67, 75, 91)

        res = self.gv.detect_bar_and_fish(frame, special_rod="Ruinous Oath")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["ruinous_active"])
        self.assertAlmostEqual(res["bar_left"], 220, delta=2)
        self.assertAlmostEqual(res["bar_right"], 359, delta=2)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 294, delta=2)

    def test_rejects_orange_bait_text_on_bright_snow_without_track(self):
        """Warm orange 'Current Bait: Instant Catcher' glyphs on bright snow without dark track must not trigger active."""
        frame = np.full((58, 762, 3), (185, 190, 210), dtype=np.uint8)
        for x in range(330, 462, 10):
            frame[46:55, x:x + 5] = (230, 145, 55)
            frame[46:55, x + 5:x + 7] = (35, 35, 42)
        res = self.gv.detect_ruinous(frame)
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["ruinous_active"])

    def test_rejects_warm_brown_cave_mud_without_cool_track(self):
        """Warm brown cave mud [65,51,49] / [74,59,54] (r-b=+16..+20) must not trigger Ruinous active/bar_found."""
        frame = np.full((58, 762, 3), (74, 59, 54), dtype=np.uint8)
        frame[18:46, 634:748] = (65, 51, 49)
        res = self.gv.detect_ruinous(frame)
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["ruinous_active"])

    def test_coasting_and_reset(self):
        """On brief frame drop, Ruinous bar persists for 5 frames and expires on frame 6."""
        f_red = np.zeros((46, 762, 3), dtype=np.uint8)
        f_red[18:46, 200:320] = (250, 10, 10)
        f_red[18:46, 258:263] = (67, 75, 91)
        r0 = self.gv.detect_bar_and_fish(f_red, special_rod="Ruinous Oath")
        self.assertTrue(r0["bar_found"])

        empty = np.zeros((46, 762, 3), dtype=np.uint8)
        for _ in range(5):
            rc = self.gv.detect_bar_and_fish(empty, special_rod="Ruinous Oath")
            self.assertTrue(rc["bar_found"])
            self.assertTrue(rc["fish_found"])

        rexp = self.gv.detect_bar_and_fish(empty, special_rod="Ruinous Oath")
        self.assertFalse(rexp["bar_found"])
        self.assertFalse(rexp["active"])

        self.gv.detect_bar_and_fish(f_red, special_rod="Ruinous Oath")
        self.gv.reset()
        self.assertIsNone(self.gv.last_ruinous_bar_l)
        self.assertFalse(self.gv.ruinous_active)


class TestRuinousIntegration(unittest.TestCase):
    def test_controller_accepts_ruinous_rod(self):
        ctrl = ReelController()
        ctrl.update(bar_center=200, fish_x=320, frame_width=762, bar_left=140, bar_right=260, special_rod="Ruinous Oath")
        self.assertTrue(ctrl.is_holding)
        ctrl.update(bar_center=400, fish_x=250, frame_width=762, bar_left=340, bar_right=460, special_rod="Ruinous Oath")
        self.assertFalse(ctrl.is_holding)

    def test_overlay_paints_ruinous_oath(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QPainter, QImage
        from fischflow.ui.overlay import BarOverlay

        _app = QApplication.instance() or QApplication(sys.argv)
        bar = BarOverlay()
        try:
            bar.set_special_rod("Ruinous Oath")
            bar.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 200,
                "bar_right": 316,
                "bar_center": 258,
                "fish_found": True,
                "fish_x": 260,
                "ruinous_active": True,
                "frame_width": 762,
                "special_rod": "Ruinous Oath"
            })
            img = QImage(bar.size(), QImage.Format_ARGB32)
            img.fill(0)
            painter = QPainter(img)
            bar.render(painter)
            painter.end()
            self.assertFalse(img.isNull())
        finally:
            bar.close()

    def test_cli_and_gui_ruinous_oath(self):
        from main import resolve_cli_rod
        from PyQt5.QtWidgets import QApplication
        from fischflow.ui.main_window import MainWindow

        orig_argv = sys.argv[:]
        orig_rod = getattr(config, 'SPECIAL_ROD', 'None')
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        try:
            sys.argv = ["main.py", "--ruinous"]
            self.assertEqual(resolve_cli_rod(), "Ruinous Oath")
            sys.argv = ["main.py", "--rod=oath"]
            self.assertEqual(resolve_cli_rod(), "Ruinous Oath")

            _app = QApplication.instance() or QApplication(sys.argv)
            win = MainWindow()
            try:
                items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
                idx = next((i for i, t in enumerate(items) if "ruinous" in t.lower()), -1)
                self.assertGreaterEqual(idx, 0, "GUI combo_rod must contain the Ruinous Oath profile")
                win.combo_rod.setCurrentIndex(idx)
                self.assertEqual(win.worker.special_rod, "Ruinous Oath")
            finally:
                win.close()
        finally:
            sys.argv = orig_argv
            config.SPECIAL_ROD = orig_rod
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_live_translucent_brownred_bar_with_snow_and_slash(self):
        """Live brownish-red [84,61,53] bar over dark track + bottom snow [210,214,224] + dark-red slash."""
        config.update_resolution(1920, 1080)
        gv = GameVision()
        h = config.MONITOR_BAR_STANDARD["height"]  # 90
        w = config.MONITOR_BAR_STANDARD["width"]   # 762
        gv._roi_w = w

        frame = np.full((h, w, 3), (120, 128, 140), dtype=np.uint8)
        # Dark track in classic band (sub_y 18..51 -> y=18..51 in standard 90px frame)
        frame[18:52, 5:757] = (48, 49, 53)
        # Bluish-gray snow & progress bar in lower band (rows 72..89)
        frame[72:88, 15:310] = (210, 214, 224)
        # Live Ruinous Oath bar (translucent brownish-red over dark track, x=474..755)
        frame[18:52, 474:755] = (84, 61, 53)
        # Fish (x=380) on track + tilted black-red slash cutting across fish center
        frame[12:60, 379:382] = (67, 75, 91)
        for dy in range(18, 52):
            sx = 376 + (dy - 18) // 3
            frame[dy, sx:sx + 3] = (32, 0, 0)

        res = gv.detect_ruinous(frame)
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["ruinous_active"])
        self.assertLessEqual(abs(res["bar_left"] - 474), 2)
        self.assertLessEqual(abs(res["bar_right"] - 754), 2)
        self.assertTrue(res["fish_found"])
        self.assertLessEqual(abs(res["fish_x"] - 380), 3)

    def test_pale_pink_transition_slash_island_and_arrow_no_hijack(self):
        """Pale pink bar [240,224,222] remains detected (snow rejected), 1px island bridged, arrow never hijacks fish_x."""
        config.update_resolution(1920, 1080)
        gv = GameVision()
        h = config.MONITOR_BAR_STANDARD["height"]
        w = config.MONITOR_BAR_STANDARD["width"]
        gv._roi_w = w

        # Frame 1: pale pink bar with 1px island inside slash gap & COLOR_ARROW on the right
        frame = np.full((h, w, 3), (30, 32, 38), dtype=np.uint8)
        frame[72:88, 20:260] = (210, 214, 224)  # lower cold snow must be rejected
        frame[18:50, 280:460] = (240, 224, 222)  # pale pink [240,224,222]
        # Fish + slash gap splits bar at x=362..374, leaving a 1px island at x=368
        frame[18:50, 362:375] = (32, 0, 0)
        frame[18:50, 368:369] = (240, 224, 222)
        frame[14:54, 365:368] = config.COLOR_FISH
        frame[28:40, 420:434] = config.COLOR_ARROW

        r1 = gv.detect_ruinous(frame)
        self.assertTrue(r1["bar_found"])
        self.assertLessEqual(abs(r1["bar_left"] - 280), 2)
        self.assertLessEqual(abs(r1["bar_right"] - 459), 2)
        self.assertTrue(r1["fish_found"])
        self.assertLessEqual(abs(r1["fish_x"] - 366), 2)

        # Frame 2: fish briefly covered by slash while COLOR_ARROW stays visible at x=427 -> must not jump to x=427
        frame2 = frame.copy()
        frame2[12:58, 362:372] = (20, 5, 5)
        r2 = gv.detect_ruinous(frame2)
        self.assertTrue(r2["fish_found"])
        self.assertLessEqual(abs(r2["fish_x"] - 366), 2)

    def test_controller_tiny_ruinous_bar_stays_locked(self):
        """When Ruinous bar shrinks small (24px), ReelController must keep bar center locked without overshoot."""
        from fischflow.core import controller as ctrl_mod
        import math

        class _DummyMouse:
            def press(self, b): pass
            def release(self, b): pass

        config.update_resolution(1920, 1080)
        orig_pc = ctrl_mod.time.perf_counter
        orig_lead = getattr(config, "SMITH_LEAD_S", 0.090)
        t_sim = [100.0]
        ctrl_mod.time.perf_counter = lambda: t_sim[0]
        config.SMITH_LEAD_S = 0.0  # Synchronous 0ms-latency synthetic plant (no in-flight OS/render lag)
        try:
            rc = ReelController(mouse_controller=_DummyMouse())
            rc.reset()
            bx, bv, rw = 350.0, 0.0, 24
            errs = []
            for step in range(270):
                dt = 1.0 / 90.0
                t_sim[0] += dt
                fx = 380.0 + 45.0 * math.sin(step * 2.0 * math.pi / 180.0)
                bl = int(round(bx - rw / 2.0))
                br = int(round(bx + rw / 2.0))
                rc.update(int(round(bx)), int(round(fx)), 762, bar_left=bl, bar_right=br, special_rod="Ruinous Oath")
                acc = 1044.0 if rc.is_holding else -900.0
                bv += acc * dt
                bx += bv * dt
                if step >= 60:
                    errs.append(abs(bx - fx))
            self.assertLess(sum(errs) / len(errs), 5.0)
            self.assertLess(max(errs), 12.0)
        finally:
            ctrl_mod.time.perf_counter = orig_pc
            config.SMITH_LEAD_S = orig_lead

    def test_taupe_olive_recovery_and_progress_bar_rejection(self):
        """Live taupe [81,76,62] / olive [77,104,78] bars remain tracked and lower white progress bar is rejected."""
        config.update_resolution(1920, 1080)
        gv = GameVision()
        h = config.MONITOR_BAR_STANDARD["height"]  # 90
        w = config.MONITOR_BAR_STANDARD["width"]   # 762
        gv._roi_w = w

        frame = np.full((h, w, 3), (32, 40, 48), dtype=np.uint8)
        # Very bright white progress bar at bottom of 90px crop (rows 84..89, x=172..520) -> must ignore
        frame[84:89, 172:520] = (255, 255, 255)
        # Live olive/taupe bar in classic band (18..48) when Perfect Catch resets
        frame[18:48, 220:510] = (77, 104, 78)
        frame[12:54, 399:402] = config.COLOR_FISH

        res = gv.detect_ruinous(frame)
        self.assertTrue(res["bar_found"])
        self.assertNotEqual(res["bar_left"], 172)
        self.assertLessEqual(abs(res["bar_left"] - 220), 2)
        self.assertLessEqual(abs(res["bar_right"] - 509), 2)
        self.assertFalse(res["ruinous_active"])
        self.assertTrue(res["fish_found"])
        self.assertLessEqual(abs(res["fish_x"] - 400), 2)

    def test_top_tip_fish_recovery_and_pet_phantom_jump_rejection(self):
        """When fish line inside neon red bar is occluded by slash, detector uses overhead tip (0..17) & rejects distant 3D pets."""
        config.update_resolution(1920, 1080)
        gv = GameVision()
        h = config.MONITOR_BAR_RUINOUS["height"]  # 58
        w = config.MONITOR_BAR_RUINOUS["width"]   # 762
        gv._roi_w = w

        # Frame 1: clear fish at x=380
        f1 = np.full((h, w, 3), (32, 40, 48), dtype=np.uint8)
        f1[18:46, 300:460] = (254, 0, 0)
        f1[6:52, 379:382] = config.COLOR_FISH
        r1 = gv.detect_ruinous(f1)
        self.assertEqual(r1["fish_x"], 380)

        # Frame 2: inside bar (18..46) fish is covered by neon red & slash, but overhead tip (y=5..17) at x=382 stays intact,
        # while a distant 3D pet has COLOR_FISH pixels at x=702
        f2 = np.full((h, w, 3), (32, 40, 48), dtype=np.uint8)
        f2[18:46, 300:460] = (254, 0, 0)
        f2[18:46, 378:386] = (120, 45, 65)  # blended -> outside COLOR_FISH
        f2[4:17, 381:384] = config.COLOR_FISH  # overhead tip above bar
        f2[18:46, 698:706] = config.COLOR_FISH  # distant 3D pet
        r2 = gv.detect_ruinous(f2)
        self.assertTrue(r2["fish_found"])
        self.assertLessEqual(abs(r2["fish_x"] - 382), 2)

        # Frame 3: no fish near x=382, only distant 3D pet at x=702 -> rejected (coasting at 382)
        f3 = np.full((h, w, 3), (32, 40, 48), dtype=np.uint8)
        f3[18:46, 300:460] = (254, 0, 0)
        f3[18:46, 698:706] = config.COLOR_FISH
        r3 = gv.detect_ruinous(f3)
        self.assertTrue(r3["fish_found"])
        self.assertLessEqual(abs(r3["fish_x"] - 382), 2)


if __name__ == "__main__":
    unittest.main()

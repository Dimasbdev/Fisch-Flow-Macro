"""
Unit test suite for the Fabulous Rod special profile:
1. Pastel white-pink bar detection (255,226,244 / 251,224,243), lilac burst (+200% Progress & +0.2 Control),
   and brown translucent outer bar, without false triggers on track glow [69,60,80] or tooltip fragments (<85px).
2. Pastel pink fish slider (234,193,207 / 235,197,223) inside/outside bar and overhead fish icon.
3. Dynamic bar width tracking across +0.2 Control growth/decay, plus coasting.
4. Full integration across config, CLI (--fabulous / --fab / --rod fabulous), GUI combo box, Overlay & ReelController.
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
from fischflow.vision import GameVision
from fischflow.core.controller import ReelController
from main import resolve_cli_rod


class TestFabulousRodProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()

    def _make_fabulous_frame(self, bar_l=270, bar_r=495, fish_x=382, bar_color=(255, 226, 244), glow_track=False):
        """Create a synthetic 90x762 Fabulous Rod frame with pink slider & optional burst track glow."""
        frame = np.full((90, 762, 3), (78, 82, 82), dtype=np.uint8)
        frame[17:48, :] = (69, 60, 80) if glow_track else (48, 45, 50)
        frame[17:48, bar_l:bar_r + 1] = bar_color
        if bar_r - bar_l > 40:
            frame[27:39, bar_l + 20:bar_l + 26] = (170, 149, 164)
            frame[27:39, bar_r - 25:bar_r - 19] = (170, 149, 164)
        if fish_x >= 0:
            # Pastel pink slider + top cap + floating fish icon
            frame[12:52, max(0, fish_x - 3):min(762, fish_x + 4)] = (234, 193, 207)
            frame[2:11, max(0, fish_x - 5):min(762, fish_x + 6)] = (207, 181, 192)
        frame[78:86, 170:380] = (230, 190, 220)
        return frame

    def test_detects_pastel_bar_lilac_burst_and_pink_fish_slider(self):
        cases = [
            ("pastel_pink_white", (255, 226, 244), 268, 498, 382, False),
            ("lilac_200pct_burst", (208, 173, 248), 220, 520, 340, True),
            ("lilac_dimming", (200, 170, 211), 240, 480, 390, False),
            ("brown_outside", (82, 58, 50), 300, 510, 180, False),
            ("olive_outside", (85, 96, 79), 40, 326, 592, False),
        ]
        for label, col, bl, br, fx, glow in cases:
            self.gv.reset()
            f = self._make_fabulous_frame(bar_l=bl, bar_r=br, fish_x=fx, bar_color=col, glow_track=glow)
            res = self.gv.detect_bar_and_fish(f, special_rod="Fabulous Rod")
            self.assertTrue(res["active"], f"{label} should be active")
            self.assertTrue(res["bar_found"], f"{label} should detect bar")
            self.assertAlmostEqual(res["bar_left"], bl, delta=4, msg=label)
            self.assertAlmostEqual(res["bar_right"], br, delta=4, msg=label)
            self.assertTrue(res["fish_found"], f"{label} should detect pink fish")
            self.assertAlmostEqual(res["fish_x"], fx, delta=4, msg=label)
            self.assertEqual(res["special_rod"], "Fabulous Rod")

        # Verify burst track blended against bright sand ([107, 87, 88]) keeps tracking until catch ends
        self.gv.reset()
        f_sand = self._make_fabulous_frame(bar_l=172, bar_r=499, fish_x=340, bar_color=(225, 199, 246))
        f_sand[17:48, :172] = (107, 87, 88)
        f_sand[17:48, 500:] = (88, 72, 83)
        r_sand = self.gv.detect_bar_and_fish(f_sand, special_rod="Fabulous Rod")
        self.assertTrue(r_sand["active"])
        self.assertTrue(r_sand["bar_found"])
        self.assertAlmostEqual(r_sand["bar_left"], 172, delta=4)
        self.assertAlmostEqual(r_sand["bar_right"], 499, delta=4)

        # Verify bright daylight sand background [174, 166, 158] with track [83, 77, 78] and lilac glow [140, 124, 140]
        for track_col, bar_col, bl, br, fx in [
            ((67, 65, 62), (248, 231, 246), 91, 323, 210),
            ((122, 106, 122), (217, 176, 246), 184, 566, 380),
            ((83, 77, 78), (248, 231, 246), 75, 306, 190),
            ((140, 124, 140), (217, 176, 246), 184, 566, 380),
        ]:
            self.gv.reset()
            f_live = self._make_fabulous_frame(bar_l=bl, bar_r=br, fish_x=fx, bar_color=bar_col)
            f_live[:17, :] = (174, 166, 158)
            f_live[49:, :] = (174, 166, 158)
            f_live[17:48, :bl] = track_col
            f_live[17:48, br + 1:] = track_col
            r_live = self.gv.detect_bar_and_fish(f_live, special_rod="Fabulous Rod")
            self.assertTrue(r_live["active"], f"track={track_col} should be active")
            self.assertTrue(r_live["bar_found"], f"track={track_col} should detect bar")
            self.assertAlmostEqual(r_live["bar_left"], bl, delta=4)
            self.assertAlmostEqual(r_live["bar_right"], br, delta=4)
            self.assertTrue(r_live["fish_found"])
            self.assertAlmostEqual(r_live["fish_x"], fx, delta=4)

    def test_tracks_dynamic_control_expansion_and_shrink(self):
        """Simulate unique +0.2 Control burst mechanic (bar expands then smoothly shrinks back)."""
        seq = [
            ((255, 226, 244), 284, 475, 380),
            ((255, 226, 244), 280, 471, 360),
            ((208, 173, 248), 256, 543, 390),  # +0.2 Control burst expansion (~287px)
            ((200, 170, 211), 262, 523, 370),  # Gradual shrink (~261px)
            ((255, 226, 244), 268, 487, 365),  # Returns near base width (~219px)
        ]
        for col, bl, br, fx in seq:
            f = self._make_fabulous_frame(bar_l=bl, bar_r=br, fish_x=fx, bar_color=col)
            res = self.gv.detect_bar_and_fish(f, special_rod="Fabulous Rod")
            self.assertTrue(res["bar_found"])
            self.assertAlmostEqual(res["bar_left"], bl, delta=4)
            self.assertAlmostEqual(res["bar_right"], br, delta=4)
            self.assertTrue(res["fish_found"])
            self.assertAlmostEqual(res["fish_x"], fx, delta=4)

    def test_rejects_tooltip_fragment_and_non_minigame_stone(self):
        """Tooltip text fragments (<85px) at screen bottom or untagged rocks must not trigger Fabulous."""
        f_tip = np.full((90, 762, 3), (82, 85, 84), dtype=np.uint8)
        f_tip[72:88, :] = (32, 34, 34)
        f_tip[74:86, 250:315] = (235, 238, 240)  # 65px white fragment from "Press (G)" tooltip
        res = self.gv.detect_bar_and_fish(f_tip, special_rod="Fabulous Rod")
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["active"])

    def test_rejects_green_cave_and_bait_tooltip_cold_and_after_catch(self):
        """Cool green cave stone/water + magenta/gold bait tooltip must never trigger or stall Fabulous REELING."""
        f_idle = np.full((90, 762, 3), (95, 122, 109), dtype=np.uint8)
        f_idle[48:58, 240:520] = (205, 150, 80)  # Current Bait / Truffle Worm orange text
        f_idle[60:72, 115:650] = (149, 78, 114)  # Increases Shiny & Sparkling magenta tooltip strip
        f_idle[74:86, 260:490] = (232, 234, 236)  # Press (G) To Open

        self.gv.reset()
        res_cold = self.gv.detect_bar_and_fish(f_idle, special_rod="Fabulous Rod")
        self.assertFalse(res_cold["active"])
        self.assertFalse(res_cold["bar_found"])

        # Simulate active fight immediately transitioning into the post-catch idle/bait screen
        self.gv.reset()
        f_fight = self._make_fabulous_frame(bar_l=245, bar_r=516, fish_x=380, bar_color=(255, 226, 244))
        self.assertTrue(self.gv.detect_bar_and_fish(f_fight, special_rod="Fabulous Rod")["active"])
        res_post = None
        for _ in range(7):
            res_post = self.gv.detect_bar_and_fish(f_idle, special_rod="Fabulous Rod")
        self.assertFalse(res_post["active"])
        self.assertFalse(res_post["bar_found"])


class TestFabulousIntegration(unittest.TestCase):
    def test_controller_cli_gui_and_overlay_integration(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QPainter, QImage
        from fischflow.ui.main_window import MainWindow
        from fischflow.ui.overlay import BarOverlay

        self.assertAlmostEqual(config.FABULOUS_STOPPING_DISTANCE_MULTIPLIER, 2.6)
        ctrl = ReelController()
        ctrl.update(bar_center=220, fish_x=420, frame_width=762, bar_left=110, bar_right=330, special_rod="Fabulous Rod")
        self.assertTrue(ctrl.is_holding)
        ctrl.prev_time = time.perf_counter() - 0.02
        ctrl.update(bar_center=500, fish_x=220, frame_width=762, bar_left=390, bar_right=610, special_rod="Fabulous Rod")
        self.assertFalse(ctrl.is_holding)

        orig_argv = list(sys.argv)
        orig_rod = getattr(config, 'SPECIAL_ROD', 'None')
        try:
            sys.argv = ["main.py", "--fabulous"]
            self.assertEqual(resolve_cli_rod(), "Fabulous Rod")
            sys.argv = ["main.py", "--fab"]
            self.assertEqual(resolve_cli_rod(), "Fabulous Rod")
            sys.argv = ["main.py", "--rod", "fabulous"]
            self.assertEqual(resolve_cli_rod(), "Fabulous Rod")
        finally:
            sys.argv = orig_argv
            config.SPECIAL_ROD = orig_rod

        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        _app = QApplication.instance() or QApplication(sys.argv)
        ov = BarOverlay()
        config.SPECIAL_ROD = "Fabulous Rod"
        win = MainWindow()
        try:
            items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            self.assertTrue(any("Fabulous Rod" in s for s in items))
            self.assertIn("Fabulous", win.combo_rod.currentText())

            idx_fb = next((i for i, t in enumerate(items) if "fabulous" in t.lower()), -1)
            self.assertGreaterEqual(idx_fb, 0)
            win.combo_rod.setCurrentIndex(idx_fb)
            self.assertEqual(win.worker.special_rod, "Fabulous Rod")

            ov.set_special_rod("Fabulous Rod")
            ov.update_vision({
                "active": True, "bar_found": True,
                "bar_left": 270, "bar_right": 495, "bar_center": 382,
                "fish_found": True, "fish_x": 384, "frame_width": 762,
                "special_rod": "Fabulous Rod",
            })
            img = QImage(ov.size(), QImage.Format_ARGB32)
            img.fill(0)
            p = QPainter(img)
            ov.render(p)
            p.end()
            self.assertFalse(img.isNull())
        finally:
            win.close()
            ov.close()
            config.SPECIAL_ROD = orig_rod
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


if __name__ == "__main__":
    unittest.main()

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import GameVision
from fischflow.core.controller import ReelController
import main as cli_main


def _make_onirifalx_frame(
    bar_l=194,
    bar_r=549,
    fish_x=380,
    scythe_glyph=True,
    slash_cover_line=False,
    w=762,
    h=90,
):
    """Build a synthetic Onirifalx minigame frame (sky-blue gradient bar & solid black fish line)."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (182, 168, 158)

    # Dark Onirifalx track (semi-transparent over sand/rock -> RGB < 80)
    frame[18:48, :] = (72, 69, 67)

    # Pastel sky-blue -> periwinkle gradient on the player bar
    bw = max(1, bar_r - bar_l + 1)
    for col in range(bar_l, bar_r + 1):
        t = (col - bar_l) / max(1, bw - 1)
        r_v = int(round(180 * (1.0 - t) + 125 * t))
        g_v = int(round(222 * (1.0 - t) + 161 * t))
        b_v = int(round(246 * (1.0 - t) + 200 * t))
        frame[20:46, col] = (r_v, g_v, b_v)

    # Small black crescent glyph in bar center when fish leaves bar (much shorter than fish line)
    if scythe_glyph:
        mid_x = (bar_l + bar_r) // 2
        frame[30:36, mid_x - 3:mid_x + 4] = (8, 8, 8)

    # Black dove bird icon above the track
    dx_l = max(0, fish_x - 7)
    dx_r = min(w, fish_x + 8)
    frame[4:16, dx_l:dx_r] = (6, 6, 6)

    # Full-height solid black vertical fish line across track/bar
    lx_l = max(0, fish_x - 3)
    lx_r = min(w, fish_x + 4)
    if slash_cover_line:
        frame[20:46, lx_l:lx_r] = (232, 238, 244)
    else:
        frame[19:47, lx_l:lx_r] = (0, 0, 0)

    return frame


class TestOnirifalxProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()
        self.ctrl = ReelController()

    def test_detect_sky_blue_bar_and_black_fish_line(self):
        frame = _make_onirifalx_frame(bar_l=194, bar_r=549, fish_x=380, scythe_glyph=False)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Onirifalx")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 194, delta=6)
        self.assertAlmostEqual(res["bar_right"], 549, delta=6)
        self.assertAlmostEqual(res["fish_x"], 380, delta=5)

    def test_reject_center_scythe_glyph_when_fish_outside_bar(self):
        frame = _make_onirifalx_frame(bar_l=40, bar_r=380, fish_x=640, scythe_glyph=True)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Onirifalx")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        # Must lock onto the black vertical fish line at x=640, not the center crescent glyph at x=210
        self.assertAlmostEqual(res["fish_x"], 640, delta=5)

    def test_shrunk_control_bar_and_dove_fallback_during_slash(self):
        # Test shrunk bar (low Control / Perfect Catch stacks) + slash covering vertical line
        frame = _make_onirifalx_frame(
            bar_l=280, bar_r=410, fish_x=560, scythe_glyph=True, slash_cover_line=True
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Onirifalx")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 560, delta=8)

    def test_reject_idle_and_streak_text(self):
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[:, :] = (38, 42, 56)
        frame[60:68, 220:520] = (230, 150, 55)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Onirifalx")
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])

    def test_controller_cli_and_gui_no_auto_zoom(self):
        with patch.object(config, "ONIRIFALX_STOPPING_DISTANCE_MULTIPLIER", 2.4, create=True):
            self.ctrl.update(500, 300, 762, bar_left=200, bar_right=550, special_rod="Onirifalx")
            self.ctrl.update(495, 300, 762, bar_left=195, bar_right=545, special_rod="Onirifalx")

        orig_rod = getattr(config, "SPECIAL_ROD", "None")
        try:
            for argv_case in (
                ["main.py", "--onirifalx"],
                ["main.py", "--oni"],
                ["main.py", "--rod", "onirifalx"],
                ["main.py", "--rod=ferocious onirifalx"],
            ):
                with patch.object(sys, "argv", argv_case):
                    self.assertEqual(cli_main.resolve_cli_rod(), "Onirifalx")
        finally:
            config.SPECIAL_ROD = orig_rod

        # Ensure Auto Zoom Camera option has been removed from main_window.py
        with open(os.path.join(PROJECT_DIR, "fischflow", "ui", "main_window.py"), "r", encoding="utf-8") as fp:
            gui_src = fp.read()
        self.assertNotIn("chk_zoom", gui_src)
        self.assertNotIn("auto_zoom_camera", gui_src)

    def test_wide_herculean_bar_and_daylight_right_edge_detection(self):
        # Wide bar ~80% of track (615px / 762px, e.g. Herculean + Control bait) on bright daylight backdrop
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[:, :] = (210, 218, 226)
        frame[18:48, :] = (104, 108, 116)  # brighter daylight track
        bw = 615
        bar_l, bar_r = 74, 74 + bw - 1
        for col in range(bar_l, bar_r + 1):
            t = (col - bar_l) / float(bw - 1)
            r_v = int(round(180 * (1.0 - t) + 100 * t))
            g_v = int(round(222 * (1.0 - t) + 131 * t))
            b_v = int(round(246 * (1.0 - t) + 171 * t))
            frame[20:46, col] = (r_v, g_v, b_v)
        frame[19:47, 378:385] = (0, 0, 0)

        gv = GameVision()
        res = gv.detect_bar_and_fish(frame, special_rod="Onirifalx")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], bar_l, delta=5)
        self.assertAlmostEqual(res["bar_right"], bar_r, delta=5)
        self.assertAlmostEqual(res["fish_x"], 381, delta=5)


if __name__ == "__main__":
    unittest.main()

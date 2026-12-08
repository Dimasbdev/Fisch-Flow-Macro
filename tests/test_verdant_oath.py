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


def _make_verdant_oath_frame(
    bar_l=240,
    bar_r=540,
    fish_x=390,
    mode="active_green",
    slash_cover_line=False,
    w=762,
    h=90,
):
    """Build a synthetic Verdant Oath minigame frame (wood/red-flash wings + emerald green center zone)."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (182, 168, 158)

    if mode == "red_flash":
        frame[18:48, :] = (132, 82, 58)
        frame[20:46, bar_l:bar_r + 1] = (100, 35, 17)
        bw = bar_r - bar_l + 1
        c_l = bar_l + max(4, bw // 4)
        c_r = bar_r - max(4, bw // 4)
        frame[20:46, c_l:c_r + 1] = (18, 44, 6)
    elif mode == "start_brown":
        frame[18:48, :] = (73, 81, 40)
        frame[20:46, bar_l:bar_r + 1] = (111, 92, 44)
    else:
        frame[18:48, :] = (73, 81, 40)
        frame[20:46, bar_l:bar_r + 1] = (103, 80, 45)
        bw = bar_r - bar_l + 1
        c_l = bar_l + max(4, bw // 4)
        c_r = bar_r - max(4, bw // 4)
        frame[20:46, c_l:c_r + 1] = (36, 90, 4)
        frame[20:46, c_l:c_l + 3] = (145, 220, 120)
        frame[20:46, max(c_l, c_r - 2):c_r + 1] = (145, 220, 120)

    # Overhead orange fish icon above track
    ox_l = max(0, fish_x - 8)
    ox_r = min(w, fish_x + 9)
    frame[4:16, ox_l:ox_r] = (212, 126, 72)

    # Blue-gray vertical fish indicator line
    lx_l = max(0, fish_x - 3)
    lx_r = min(w, fish_x + 4)
    if slash_cover_line:
        frame[19:47, lx_l:lx_r] = (232, 236, 240)
    else:
        frame[19:47, lx_l:lx_r] = (67, 75, 91)

    return frame


class TestVerdantOathProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()
        self.ctrl = ReelController()

    def test_detect_active_green_core_and_wood_wings(self):
        frame = _make_verdant_oath_frame(bar_l=220, bar_r=529, fish_x=375, mode="active_green")
        res = self.gv.detect_bar_and_fish(frame, special_rod="Verdant Oath")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 220, delta=6)
        self.assertAlmostEqual(res["bar_right"], 529, delta=6)
        self.assertAlmostEqual(res["fish_x"], 375, delta=5)

    def test_detect_start_brown_and_red_penalty_flash(self):
        for mode in ("start_brown", "red_flash"):
            self.gv._themed_state.clear()
            frame = _make_verdant_oath_frame(bar_l=160, bar_r=470, fish_x=580, mode=mode)
            res = self.gv.detect_bar_and_fish(frame, special_rod="Verdant Oath")
            self.assertTrue(res["bar_found"], msg=f"mode={mode}")
            self.assertTrue(res["fish_found"], msg=f"mode={mode}")
            self.assertAlmostEqual(res["fish_x"], 580, delta=5, msg=f"mode={mode}")

    def test_detect_fish_icon_fallback_during_slash(self):
        frame = _make_verdant_oath_frame(bar_l=220, bar_r=529, fish_x=610, mode="active_green", slash_cover_line=True)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Verdant Oath")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 610, delta=8)

    def test_disambiguation_vs_ruinous_oath_and_idle_rejection(self):
        idle = np.zeros((90, 762, 3), dtype=np.uint8)
        idle[:, :] = (36, 42, 54)
        res_idle = self.gv.detect_bar_and_fish(idle, special_rod="Verdant Oath")
        self.assertFalse(res_idle["active"])
        self.assertFalse(res_idle["bar_found"])

        with patch.object(config, "VERDANT_OATH_STOPPING_DISTANCE_MULTIPLIER", 2.6, create=True):
            self.ctrl.update(500, 300, 762, bar_left=220, bar_right=529, special_rod="Verdant Oath")
            self.ctrl.update(495, 300, 762, bar_left=215, bar_right=524, special_rod="Verdant Oath")

        orig_rod = getattr(config, "SPECIAL_ROD", "None")
        try:
            for argv_case in (
                ["main.py", "--verdant-oath"],
                ["main.py", "--verdantoath"],
                ["main.py", "--verdant"],
                ["main.py", "--rod", "verdant oath"],
                ["main.py", "--rod=Verdant Oath"],
            ):
                with patch.object(sys, "argv", argv_case):
                    self.assertEqual(cli_main.resolve_cli_rod(), "Verdant Oath")
            with patch.object(sys, "argv", ["main.py", "--oath"]):
                self.assertEqual(cli_main.resolve_cli_rod(), "Ruinous Oath")
        finally:
            config.SPECIAL_ROD = orig_rod


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Halibut Harpoon Special Rod (registry, indigo bar & harpoon needle detection, CLI)."""

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import main as cli_main
from fischflow.core import config
from fischflow.core.controller import ReelController
from fischflow.core.rods import get_rod_profile, list_rod_profiles, resolve_rod_name
from fischflow.vision import GameVision


def _make_halibut_frame(
    bar_l=232,
    bar_r=529,
    fish_x=380,
    hide_needle=False,
    orange_hat_icon=True,
    w=763,
    h=60,
):
    """Membentuk frame sintetis minigame Halibut Harpoon (90px/60px MONITOR_BAR_STANDARD)."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Latar pasir siang hari yang terang di luar track
    frame[:, :] = (218, 208, 184)

    # Track biru-navy gelap dengan garis gelombang indigo terang di tengah (y=18..46)
    frame[18:46, :] = (40, 38, 117)
    frame[28:35, :] = (78, 72, 178)

    # Bar pemain ungu-indigo (R=81..84, G=65..72, B=149..160; tengah 86,78,163)
    if bar_l >= 0 and bar_r >= bar_l:
        frame[20:44, bar_l:bar_r + 1] = (82, 67, 154)
        frame[28:35, bar_l:bar_r + 1] = (86, 78, 163)
        # Panah transparan <- / -> di tepi dalam bar (bukan hitam pekat)
        if bar_r - bar_l > 40:
            frame[29:34, bar_l + 10:bar_l + 18] = (58, 52, 118)
            frame[29:34, bar_r - 17:bar_r - 9] = (58, 52, 118)

    # Ikon ikan bertopi di atas track (putih atau peach-oranye saat stack progress)
    if fish_x >= 0:
        fx0 = max(0, fish_x - 8)
        fx1 = min(w, fish_x + 9)
        frame[3:15, fx0:fx1] = (225, 145, 92) if orange_hat_icon else (235, 235, 235)
        frame[1:7, max(0, fish_x - 5):min(w, fish_x + 6)] = (14, 14, 18)

        # Garis harpoon vertikal hitam pekat menembus track/bar
        if not hide_needle:
            nx0 = max(0, fish_x - 3)
            nx1 = min(w, fish_x + 4)
            frame[18:46, nx0:nx1] = (8, 8, 10)

    return frame


class TestHalibutHarpoonProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()
        self.ctrl = ReelController()

    def test_profile_resolution_and_cli_flags(self):
        names = [p.name for p in list_rod_profiles()]
        self.assertIn("Halibut Harpoon", names)
        self.assertEqual(resolve_rod_name("halibut"), "Halibut Harpoon")
        self.assertEqual(resolve_rod_name("Restricted Halibut Harpoon"), "Halibut Harpoon")
        self.assertEqual(resolve_rod_name("harpoon"), "Halibut Harpoon")
        profile = get_rod_profile("Halibut Harpoon")
        self.assertEqual(profile.stop_mult_attr, "HALIBUT_HARPOON_STOPPING_DISTANCE_MULTIPLIER")

        orig_rod = getattr(config, "SPECIAL_ROD", "None")
        try:
            for argv_case in (
                ["main.py", "--halibut-harpoon"],
                ["main.py", "--halibut"],
                ["main.py", "--harpoon"],
                ["main.py", "--rod", "halibut"],
                ["main.py", "--rod=restricted halibut harpoon"],
            ):
                with patch.object(sys, "argv", argv_case):
                    self.assertEqual(cli_main.resolve_cli_rod(), "Halibut Harpoon")
        finally:
            config.SPECIAL_ROD = orig_rod

    def test_detect_indigo_bar_and_harpoon_needle(self):
        frame = _make_halibut_frame(bar_l=232, bar_r=529, fish_x=380)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Halibut Harpoon")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertEqual(res["special_rod"], "Halibut Harpoon")
        self.assertAlmostEqual(res["bar_left"], 232, delta=5)
        self.assertAlmostEqual(res["bar_right"], 529, delta=5)
        self.assertAlmostEqual(res["fish_x"], 380, delta=4)

    def test_detect_outside_bar_and_overhead_top_hat_fallback(self):
        frame = _make_halibut_frame(bar_l=416, bar_r=713, fish_x=220, hide_needle=True, orange_hat_icon=True)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Halibut Harpoon")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 416, delta=5)
        self.assertAlmostEqual(res["bar_right"], 713, delta=5)
        self.assertAlmostEqual(res["fish_x"], 220, delta=6)

    def test_reject_daylight_idle_sand(self):
        idle = np.full((60, 763, 3), (218, 208, 184), dtype=np.uint8)
        res = self.gv.detect_bar_and_fish(idle, special_rod="Halibut Harpoon")
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])

    def test_controller_update_with_halibut_profile(self):
        with patch.object(config, "HALIBUT_HARPOON_STOPPING_DISTANCE_MULTIPLIER", 2.6, create=True):
            self.ctrl.update(480, 320, 763, bar_left=330, bar_right=630, special_rod="Halibut Harpoon")
            self.ctrl.update(474, 320, 763, bar_left=324, bar_right=624, special_rod="Halibut Harpoon")


if __name__ == "__main__":
    unittest.main()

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


def _make_blade_glorp_frame(
    bar_l=245,
    bar_r=515,
    fish_x=380,
    mode="lime",
    laser_beam=False,
    pet_silhouette_x=-1,
    slash_cover_line=False,
    w=762,
    h=90,
):
    """Membentuk frame sintetis minigame Blade of Glorp (limau, bronze, zaitun menyusut + laser + pet)."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (165, 160, 158)

    # Track gelap khas Blade of Glorp
    frame[18:48, :] = (60, 61, 61)

    if mode == "bronze":
        frame[20:46, bar_l:bar_r + 1] = (72, 53, 30)
        frame[28:36, bar_l + 20:bar_l + 32] = (126, 158, 94)
    elif mode == "shrunk_olive":
        frame[20:46, bar_l:bar_r + 1] = (68, 71, 35)
        frame[28:36, bar_l + 12:bar_l + 22] = (124, 159, 95)
    else:
        frame[20:46, bar_l:bar_r + 1] = (190, 236, 116)

    if laser_beam:
        mid = (bar_l + bar_r) // 2
        frame[:, max(0, mid - 6):min(w, mid + 7)] = (242, 246, 235)

    # Bayangan pet/avatar hitam lebar >= 18px di belakang track
    if pet_silhouette_x >= 0:
        px_l = max(0, pet_silhouette_x - 9)
        px_r = min(w, pet_silhouette_x + 10)
        frame[18:48, px_l:px_r] = (34, 36, 37)

    # Ikon ikan oranye/hijau alien di atas track
    ix_l = max(0, fish_x - 7)
    ix_r = min(w, fish_x + 8)
    frame[4:16, ix_l:ix_r] = (182, 224, 112)

    # Garis indikator vertikal ikan
    lx_l = max(0, fish_x - 3)
    lx_r = min(w, fish_x + 4)
    if slash_cover_line:
        frame[19:47, lx_l:lx_r] = (232, 238, 228)
    elif bar_l <= fish_x <= bar_r and mode == "lime":
        frame[20:46, lx_l:lx_r] = (84, 106, 60)
    else:
        frame[19:47, lx_l:lx_r] = (40, 45, 40)

    return frame


class TestBladeOfGlorpProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()
        self.ctrl = ReelController()

    def test_detect_lime_bar_and_slit_ignoring_wide_pet_silhouette(self):
        frame = _make_blade_glorp_frame(
            bar_l=245, bar_r=515, fish_x=380, mode="lime", pet_silhouette_x=140
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Blade of Glorp")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 245, delta=6)
        self.assertAlmostEqual(res["bar_right"], 515, delta=6)
        self.assertAlmostEqual(res["fish_x"], 380, delta=5)

    def test_detect_shrunk_bar_during_ufo_laser(self):
        # Simulasikan urutan nyata: bar normal ~270px lalu menyusut tiba-tiba ke ~90px saat laser (-66% Control)
        norm = _make_blade_glorp_frame(bar_l=245, bar_r=515, fish_x=380, mode="lime")
        self.gv.detect_bar_and_fish(norm, special_rod="Blade of Glorp")
        frame = _make_blade_glorp_frame(
            bar_l=200, bar_r=290, fish_x=270, mode="shrunk_olive", laser_beam=True
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Blade of Glorp")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 200, delta=8)
        self.assertAlmostEqual(res["bar_right"], 290, delta=8)
        self.assertLessEqual(res["bar_right"] - res["bar_left"] + 1, 115)
        self.assertAlmostEqual(res["fish_x"], 270, delta=6)

    def test_detect_bronze_out_of_bar_and_icon_fallback(self):
        frame = _make_blade_glorp_frame(
            bar_l=40, bar_r=305, fish_x=540, mode="bronze", slash_cover_line=True
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Blade of Glorp")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 540, delta=8)

    def test_reject_idle_and_cli_controller(self):
        idle = np.zeros((90, 762, 3), dtype=np.uint8)
        idle[:, :] = (42, 46, 54)
        res_idle = self.gv.detect_bar_and_fish(idle, special_rod="Blade of Glorp")
        self.assertFalse(res_idle["active"])
        self.assertFalse(res_idle["bar_found"])

        with patch.object(config, "BLADE_GLORP_STOPPING_DISTANCE_MULTIPLIER", 2.6, create=True):
            self.ctrl.update(500, 300, 762, bar_left=245, bar_right=515, special_rod="Blade of Glorp")
            self.ctrl.update(495, 300, 762, bar_left=240, bar_right=510, special_rod="Blade of Glorp")

        orig_rod = getattr(config, "SPECIAL_ROD", "None")
        try:
            for argv_case in (
                ["main.py", "--blade-of-glorp"],
                ["main.py", "--glorp"],
                ["main.py", "--blade"],
                ["main.py", "--rod", "blade of glorp"],
                ["main.py", "--rod=Blade Of Glorp"],
            ):
                with patch.object(sys, "argv", argv_case):
                    self.assertEqual(cli_main.resolve_cli_rod(), "Blade of Glorp")
        finally:
            config.SPECIAL_ROD = orig_rod


if __name__ == "__main__":
    unittest.main()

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


def _make_evil_pitchfork_frame(
    bar_l=240,
    bar_r=550,
    fish_x=395,
    mode="white",
    claws=False,
    slash_cover_line=False,
    w=762,
    h=90,
):
    """Membentuk frame sintetis minigame Evil Pitchfork untuk pengujian unit."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Latar pasir hangat di atas/bawah track
    frame[:, :] = (162, 148, 144)

    # Track merah gelap khas Evil Pitchfork pada baris 18..48
    frame[18:48, :] = (74, 36, 37)
    # Border tipis track
    frame[18, :] = (102, 92, 96)
    frame[47, :] = (102, 92, 96)

    # Bar pemain
    if mode == "white":
        frame[20:46, bar_l:bar_r + 1] = (241, 241, 241)
    elif mode == "translucent":
        frame[20:46, bar_l:bar_r + 1] = (91, 61, 52)
        # Panah kecil abu-abu di sisi bar
        frame[29:37, bar_l + 18:bar_l + 32] = (128, 128, 128)
    elif mode == "claws_only_edges":
        frame[20:46, bar_l:bar_r + 1] = (91, 61, 52)

    if claws:
        # Cakar hijau Evil Pitchfork di dalam area bar
        c1_l = min(w - 10, bar_l + 40)
        c2_l = min(w - 10, max(c1_l + 20, bar_r - 65))
        frame[19:46, c1_l:min(bar_r, c1_l + 22)] = (145, 208, 72)
        frame[19:46, c2_l:min(bar_r, c2_l + 22)] = (145, 208, 72)

    # Ikon ikan oranye miring di atas track
    fx_l = max(0, fish_x - 8)
    fx_r = min(w, fish_x + 9)
    frame[4:17, fx_l:fx_r] = (142, 74, 70)

    # Garis indikator ikan vertikal merah tua (atau tertutup tebasan putih)
    line_l = max(0, fish_x - 3)
    line_r = min(w, fish_x + 4)
    if slash_cover_line:
        frame[18:48, line_l:line_r] = (238, 236, 236)
    else:
        frame[20:46, line_l:line_r] = (103, 21, 21)

    return frame


class TestEvilPitchforkProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()
        self.ctrl = ReelController()

    def test_detect_white_bar_and_crimson_fish_line(self):
        frame = _make_evil_pitchfork_frame(bar_l=210, bar_r=519, fish_x=365, mode="white")
        res = self.gv.detect_bar_and_fish(frame, special_rod="Evil Pitchfork")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 210, delta=6)
        self.assertAlmostEqual(res["bar_right"], 519, delta=6)
        self.assertAlmostEqual(res["fish_x"], 365, delta=5)

    def test_detect_translucent_bar_with_green_claws(self):
        frame = _make_evil_pitchfork_frame(bar_l=140, bar_r=449, fish_x=610, mode="translucent", claws=True)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Evil Pitchfork")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 140, delta=6)
        self.assertAlmostEqual(res["bar_right"], 449, delta=6)
        self.assertAlmostEqual(res["fish_x"], 610, delta=5)

    def test_detect_fish_fallback_when_stab_slash_covers_line(self):
        frame = _make_evil_pitchfork_frame(
            bar_l=240, bar_r=549, fish_x=175, mode="translucent", slash_cover_line=True
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Evil Pitchfork")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 175, delta=8)

    def test_reject_crimson_quest_text_false_positive(self):
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[:, :] = (32, 36, 48)
        # Garis tipis teks merah & tooltip kuning di atas area bar (tanpa track tebal)
        frame[60:68, 220:480] = (140, 35, 35)
        frame[50:55, 250:450] = (230, 210, 80)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Evil Pitchfork")
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])

    def test_controller_uses_evil_pitchfork_multiplier(self):
        with patch.object(config, "EVIL_PITCHFORK_STOPPING_DISTANCE_MULTIPLIER", 2.4, create=True):
            self.ctrl.update(500, 300, 762, bar_left=350, bar_right=650, special_rod="Evil Pitchfork")
            self.ctrl.update(495, 300, 762, bar_left=345, bar_right=645, special_rod="Evil Pitchfork")
        self.assertIsNotNone(getattr(config, "EVIL_PITCHFORK_STOPPING_DISTANCE_MULTIPLIER", None))

    def test_cli_flags_and_rod_resolution(self):
        orig_rod = getattr(config, "SPECIAL_ROD", "None")
        try:
            for argv_case in (
                ["main.py", "--evil-pitchfork"],
                ["main.py", "--pitchfork"],
                ["main.py", "--evil"],
                ["main.py", "--rod", "pitchfork"],
                ["main.py", "--rod=evil pitchfork"],
            ):
                with patch.object(sys, "argv", argv_case):
                    self.assertEqual(cli_main.resolve_cli_rod(), "Evil Pitchfork")
        finally:
            config.SPECIAL_ROD = orig_rod


if __name__ == "__main__":
    unittest.main()

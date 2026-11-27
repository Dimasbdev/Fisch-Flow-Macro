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


def _make_toxic_spire_frame(
    bar_l=148,
    bar_r=613,
    fish_x=380,
    bar_mode="white",
    fish_stage="early",
    claws=False,
    slash_cover_line=False,
    w=762,
    h=90,
):
    """Membentuk frame sintetis minigame Toxic Spire Rod sesuai fase warna bar & ikan seiring waktu."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (165, 152, 145)

    # Track gelap khas Toxic Spire
    frame[18:48, :] = (46, 43, 40)

    # Warna kontrol bar sesuai posisi ikan & waktu
    if bar_mode == "white":
        frame[20:46, bar_l:bar_r + 1] = (241, 241, 241)
    elif bar_mode == "brown":
        frame[20:46, bar_l:bar_r + 1] = (80, 62, 53)
        frame[29:37, bar_l + 20:bar_l + 34] = (128, 128, 128)
    elif bar_mode == "crimson":
        frame[20:46, bar_l:bar_r + 1] = (83, 38, 39)
        frame[29:37, bar_l + 20:bar_l + 34] = (128, 128, 128)
    elif bar_mode == "olive":
        frame[20:46, bar_l:bar_r + 1] = (84, 94, 70)
        frame[29:37, bar_l + 20:bar_l + 34] = (128, 132, 125)

    if claws:
        c1_l = min(w - 25, bar_l + 60)
        c2_l = min(w - 25, max(c1_l + 30, bar_r - 90))
        frame[19:46, c1_l:min(bar_r, c1_l + 24)] = (140, 210, 70)
        frame[19:46, c2_l:min(bar_r, c2_l + 24)] = (140, 210, 70)

    # Warna ikan berubah seiring waktu: early (biru-abu muda) -> mid (lavender) -> late (ungu tua/violet)
    stage_colors = {
        "early": (125, 143, 170),
        "mid": (111, 108, 166),
        "late": (83, 41, 158),
        "deep_violet": (132, 28, 164),
    }
    fish_rgb = stage_colors.get(fish_stage, stage_colors["mid"])

    fx_l = max(0, fish_x - 8)
    fx_r = min(w, fish_x + 9)
    frame[4:17, fx_l:fx_r] = fish_rgb

    line_l = max(0, fish_x - 3)
    line_r = min(w, fish_x + 4)
    if slash_cover_line:
        frame[18:48, line_l:line_r] = (238, 238, 238)
    else:
        frame[20:46, line_l:line_r] = fish_rgb

    return frame


class TestToxicSpireProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()
        self.ctrl = ReelController()

    def test_detect_fish_across_time_color_stages(self):
        for stage in ("early", "mid", "late", "deep_violet"):
            self.gv._themed_state.clear()
            frame = _make_toxic_spire_frame(bar_l=148, bar_r=613, fish_x=380, bar_mode="white", fish_stage=stage)
            res = self.gv.detect_bar_and_fish(frame, special_rod="Toxic Spire")
            self.assertTrue(res["active"], msg=f"stage={stage}")
            self.assertTrue(res["bar_found"], msg=f"stage={stage}")
            self.assertTrue(res["fish_found"], msg=f"stage={stage}")
            self.assertAlmostEqual(res["fish_x"], 380, delta=5, msg=f"stage={stage}")

    def test_detect_translucent_brown_to_crimson_bars_with_claws(self):
        for mode in ("brown", "crimson", "olive"):
            self.gv._themed_state.clear()
            frame = _make_toxic_spire_frame(
                bar_l=290, bar_r=755, fish_x=185, bar_mode=mode, fish_stage="late", claws=True
            )
            res = self.gv.detect_bar_and_fish(frame, special_rod="Toxic Spire")
            self.assertTrue(res["bar_found"], msg=f"mode={mode}")
            self.assertTrue(res["fish_found"], msg=f"mode={mode}")
            self.assertAlmostEqual(res["bar_left"], 290, delta=6)
            self.assertAlmostEqual(res["bar_right"], 755, delta=6)
            self.assertAlmostEqual(res["fish_x"], 185, delta=5)

    def test_detect_fish_icon_fallback_during_slash(self):
        frame = _make_toxic_spire_frame(
            bar_l=148, bar_r=613, fish_x=520, bar_mode="brown", fish_stage="mid", slash_cover_line=True
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Toxic Spire")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 520, delta=8)

    def test_disambiguation_vs_toxinburst_and_sanguine(self):
        frame = _make_toxic_spire_frame(bar_l=148, bar_r=613, fish_x=380, bar_mode="white", fish_stage="late")
        res = self.gv.detect_bar_and_fish(frame, special_rod="Toxic Spire Rod")
        self.assertEqual(res["special_rod"], "Toxic Spire")
        self.assertTrue(res["fish_found"])

    def test_reject_idle_and_streak_text(self):
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[:, :] = (40, 44, 58)
        frame[60:68, 240:520] = (230, 145, 55)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Toxic Spire")
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])

    def test_controller_and_cli_resolution(self):
        with patch.object(config, "TOXIC_SPIRE_STOPPING_DISTANCE_MULTIPLIER", 2.3, create=True):
            self.ctrl.update(500, 300, 762, bar_left=200, bar_right=660, special_rod="Toxic Spire")
            self.ctrl.update(495, 300, 762, bar_left=195, bar_right=655, special_rod="Toxic Spire")

        orig_rod = getattr(config, "SPECIAL_ROD", "None")
        try:
            for argv_case in (
                ["main.py", "--toxic-spire"],
                ["main.py", "--toxicspire"],
                ["main.py", "--toxic"],
                ["main.py", "--rod", "toxic spire"],
                ["main.py", "--rod=toxic spire rod"],
            ):
                with patch.object(sys, "argv", argv_case):
                    self.assertEqual(cli_main.resolve_cli_rod(), "Toxic Spire")
            with patch.object(sys, "argv", ["main.py", "--toxinburst"]):
                self.assertEqual(cli_main.resolve_cli_rod(), "Toxinburst")
            with patch.object(sys, "argv", ["main.py", "--sanguine"]):
                self.assertEqual(cli_main.resolve_cli_rod(), "Sanguine Spire")
        finally:
            config.SPECIAL_ROD = orig_rod


if __name__ == "__main__":
    unittest.main()

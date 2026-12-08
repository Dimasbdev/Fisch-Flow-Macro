"""Unit tests for Igneous Rupturer Special Rod (profile, molten spire flash, translucent state, & GUI)."""

import os
import sys
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fischflow.app import cli as cli_mod
from fischflow.app import settings as settings_manager
from fischflow.core import config
from fischflow.core.rods import get_rod_profile, list_rod_profiles, resolve_rod_name
from fischflow.ui.main_window import MainWindow
from fischflow.ui.overlay import BarOverlay
from fischflow.vision import GameVision


def _make_igneous_frame(
    bar_rgb=(241, 241, 241),
    bar_left=148,
    bar_right=612,
    fish_x=380,
    frame_w=762,
    frame_h=90,
    with_dark_track=True,
    bg_rgb=(170, 150, 120),
):
    """Build a synthetic 90px MONITOR_BAR_STANDARD frame matching Igneous Rupturer live captures."""
    frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    frame[:, :] = bg_rgb

    if with_dark_track:
        frame[18:46, :] = (28, 25, 22)

    bl = max(0, min(frame_w - 1, bar_left))
    br = max(bl + 1, min(frame_w - 1, bar_right))
    frame[18:46, bl:br + 1] = bar_rgb

    if 0 <= fish_x < frame_w:
        fx0 = max(0, fish_x - 3)
        fx1 = min(frame_w, fish_x + 4)
        frame[16:48, fx0:fx1] = (65, 76, 94)

    return frame


class TestIgneousRupturer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.gv = GameVision(1920, 1080)

    def test_registry_cli_and_settings(self):
        names = [p.name for p in list_rod_profiles()]
        self.assertIn("Igneous Rupturer", names)
        self.assertEqual(resolve_rod_name("igneous"), "Igneous Rupturer")
        self.assertEqual(resolve_rod_name("rupturer"), "Igneous Rupturer")
        profile = get_rod_profile("Igneous Rupturer")
        self.assertEqual(profile.stop_mult_attr, "IGNEOUS_STOPPING_DISTANCE_MULTIPLIER")

        old_rod = config.SPECIAL_ROD
        old_argv = sys.argv[:]
        try:
            for flag in ("--igneous-rupturer", "--igneous", "--rupturer"):
                sys.argv = ["main.py", flag]
                self.assertEqual(cli_mod.resolve_cli_rod(), "Igneous Rupturer")
            applied = settings_manager.apply_settings_dict({
                "special_rod": "Igneous Rupturer",
                "igneous_stopping_distance_multiplier": 3.2,
            })
            self.assertEqual(applied["special_rod"], "Igneous Rupturer")
            self.assertAlmostEqual(applied["igneous_stopping_distance_multiplier"], 3.2)
        finally:
            config.SPECIAL_ROD = old_rod
            sys.argv = old_argv

    def test_detects_white_and_molten_spire_flash_bars(self):
        # 1) Normal bright white bar (~60% track = 465px)
        f_white = _make_igneous_frame(bar_rgb=(241, 241, 241), bar_left=148, bar_right=612, fish_x=380)
        res_w = self.gv.detect_bar_and_fish(f_white, special_rod="Igneous Rupturer")
        self.assertTrue(res_w["bar_found"])
        self.assertTrue(res_w["fish_found"])
        self.assertEqual(res_w["special_rod"], "Igneous Rupturer")
        self.assertAlmostEqual(res_w["bar_left"], 148, delta=3)
        self.assertAlmostEqual(res_w["bar_right"], 612, delta=3)

        # 2) Molten spire flash stages measured in Sober: deep orange -> peach fade
        for molten_rgb, fx in (
            ((254, 142, 68), 350),
            ((250, 168, 112), 296),
            ((247, 200, 170), 252),
            ((243, 224, 210), 213),
        ):
            f_molten = _make_igneous_frame(bar_rgb=molten_rgb, bar_left=80, bar_right=544, fish_x=fx)
            res_m = self.gv.detect_bar_and_fish(f_molten, special_rod="Igneous Rupturer")
            self.assertTrue(res_m["bar_found"], f"Missed molten bar RGB={molten_rgb}")
            self.assertTrue(res_m["fish_found"], f"Missed fish on molten bar RGB={molten_rgb}")
            self.assertAlmostEqual(res_m["bar_left"], 80, delta=4)
            self.assertAlmostEqual(res_m["bar_right"], 544, delta=4)
            self.assertAlmostEqual(res_m["fish_x"], fx, delta=4)

    def test_detects_warm_translucent_outside_bar_and_rejects_idle_terrain(self):
        # Establish active session and move fish smoothly outside the bar
        for fx in (380, 490, 580):
            f_step = _make_igneous_frame(bar_rgb=(241, 241, 241), bar_left=148, bar_right=612, fish_x=fx)
            self.assertTrue(self.gv.detect_bar_and_fish(f_step, special_rod="Igneous Rupturer")["bar_found"])

        # Fish outside bar -> warm smoky translucent bar ([84, 67, 56])
        f_out = _make_igneous_frame(bar_rgb=(84, 67, 56), bar_left=0, bar_right=458, fish_x=650)
        res_out = self.gv.detect_bar_and_fish(f_out, special_rod="Igneous Rupturer")
        self.assertTrue(res_out["bar_found"])
        self.assertAlmostEqual(res_out["bar_right"], 458, delta=6)
        self.assertAlmostEqual(res_out["fish_x"], 650, delta=4)

        # Fresh detector on bright warm sand/cloud WITHOUT dark track must stay inactive
        fresh_gv = GameVision(1920, 1080)
        idle_sand = np.full((90, 762, 3), (225, 195, 160), dtype=np.uint8)
        res_idle = fresh_gv.detect_bar_and_fish(idle_sand, special_rod="Igneous Rupturer")
        self.assertFalse(res_idle["bar_found"])

    def test_gui_dropdown_and_overlay(self):
        orig_rod = config.SPECIAL_ROD
        win = MainWindow()
        ov = BarOverlay()
        try:
            items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            idx = next((i for i, t in enumerate(items) if "Igneous Rupturer" in t), -1)
            self.assertGreaterEqual(idx, 0)
            win.combo_rod.setCurrentIndex(idx)
            self.assertEqual(win.worker.special_rod, "Igneous Rupturer")

            ov.set_special_rod("Igneous Rupturer")
            ov.update_vision({
                "bar_found": True,
                "bar_left": 148,
                "bar_right": 612,
                "bar_center": 380,
                "fish_found": True,
                "fish_x": 390,
                "frame_width": 762,
                "special_rod": "Igneous Rupturer",
            })
            ov.repaint()
        finally:
            ov.close()
            win.close()
            config.SPECIAL_ROD = orig_rod


if __name__ == "__main__":
    unittest.main()

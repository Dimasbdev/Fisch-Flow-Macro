"""Unit tests for Dreambreaker rod profile, vision progress/inversion tracking, and inverted control."""

import os
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
from pynput.mouse import Button

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fischflow.app import cli as cli_mod
from fischflow.app import settings as settings_manager
from fischflow.core import config
from fischflow.core.controller import ReelController
from fischflow.core.rods import get_rod_profile, list_rod_profiles, resolve_rod_name
from fischflow.ui.overlay import BarOverlay
from fischflow.vision import DreambreakerTracker, GameVision, read_dreambreaker_progress


class _FakeMouse:
    def __init__(self):
        self.events = []
        self.position = (0, 0)

    def press(self, btn):
        self.events.append(("press", btn))

    def release(self, btn):
        self.events.append(("release", btn))


def _make_dreambreaker_frame(
    progress_frac=0.20,
    bar_left=176,
    bar_right=585,
    fish_x=380,
    frame_w=762,
    frame_h=111,
    sheen_x=None,
    bg_rgb=(170, 150, 120),
):
    """Build a synthetic 1920x1080-scaled MONITOR_BAR_DREAMBREAKER RGB frame."""
    frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    frame[:, :] = bg_rgb

    # Standard dark track band around rows 18..46
    frame[18:46, :] = (28, 25, 22)

    # White player bar
    bl = max(0, min(frame_w - 1, bar_left))
    br = max(bl + 1, min(frame_w - 1, bar_right))
    frame[18:46, bl:br + 1] = (242, 242, 242)

    # Dark slate fish marker line (width 6px)
    if 0 <= fish_x < frame_w:
        fx0 = max(0, fish_x - 3)
        fx1 = min(frame_w, fish_x + 4)
        frame[16:48, fx0:fx1] = (65, 76, 94)

    # Progress bar below bar track (at 1080p center row = 18 + (982 - 910) = 90)
    px0 = int(round(frame_w * 0.226))
    px1 = int(round(frame_w * 0.772))
    span = px1 - px0
    frame[86:95, px0:px1] = (38, 34, 28)
    fill_w = int(round(max(0.0, min(1.0, progress_frac)) * span))
    if fill_w > 0:
        frame[86:95, px0:px0 + fill_w] = (255, 255, 255)
        if sheen_x is not None and 0 <= sheen_x < fill_w:
            sx0 = max(0, sheen_x - 5)
            sx1 = min(fill_w, sheen_x + 6)
            frame[86:95, px0 + sx0:px0 + sx1] = (140, 140, 140)

    return frame


class TestDreambreakerRegistryAndConfig(unittest.TestCase):
    def test_rod_registry_and_aliases(self):
        names = [p.name for p in list_rod_profiles()]
        self.assertIn("Dreambreaker", names)
        self.assertEqual(resolve_rod_name("dreambreaker"), "Dreambreaker")
        self.assertEqual(resolve_rod_name("Dream"), "Dreambreaker")
        profile = get_rod_profile("Dreambreaker")
        self.assertTrue(profile.is_dreambreaker)
        self.assertEqual(profile.stop_mult_attr, "DREAMBREAKER_STOPPING_DISTANCE_MULTIPLIER")

    def test_cli_flags_and_settings_schema(self):
        old_rod = config.SPECIAL_ROD
        old_argv = sys.argv[:]
        try:
            sys.argv = ["main.py", "--dreambreaker"]
            self.assertEqual(cli_mod.resolve_cli_rod(), "Dreambreaker")
            sys.argv = ["main.py", "--dream"]
            self.assertEqual(cli_mod.resolve_cli_rod(), "Dreambreaker")
            sys.argv = ["main.py", "--rod", "Dreambreaker"]
            self.assertEqual(cli_mod.resolve_cli_rod(), "Dreambreaker")

            applied = settings_manager.apply_settings_dict({
                "special_rod": "Dreambreaker",
                "dreambreaker_stopping_distance_multiplier": 3.4,
                "dreambreaker_invert_progress": 0.40,
            })
            self.assertEqual(applied["special_rod"], "Dreambreaker")
            self.assertAlmostEqual(applied["dreambreaker_stopping_distance_multiplier"], 3.4)
            self.assertAlmostEqual(applied["dreambreaker_invert_progress"], 0.40)
        finally:
            config.SPECIAL_ROD = old_rod
            sys.argv = old_argv

    def test_config_resolution_updates_dreambreaker_monitor(self):
        old_w, old_h = config.SCREEN_WIDTH, config.SCREEN_HEIGHT
        try:
            config.update_screen_resolution(1920, 1080)
            mon = config.MONITOR_BAR_DREAMBREAKER
            self.assertEqual(mon["top"], config.BAR_TOP - config.BAR_TOP_EXTRA)
            self.assertGreaterEqual(mon["height"], config.BAR_HEIGHT + config.BAR_TOP_EXTRA + 60)
        finally:
            config.update_screen_resolution(old_w, old_h)


class TestDreambreakerVision(unittest.TestCase):
    def test_read_progress_across_range_and_sheen(self):
        for pct in (0.0, 0.15, 0.38, 0.40, 0.65, 0.95):
            f = _make_dreambreaker_frame(progress_frac=pct, sheen_x=40 if pct >= 0.20 else None)
            got = read_dreambreaker_progress(f, bar_offset_y=18, window_height=1080)
            self.assertAlmostEqual(got, pct, delta=0.025, msg=f"Failed at progress={pct}")

        idle = np.full((111, 762, 3), (170, 150, 120), dtype=np.uint8)
        self.assertEqual(read_dreambreaker_progress(idle, bar_offset_y=18, window_height=1080), -1.0)

    def test_tracker_suppresses_spawn_flash_and_inverts_at_40_pct(self):
        tracker = DreambreakerTracker(invert_threshold=0.40)

        # Frame 0..1 spawn flash/shrink animation (~99.5% -> ~62%) must NOT falsely invert
        for p_start in (0.995, 0.62):
            f_flash = _make_dreambreaker_frame(progress_frac=p_start)
            prog, inv = tracker.update(f_flash, bar_found=True, bar_offset_y=18, window_height=1080)
            self.assertFalse(inv)

        # Drops to actual starting progress (~12%)
        f_low = _make_dreambreaker_frame(progress_frac=0.12)
        prog, inv = tracker.update(f_low, bar_found=True, bar_offset_y=18, window_height=1080)
        self.assertAlmostEqual(prog, 0.12, delta=0.025)
        self.assertFalse(inv)

        # Still normal at 38.5%
        f_38 = _make_dreambreaker_frame(progress_frac=0.385)
        prog, inv = tracker.update(f_38, bar_found=True, bar_offset_y=18, window_height=1080)
        self.assertFalse(inv)

        # Inverts immediately at >= 40%
        f_41 = _make_dreambreaker_frame(progress_frac=0.41)
        prog, inv = tracker.update(f_41, bar_found=True, bar_offset_y=18, window_height=1080)
        self.assertTrue(inv)

        # Remains inverted at high progress (e.g. 96% near catch!)
        f_96 = _make_dreambreaker_frame(progress_frac=0.96)
        prog, inv = tracker.update(f_96, bar_found=True, bar_offset_y=18, window_height=1080)
        self.assertTrue(inv)

        # Holds state across brief 1-frame unreadable occlusion
        occluded = np.full((111, 762, 3), (170, 150, 120), dtype=np.uint8)
        prog_occ, inv_occ = tracker.update(occluded, bar_found=True, bar_offset_y=18, window_height=1080)
        self.assertTrue(inv_occ)

        # Reverts immediately back to normal if progress falls below 40%
        f_37 = _make_dreambreaker_frame(progress_frac=0.37)
        prog, inv = tracker.update(f_37, bar_found=True, bar_offset_y=18, window_height=1080)
        self.assertFalse(inv)

    def test_game_vision_dispatch_and_grab_region(self):
        gv = GameVision(1920, 1080)
        captured_mons = []

        class _FakeSct:
            def grab(self, mon):
                captured_mons.append(dict(mon))
                return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

        gv._sct_override = _FakeSct()
        gv.grab_frame(special_rod="Dreambreaker")
        self.assertEqual(captured_mons[-1], config.MONITOR_BAR_DREAMBREAKER)

        # Run full detection pipeline through GameVision
        f_flash = _make_dreambreaker_frame(progress_frac=0.995, bar_left=176, bar_right=585, fish_x=380)
        res0 = gv.detect_bar_and_fish(f_flash, special_rod="Dreambreaker")
        self.assertTrue(res0["bar_found"])
        self.assertFalse(res0["inverted"])

        f_20 = _make_dreambreaker_frame(progress_frac=0.20, bar_left=176, bar_right=585, fish_x=380)
        res1 = gv.detect_bar_and_fish(f_20, special_rod="Dreambreaker")
        self.assertFalse(res1["inverted"])

        f_55 = _make_dreambreaker_frame(progress_frac=0.55, bar_left=176, bar_right=585, fish_x=500)
        res2 = gv.detect_bar_and_fish(f_55, special_rod="Dreambreaker")
        self.assertTrue(res2["bar_found"])
        self.assertTrue(res2["fish_found"])
        self.assertTrue(res2["inverted"])
        self.assertAlmostEqual(res2["progress"], 0.55, delta=0.03)
        self.assertEqual(res2["special_rod"], "Dreambreaker")


class TestDreambreakerController(unittest.TestCase):
    def test_pursuit_steering_inverts_cleanly(self):
        mouse = _FakeMouse()
        ctrl = ReelController(mouse_controller=mouse)

        # Fish is far RIGHT of bar center (bar needs to move RIGHT)
        # Normal mode -> hold()
        ctrl.update(200, 620, 762, bar_left=100, bar_right=300, special_rod="Dreambreaker", inverted=False)
        self.assertTrue(ctrl.is_holding)

        # Inverted mode (>=40%) -> wants RIGHT movement -> release()!
        ctrl.update(200, 620, 762, bar_left=100, bar_right=300, special_rod="Dreambreaker", inverted=True)
        self.assertFalse(ctrl.is_holding)

        # Fish is far LEFT of bar center (bar needs to move LEFT)
        # Inverted mode (>=40%) -> wants LEFT movement -> hold()!
        ctrl.update(550, 120, 762, bar_left=450, bar_right=650, special_rod="Dreambreaker", inverted=True)
        self.assertTrue(ctrl.is_holding)

        # Back below 40% (inverted=False) -> wants LEFT movement -> release()!
        ctrl.update(550, 120, 762, bar_left=450, bar_right=650, special_rod="Dreambreaker", inverted=False)
        self.assertFalse(ctrl.is_holding)

    def test_reach_boundaries_invert_cleanly(self):
        mouse = _FakeMouse()
        ctrl = ReelController(mouse_controller=mouse)

        # Bar width 408 -> half_w = 204 -> min_reach = 204, max_reach = 558
        # Fish near left wall (fish_x=50 < 204): want bar all the way LEFT
        ctrl.update(350, 50, 762, bar_left=146, bar_right=554, special_rod="Dreambreaker", inverted=True)
        self.assertTrue(ctrl.is_holding, "Inverted <min_reach must HOLD to pin bar left")

        # Fish near right wall (fish_x=710 > 558): want bar all the way RIGHT
        ctrl.update(350, 710, 762, bar_left=146, bar_right=554, special_rod="Dreambreaker", inverted=True)
        self.assertFalse(ctrl.is_holding, "Inverted >max_reach must RELEASE to pin bar right")

    def test_mode_flip_does_not_spike_velocity(self):
        mouse = _FakeMouse()
        ctrl = ReelController(mouse_controller=mouse)
        ctrl.update(380, 380, 762, bar_left=180, bar_right=580, special_rod="Dreambreaker", inverted=False)
        time.sleep(0.02)
        ctrl.update(382, 380, 762, bar_left=182, bar_right=582, special_rod="Dreambreaker", inverted=True)
        self.assertLess(abs(ctrl.bar_vel), 300.0)


class TestDreambreakerOverlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls._app = QApplication.instance() or QApplication([])

    def test_overlay_paint_does_not_crash_in_both_modes(self):
        ov = BarOverlay()
        ov.set_special_rod("Dreambreaker")
        for inv, prog in ((False, 0.25), (True, 0.62)):
            ov.update_vision({
                "bar_found": True,
                "bar_left": 176,
                "bar_right": 585,
                "bar_center": 380,
                "fish_found": True,
                "fish_x": 400,
                "frame_width": 762,
                "special_rod": "Dreambreaker",
                "progress": prog,
                "inverted": inv,
            })
            ov.repaint()

    def test_gui_dropdown_selects_dreambreaker(self):
        from fischflow.ui.main_window import MainWindow

        orig_rod = config.SPECIAL_ROD
        win = MainWindow()
        try:
            items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            idx = next((i for i, t in enumerate(items) if "Dreambreaker" in t), -1)
            self.assertGreaterEqual(idx, 0)
            win.combo_rod.setCurrentIndex(idx)
            self.assertEqual(win.worker.special_rod, "Dreambreaker")
            win.vision_widget.update_vision({
                "bar_found": True,
                "bar_left": 176,
                "bar_right": 585,
                "bar_center": 380,
                "fish_x": 390,
                "frame_width": 762,
                "special_rod": "Dreambreaker",
                "progress": 0.52,
                "inverted": True,
            })
            win.vision_widget.repaint()
        finally:
            win.close()
            config.SPECIAL_ROD = orig_rod


if __name__ == "__main__":
    unittest.main()

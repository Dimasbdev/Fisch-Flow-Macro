"""Unit tests for Halibut Harpoon Special Rod (registry, indigo bar & harpoon needle detection, CLI)."""

import os
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import main as cli_main
from fischflow.core import config
from fischflow.core.controller import ReelController
from fischflow.core.rods import get_rod_profile, list_rod_profiles, resolve_rod_name
from fischflow.vision import GameVision, _detect_halibut_exclamation


def _draw_excl_badge(frame, cx, cy, radius=20, include_cutout=True):
    """Draw circular blue '!' harpoon badge above the track (matches 1080p live sprite)."""
    cv2.circle(frame, (cx, cy), radius, (44, 68, 203), -1)
    cv2.circle(frame, (cx, cy), radius, (12, 16, 48), 2)
    if include_cutout:
        cv2.rectangle(frame, (cx - 4, cy - radius + 7), (cx + 4, cy + 2), (9, 14, 43), -1)
        cv2.circle(frame, (cx, cy + radius - 9), 4, (9, 14, 43), -1)


def _make_halibut_frame(
    bar_l=232,
    bar_r=529,
    fish_x=380,
    hide_needle=False,
    orange_hat_icon=True,
    w=763,
    h=60,
    track_top=18,
    excl_x=-1,
    excl_cutout=True,
):
    """Build a synthetic Halibut Harpoon minigame frame (standard 60px or 190px MONITOR_HALIBUT)."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Bright daylight sand background outside the track
    frame[:, :] = (218, 208, 184)

    # Dark navy-blue track with bright indigo wave stripe (track_top .. track_top+28)
    tt = int(track_top)
    frame[tt:tt + 28, :] = (40, 38, 117)
    frame[tt + 10:tt + 17, :] = (78, 72, 178)

    # Indigo-purple player bar (R=81..84, G=65..72, B=149..160; center 86,78,163)
    if bar_l >= 0 and bar_r >= bar_l:
        frame[tt + 2:tt + 26, bar_l:bar_r + 1] = (82, 67, 154)
        frame[tt + 10:tt + 17, bar_l:bar_r + 1] = (86, 78, 163)
        # Translucent <- / -> arrows at inner bar edges (not pitch black)
        if bar_r - bar_l > 40:
            frame[tt + 11:tt + 16, bar_l + 10:bar_l + 18] = (58, 52, 118)
            frame[tt + 11:tt + 16, bar_r - 17:bar_r - 9] = (58, 52, 118)

    # Circular blue '!' barrage marker overhead when requested
    if excl_x >= 0 and tt >= 48:
        _draw_excl_badge(frame, int(excl_x), tt - 32, radius=20, include_cutout=excl_cutout)

    # Top-hat fish icon above track (white or peach-orange as progress stacks)
    if fish_x >= 0:
        fx0 = max(0, fish_x - 8)
        fx1 = min(w, fish_x + 9)
        frame[max(0, tt - 15):max(1, tt - 3), fx0:fx1] = (225, 145, 92) if orange_hat_icon else (235, 235, 235)
        frame[max(0, tt - 17):max(1, tt - 11), max(0, fish_x - 5):min(w, fish_x + 6)] = (14, 14, 18)

        # Solid black vertical harpoon line crossing track/bar
        if not hide_needle:
            nx0 = max(0, fish_x - 3)
            nx1 = min(w, fish_x + 4)
            frame[tt:tt + 28, nx0:nx1] = (8, 8, 10)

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
        self.assertTrue(profile.is_halibut)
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

    def test_monitor_halibut_geometry_and_overlay_clearance(self):
        mon = getattr(config, "MONITOR_HALIBUT", {})
        self.assertGreaterEqual(mon.get("height", 0), 150)
        self.assertLess(mon.get("top", 9999), config.BAR_TOP - 80)
        overlay_top = config.BAR_TOP + config.BAR_HEIGHT + config.STANDARD_BAR_BOTTOM_EXTRA + 6
        self.assertGreater(overlay_top, mon["top"] + mon["height"])

    def test_detect_exclamation_and_dual_coverage_target(self):
        # Reachable off-center '!': midpoint centering between fish (379) and '!' (589) -> 484
        frame = _make_halibut_frame(
            bar_l=214, bar_r=545, fish_x=379, w=762, h=190, track_top=92, excl_x=589, excl_cutout=True
        )
        res = self.gv.detect_bar_and_fish(frame, special_rod="Halibut Harpoon")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res.get("note_x", -1), 589, delta=4)
        self.assertAlmostEqual(res.get("target_x", -1), 484, delta=6)
        self.assertTrue(res.get("is_note", False))

    def test_clamped_dual_coverage_and_unreachable_fallback(self):
        # Wide reachable span (265px <= 0.88*332=292px): clamped shift keeps fish safe & reaches '!'
        frame_wide = _make_halibut_frame(
            bar_l=214, bar_r=545, fish_x=379, w=762, h=190, track_top=92, excl_x=644, excl_cutout=True
        )
        res_wide = self.gv.detect_bar_and_fish(frame_wide, special_rod="Halibut Harpoon")
        self.assertTrue(res_wide.get("is_note", False))
        self.assertAlmostEqual(res_wide.get("target_x", -1), 505, delta=8)

        # Physically unreachable span (540px > 0.88*332): falls back to safe centered fish_x tracking
        gv_far = GameVision()
        frame_far = _make_halibut_frame(
            bar_l=400, bar_r=731, fish_x=680, w=762, h=190, track_top=92, excl_x=140, excl_cutout=True
        )
        res_far = gv_far.detect_bar_and_fish(frame_far, special_rod="Halibut Harpoon")
        self.assertAlmostEqual(res_far.get("note_x", -1), 140, delta=4)
        self.assertFalse(res_far.get("is_note", True))
        self.assertAlmostEqual(res_far.get("target_x", -1), res_far["fish_x"], delta=3)

    def test_reject_uniform_blue_cube_vfx_and_high_particles(self):
        frame = _make_halibut_frame(bar_l=214, bar_r=545, fish_x=379, w=762, h=190, track_top=92, excl_x=-1)
        # Uniform translucent blue 3D cube in sky/water above track (no interior dark '!' cutout)
        cv2.rectangle(frame, (340, 26), (510, 74), (44, 74, 198), -1)
        # Small blue particle spark too high above track (gap > 52)
        cv2.rectangle(frame, (180, 12), (195, 26), (40, 70, 210), -1)
        # Solid circular blue orb without interior '!' cutout
        _draw_excl_badge(frame, 600, 58, radius=20, include_cutout=False)
        self.assertEqual(_detect_halibut_exclamation(frame, 92, 762, 190, fish_x=379), -1)
        res = self.gv.detect_bar_and_fish(frame, special_rod="Halibut Harpoon")
        self.assertNotIn("note_x", res)


if __name__ == "__main__":
    unittest.main()

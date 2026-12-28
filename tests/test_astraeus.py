"""
Unit test suite for Astraeus Serenade (FischFlow)
Tests gold-purple gradient bar detection, sepia fish line, arrow/color fallbacks,
ring buffer, PD controller, boundary tolerances, and edge cases.
"""

import os
import sys
import cv2
import unittest
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    parse_color_list,
    find_row_runs,
    create_multi_color_mask,
    detect_astraeus,
    GameVision
)
from fischflow.core.controller import ReelController


def make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=280,
                        fish_color=(152, 129, 110),
                        left_color=(216, 197, 91),
                        right_color=(158, 89, 255),
                        bg_color=(30, 30, 36),
                        bar_top_extra=18, bar_h=28,
                        arrow_x=-1):
    """
    Create a synthetic Astraeus Serenade minigame frame with a gold-purple gradient bar.
    """
    frame = np.full((h, w, 3), bg_color, dtype=np.uint8)

    y_start = bar_top_extra
    y_end = bar_top_extra + bar_h

    if bar_l >= 0 and bar_r > bar_l:
        bw = bar_r - bar_l
        for x in range(bar_l, bar_r + 1):
            t = (x - bar_l) / float(max(1, bw))
            r = int(round(left_color[0] * (1.0 - t) + right_color[0] * t))
            g = int(round(left_color[1] * (1.0 - t) + right_color[1] * t))
            b = int(round(left_color[2] * (1.0 - t) + right_color[2] * t))
            frame[y_start:y_end, x] = [np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)]

    # Draw vertical fish line when valid
    if fish_x >= 0 and fish_color is not None:
        for fx in range(max(0, fish_x - 1), min(w, fish_x + 2)):
            frame[y_start:y_end, fx] = fish_color

    # Draw arrow fallback if fish_color is None but arrow_x is specified
    if arrow_x >= 0:
        arrow_col = getattr(config, 'ASTRAEUS_ARROW_COLOR', (132, 133, 135))
        for ax in range(max(0, arrow_x - 1), min(w, arrow_x + 2)):
            frame[y_start + 4:y_end - 4, ax] = arrow_col

    return frame


class TestAstraeusConfig(unittest.TestCase):
    def test_default_constants(self):
        self.assertEqual(config.ASTRAEUS_BAR_LEFT_COLOR, (216, 197, 91))
        self.assertEqual(config.ASTRAEUS_BAR_RIGHT_COLOR, (158, 89, 255))
        self.assertEqual(config.ASTRAEUS_BAR_TOLERANCE, 10)
        self.assertEqual(config.ASTRAEUS_FISH_COLOR, (152, 129, 110))
        self.assertEqual(config.ASTRAEUS_FISH_TOLERANCE, 20)
        self.assertEqual(config.ASTRAEUS_ARROW_COLOR, (132, 133, 135))
        self.assertEqual(config.ASTRAEUS_ARROW_TOLERANCE, 15)

    def test_color_strings_parsing(self):
        left_cols = parse_color_list(config.ASTRAEUS_BAR_LEFT_COLORS)
        self.assertIn((216, 197, 91), left_cols)
        self.assertIn((204, 193, 154), left_cols)  # Fallback 0xCCC19A

        right_cols = parse_color_list(config.ASTRAEUS_BAR_RIGHT_COLORS)
        self.assertIn((158, 89, 255), right_cols)
        self.assertIn((132, 90, 192), right_cols)  # Fallback 0x845AC0

        fish_cols = parse_color_list(config.ASTRAEUS_FISH_COLORS)
        self.assertIn((152, 129, 110), fish_cols)
        self.assertIn((140, 122, 126), fish_cols)  # Fallback 0x8C7A7E
        self.assertIn((67, 75, 91), fish_cols)     # Standard fish 0x434B5B


class TestCreateMultiColorMask(unittest.TestCase):
    def test_empty_or_none(self):
        img = np.zeros((28, 100, 3), dtype=np.uint8)
        mask = create_multi_color_mask(img, [], 10)
        self.assertEqual(mask.shape, (28, 100))
        self.assertEqual(np.count_nonzero(mask), 0)

        mask_none = create_multi_color_mask(None, [(216, 197, 91)], 10)
        self.assertEqual(mask_none.size, 0)

    def test_single_and_multi_color_matching(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[2, 3] = [216, 197, 91]   # Gold
        img[5, 5] = [204, 193, 154]  # Fallback
        img[7, 7] = [100, 100, 100]  # Non-matching

        # Tolerance 10: only gold matches
        mask1 = create_multi_color_mask(img, [(216, 197, 91)], 10)
        self.assertEqual(mask1[2, 3], 255)
        self.assertEqual(mask1[5, 5], 0)
        self.assertEqual(mask1[7, 7], 0)

        # Multi-color: both match
        mask2 = create_multi_color_mask(img, [(216, 197, 91), (204, 193, 154)], 10)
        self.assertEqual(mask2[2, 3], 255)
        self.assertEqual(mask2[5, 5], 255)
        self.assertEqual(mask2[7, 7], 0)

    def test_boundary_tolerance(self):
        img = np.zeros((5, 5, 3), dtype=np.uint8)
        base = np.array([150, 150, 150])
        img[0, 0] = base + 10  # Exactly at tolerance 10 boundary
        img[0, 1] = base + 11  # Outside tolerance 10

        mask = create_multi_color_mask(img, [tuple(base)], 10)
        self.assertEqual(mask[0, 0], 255)
        self.assertEqual(mask[0, 1], 0)


class TestAstraeusBarDetection(unittest.TestCase):
    def test_synthetic_gradient_bar_normal(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=280)
        res = detect_astraeus(frame)

        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        # Check bar edge accuracy (+-2 px tolerance)
        self.assertAlmostEqual(res["bar_left"], 200, delta=2)
        self.assertAlmostEqual(res["bar_right"], 350, delta=2)
        self.assertAlmostEqual(res["bar_center"], 275, delta=2)
        self.assertAlmostEqual(res["fish_x"], 280, delta=2)
        self.assertEqual(res["special_rod"], "Astraeus Serenade")

    def test_bar_at_different_positions(self):
        # Left side
        f_left = make_astraeus_frame(w=762, h=46, bar_l=40, bar_r=160, fish_x=100)
        r_left = detect_astraeus(f_left)
        self.assertTrue(r_left["bar_found"])
        self.assertAlmostEqual(r_left["bar_left"], 40, delta=2)
        self.assertAlmostEqual(r_left["bar_right"], 160, delta=2)

        # Right side
        f_right = make_astraeus_frame(w=762, h=46, bar_l=550, bar_r=700, fish_x=620)
        r_right = detect_astraeus(f_right)
        self.assertTrue(r_right["bar_found"])
        self.assertAlmostEqual(r_right["bar_left"], 550, delta=2)
        self.assertAlmostEqual(r_right["bar_right"], 700, delta=2)

    def test_bar_width_variations(self):
        # Narrow bar (width 35 px)
        f_narrow = make_astraeus_frame(w=762, h=46, bar_l=300, bar_r=335, fish_x=315)
        r_narrow = detect_astraeus(f_narrow)
        self.assertTrue(r_narrow["bar_found"])
        self.assertAlmostEqual(r_narrow["bar_right"] - r_narrow["bar_left"], 35, delta=2)

        # Wide bar (width 250 px)
        f_wide = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=450, fish_x=300)
        r_wide = detect_astraeus(f_wide)
        self.assertTrue(r_wide["bar_found"])
        self.assertAlmostEqual(r_wide["bar_right"] - r_wide["bar_left"], 250, delta=2)

    def test_bar_with_fallback_colors(self):
        # Fallback gold 0xCCC19A (204, 193, 154) and purple 0x845AC0 (132, 90, 192)
        frame = make_astraeus_frame(
            w=762, h=46, bar_l=180, bar_r=320, fish_x=250,
            left_color=(204, 193, 154),
            right_color=(132, 90, 192)
        )
        res = detect_astraeus(frame)
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 180, delta=2)
        self.assertAlmostEqual(res["bar_right"], 320, delta=2)

    def test_frame_without_top_padding(self):
        # Exact 28 px frame (without 18 px BAR_TOP_EXTRA)
        frame = make_astraeus_frame(w=762, h=28, bar_l=150, bar_r=280, fish_x=200, bar_top_extra=0, bar_h=28)
        res = detect_astraeus(frame, bar_offset_y=18, bar_height=28)
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 150, delta=2)
        self.assertAlmostEqual(res["bar_right"], 280, delta=2)


class TestAstraeusFishMarkers(unittest.TestCase):
    def test_primary_fish_color(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=260, fish_color=(152, 129, 110))
        res = detect_astraeus(frame)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 260, delta=2)

    def test_fallback_fish_color_8c7a7e(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=310, fish_color=(140, 122, 126))
        res = detect_astraeus(frame)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 310, delta=2)

    def test_fallback_fish_color_standard_434b5b(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=220, fish_color=(67, 75, 91))
        res = detect_astraeus(frame)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 220, delta=2)

    def test_arrow_fallback_when_fish_color_missing(self):
        # No fish line (fish_color=None), but arrow present at arrow_x=270
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=-1, fish_color=None, arrow_x=270)
        res = detect_astraeus(frame)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 270, delta=2)

    def test_fish_at_bar_boundaries(self):
        # Fish at left bar edge
        f1 = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=202)
        r1 = detect_astraeus(f1)
        self.assertTrue(r1["fish_found"])
        self.assertAlmostEqual(r1["fish_x"], 202, delta=2)

        # Fish at right bar edge
        f2 = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=348)
        r2 = detect_astraeus(f2)
        self.assertTrue(r2["fish_found"])
        self.assertAlmostEqual(r2["fish_x"], 348, delta=2)

    def test_fish_outside_bar_on_track(self):
        # Fish far outside the player bar
        frame = make_astraeus_frame(w=762, h=46, bar_l=300, bar_r=450, fish_x=80)
        res = detect_astraeus(frame)
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 80, delta=2)

    def test_temporal_tracking_with_last_fish_x(self):
        # Two candidate fish line markers
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=400, fish_x=230)
        # Add distractor marker at x=370
        frame[18:46, 369:372] = (152, 129, 110)

        # With last_fish_x = 365, must pick candidate at x=370
        res = detect_astraeus(frame, last_fish_x=365)
        self.assertAlmostEqual(res["fish_x"], 370, delta=2)

        # With last_fish_x = 225, must pick candidate at x=230
        res2 = detect_astraeus(frame, last_fish_x=225)
        self.assertAlmostEqual(res2["fish_x"], 230, delta=2)


class TestAstraeusEdgeCases(unittest.TestCase):
    def test_blank_or_dark_track(self):
        frame = np.full((46, 762, 3), (30, 30, 36), dtype=np.uint8)
        res = detect_astraeus(frame)
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["fish_found"])
        self.assertEqual(res["bar_center"], -1)
        self.assertEqual(res["fish_x"], -1)

    def test_invalid_or_none_frame(self):
        res1 = detect_astraeus(None)
        self.assertFalse(res1["active"])

        res2 = detect_astraeus(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertFalse(res2["active"])

        res3 = detect_astraeus(np.zeros((10,), dtype=np.uint8))
        self.assertFalse(res3["active"])

    def test_speckle_noise_rejection(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=250, bar_r=380, fish_x=300)
        # Add 1-pixel isolated gold noise at x=20 and purple at x=700
        frame[25, 20] = (216, 197, 91)
        frame[26, 700] = (158, 89, 255)

        res = detect_astraeus(frame)
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 250, delta=2)
        self.assertAlmostEqual(res["bar_right"], 380, delta=2)

    def test_oversized_bar_rejection(self):
        # Reject full-track borders exceeding 90% of capture width (685 px at width 762)
        frame = make_astraeus_frame(w=762, h=46, bar_l=15, bar_r=735, fish_x=300)
        res = detect_astraeus(frame)
        self.assertFalse(res["bar_found"])

    def test_moving_fish_capsule_beats_stationary_center_star(self):
        # Stationary lavender center star at x=380 must NOT hijack moving fish capsule at x=552
        frame = np.full((90, 762, 3), (48, 42, 46), dtype=np.uint8)
        frame[19:50, :] = (30, 23, 40)
        frame[19:50, 69:73] = (216, 197, 91)
        frame[19:50, 691:695] = (158, 89, 255)
        # Stationary decorative star at center x=380
        frame[24:44, 372:389] = (225, 189, 251)
        # Real moving sepia fish capsule far to the right at x=552..555
        frame[20:48, 551:556] = (142, 122, 86)

        res = detect_astraeus(frame)
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 553, delta=4)

    def test_post_catch_white_bait_text_not_detected_as_bar(self):
        # Thin white post-catch bait/speed tooltip text over dark night water must NOT stay active
        frame = np.full((90, 762, 3), (22, 26, 34), dtype=np.uint8)
        frame[28:35, 311:368] = (238, 238, 238)  # 7px-tall, 57px-wide tooltip text
        res = detect_astraeus(frame)
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])

    def test_partial_occlusion_left_edge_only_with_history(self):
        # Right purple edge fully occluded, but left gold edge visible
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=320, fish_x=240)
        frame[18:46, 260:325] = (30, 30, 36)

        # Previous bar width history = 120 px
        res = detect_astraeus(frame, bar_width_history=[120, 120])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 200, delta=2)
        self.assertAlmostEqual(res["bar_right"], 320, delta=2)

    def test_partial_occlusion_right_edge_only_with_history(self):
        # Left gold edge fully occluded, but right purple edge visible
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=320, fish_x=280)
        frame[18:46, 195:260] = (30, 30, 36)

        # Previous bar width history = 120 px
        res = detect_astraeus(frame, bar_width_history=[120, 120])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_right"], 320, delta=2)
        self.assertAlmostEqual(res["bar_left"], 200, delta=2)

    def test_fallback_to_standard_white_bar(self):
        # Astraeus profile active, but frame contains a standard white bar
        frame = np.full((46, 762, 3), (30, 30, 36), dtype=np.uint8)
        # Draw white bar 0xF1F1F1 at x=220..340
        frame[18:46, 220:341] = (241, 241, 241)
        # Standard fish line 0x434B5B at x=280
        frame[18:46, 279:282] = (67, 75, 91)

        res = detect_astraeus(frame)
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 220, delta=2)
        self.assertAlmostEqual(res["bar_right"], 340, delta=2)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 280, delta=2)


class TestAstraeusControllerIntegration(unittest.TestCase):
    def setUp(self):
        self.ctrl = ReelController()

    def test_astraeus_steering_hold_when_behind(self):
        # Target (fish) right of bar (pos_error < -stop_dist) -> must HOLD
        self.ctrl.reset()
        self.ctrl.update(
            bar_center=200, fish_x=350, frame_width=762,
            bar_left=150, bar_right=250, special_rod="Astraeus Serenade"
        )
        self.assertTrue(self.ctrl.is_holding)

    def test_astraeus_steering_release_when_ahead(self):
        # Bar already overshot past target to the right -> must RELEASE
        self.ctrl.reset()
        self.ctrl.is_holding = True
        self.ctrl.update(
            bar_center=400, fish_x=250, frame_width=762,
            bar_left=350, bar_right=450, special_rod="Astraeus Serenade"
        )
        self.assertFalse(self.ctrl.is_holding)

    def test_astraeus_min_reach_boundary(self):
        # Target outside MinReach (pressed right up against left edge) -> release
        self.ctrl.reset()
        self.ctrl.is_holding = True
        self.ctrl.update(
            bar_center=100, fish_x=10, frame_width=762,
            bar_left=70, bar_right=130, special_rod="Astraeus Serenade"
        )
        self.assertFalse(self.ctrl.is_holding)

    def test_astraeus_max_reach_boundary(self):
        # Target outside MaxReach (pressed right up against right edge) -> hold
        self.ctrl.reset()
        self.ctrl.update(
            bar_center=660, fish_x=750, frame_width=762,
            bar_left=630, bar_right=690, special_rod="Astraeus Serenade"
        )
        self.assertTrue(self.ctrl.is_holding)


class TestAstraeusGameVisionIntegration(unittest.TestCase):
    def setUp(self):
        self.vision = GameVision()

    def test_detect_bar_and_fish_dispatch_astraeus(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=180, bar_r=310, fish_x=240)
        res = self.vision.detect_bar_and_fish(frame, special_rod="Astraeus Serenade")

        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertEqual(res["special_rod"], "Astraeus Serenade")
        self.assertEqual(self.vision.last_fish_x, res["fish_x"])
        self.assertIn(130, self.vision.astraeus_bar_widths)

    def test_vision_reset_clears_astraeus_state(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=180, bar_r=310, fish_x=240)
        self.vision.detect_bar_and_fish(frame, special_rod="Astraeus Serenade")
        self.assertGreater(len(self.vision.astraeus_bar_widths), 0)
        self.assertGreater(self.vision.last_fish_x, 0)

        self.vision.reset()
        self.assertEqual(len(self.vision.astraeus_bar_widths), 0)
        self.assertEqual(self.vision.last_fish_x, -1)

    def test_config_special_rod_routing(self):
        # Modifying global config.SPECIAL_ROD
        orig_rod = getattr(config, 'SPECIAL_ROD', 'None')
        try:
            config.SPECIAL_ROD = "Astraeus Serenade"
            frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=340, fish_x=270)
            res = self.vision.detect_bar_and_fish(frame)
            self.assertEqual(res["special_rod"], "Astraeus Serenade")
            self.assertTrue(res["bar_found"])
        finally:
            config.SPECIAL_ROD = orig_rod


class TestAstraeusCLIAndGUI(unittest.TestCase):
    def test_cli_parsing(self):
        from main import resolve_cli_rod
        import sys

        orig_argv = sys.argv[:]
        orig_special = getattr(config, 'SPECIAL_ROD', 'None')
        try:
            sys.argv = ["main.py", "--rod", "astraeus"]
            rod = resolve_cli_rod()
            self.assertEqual(rod, "Astraeus Serenade")
            self.assertEqual(config.SPECIAL_ROD, "Astraeus Serenade")

            sys.argv = ["main.py", "-r", "astraenus"]
            rod2 = resolve_cli_rod()
            self.assertEqual(rod2, "Astraeus Serenade")

            # Test direct flag --astraeus and --astra
            sys.argv = ["main.py", "--astraeus"]
            rod3 = resolve_cli_rod()
            self.assertEqual(rod3, "Astraeus Serenade")

            sys.argv = ["main.py", "--astra"]
            rod4 = resolve_cli_rod()
            self.assertEqual(rod4, "Astraeus Serenade")

            # Test --rod=astraeus and -r=astraeus syntax
            sys.argv = ["main.py", "--rod=astraeus"]
            rod5 = resolve_cli_rod()
            self.assertEqual(rod5, "Astraeus Serenade")

            sys.argv = ["main.py", "-r=ASTRAEUS"]
            rod6 = resolve_cli_rod()
            self.assertEqual(rod6, "Astraeus Serenade")
        finally:
            sys.argv = orig_argv
            config.SPECIAL_ROD = orig_special


class TestAstraeusRobustnessAndEdgeFixes(unittest.TestCase):
    def test_color_input_types_string_tuple_int(self):
        # Ensure detect_astraeus never crashes when given string, tuple, or int colors
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=340, fish_x=270)
        res = detect_astraeus(
            frame,
            left_colors="0xD8C55B",
            right_colors=(158, 89, 255),
            fish_colors="0x98816E",
            arrow_colors=0x848587
        )
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 200, delta=2)
        self.assertAlmostEqual(res["bar_right"], 340, delta=2)

    def test_parse_color_list_with_various_types(self):
        # List-of-tuples format must not be mangled by string splitting
        parsed_tuples = parse_color_list([(216, 197, 91), (204, 193, 154)])
        self.assertEqual(parsed_tuples, [(216, 197, 91), (204, 193, 154)])

        # Single tuple
        single_tuple = parse_color_list((216, 197, 91))
        self.assertEqual(single_tuple, [(216, 197, 91)])

        # Integer hex
        parsed_int = parse_color_list(0xD8C55B)
        self.assertEqual(parsed_int, [(216, 197, 91)])

    def test_history_noise_rejection(self):
        # Real bar at x=200..325 (width 125, thick edges)
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=325, fish_x=250)
        # Add 2-pixel noise specks at x=500 and x=620 (width 120 matching med_hist)
        frame[20:22, 500] = (216, 197, 91)
        frame[20:22, 620] = (158, 89, 255)

        res = detect_astraeus(frame, bar_width_history=[120, 120, 120])
        # Must select real bar at x=200..325, NOT noise specks at x=500..620
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 200, delta=2)
        self.assertAlmostEqual(res["bar_right"], 325, delta=2)

    def test_partial_occlusion_with_opposite_noise(self):
        frame = np.full((46, 762, 3), (30, 30, 36), dtype=np.uint8)
        # Left edge of real bar strongly visible at x=50..55
        frame[18:46, 50:56] = (216, 197, 91)
        # Right edge occluded, but tiny purple noise exists at x=750..751
        frame[20:22, 750] = (158, 89, 255)

        res = detect_astraeus(frame, bar_width_history=[120, 120])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 50, delta=2)
        self.assertAlmostEqual(res["bar_right"], 170, delta=2)

    def test_small_frame_rejection(self):
        frame_tiny = np.zeros((5, 30, 3), dtype=np.uint8)
        res = detect_astraeus(frame_tiny)
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["fish_found"])

    def test_fish_tracking_search_window(self):
        frame = make_astraeus_frame(w=762, h=46, bar_l=200, bar_r=350, fish_x=280)
        # Add tiny speck near old position x=100
        frame[20:22, 100] = (152, 129, 110)

        # Fish is at x=280 (> 55 px from x=100), so tiny speck at x=100 must not hijack tracking
        res = detect_astraeus(frame, last_fish_x=100)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 280, delta=2)


class TestAstraeusGUIWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from PyQt5.QtWidgets import QApplication
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        cls.app = QApplication.instance() or QApplication(["test_astraeus"])

    def test_live_bar_widget_astraeus_render(self):
        from fischflow.ui.main_window import LiveBarWidget
        from PyQt5.QtGui import QPixmap, QPainter

        widget = LiveBarWidget()
        widget.resize(762, 44)
        widget.update_vision({
            'special_rod': 'Astraeus Serenade',
            'bar_left': 200,
            'bar_right': 350,
            'fish_x': 275,
            'frame_width': 762
        })
        pixmap = QPixmap(widget.size())
        painter = QPainter(pixmap)
        widget.render(painter)
        painter.end()
        self.assertEqual(widget.special_rod, "Astraeus Serenade")

    def test_gui_profile_switch(self):
        from fischflow.ui.main_window import MainWindow
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        win = MainWindow()
        try:
            win.show()
            combo_texts = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            self.assertTrue(any('Astraeus' in t for t in combo_texts))

            for i, t in enumerate(combo_texts):
                if 'Astraeus' in t:
                    win.combo_rod.setCurrentIndex(i)
                    break

            self.assertEqual(win.worker.special_rod, 'Astraeus Serenade')
            self.assertTrue(win.astraeus_group.isVisible())
            self.assertFalse(win.tryhard_group.isVisible())

            # Test updating Astraeus config through GUI
            win.txt_ast_left_col.setText("0xD8C55B, 0xCCC19A")
            win.spin_ast_bar_tol.setValue(12)
            win.spin_ast_fish_tol.setValue(22)
            self.assertEqual(config.ASTRAEUS_BAR_TOLERANCE, 12)
            self.assertEqual(config.ASTRAEUS_FISH_TOLERANCE, 22)

            # Ensure unimplemented rods were removed from GUI dropdown list (Lullaby, Pinion's Aria & Duskwire are implemented)
            for unimpl in ("Castbound", "Splitbranch", "Recordbreaker", "Tranquility"):
                self.assertFalse(any(unimpl.lower() in t.lower() for t in combo_texts), f"{unimpl} should be removed from dropdown")
            self.assertTrue(any("lullaby" in t.lower() for t in combo_texts), "Lullaby should be present in dropdown")
            self.assertTrue(any("pinion" in t.lower() for t in combo_texts), "Pinion's Aria should be present in dropdown")
            self.assertTrue(any("duskwire" in t.lower() for t in combo_texts), "Duskwire should be present in dropdown")
        finally:
            win.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_extended_capture_herculean_bar_and_progress_bar_rejection(self):
        """Extended capture (90px) supports wide Herculean bars (~623px) without progress bar or bright UI hijacking."""
        frame = np.full((90, 762, 3), (48, 42, 46), dtype=np.uint8)
        # Dark track on rows y=19..49
        frame[19:50, :] = (30, 23, 40)
        # Herculean bar (bar_l=69..bar_r=692) + top & bottom gradient outlines
        frame[12:52, 69:71] = (216, 197, 91)
        frame[12:52, 691:693] = (158, 89, 255)
        frame[19:50, 98:114] = (216, 197, 91)
        frame[19:50, 653:670] = (158, 89, 255)
        # Star fish core at center (x=380)
        frame[24:44, 372:389] = (225, 189, 251)
        # Thin lower progress bar (y=77..87) that must be ignored
        frame[77:87, 168:284] = (158, 89, 255)
        frame[77:87, 168:175] = (216, 197, 91)

        gv = GameVision()
        res = gv.detect_bar_and_fish(frame, special_rod="Astraeus Serenade")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 69, delta=3)
        self.assertAlmostEqual(res["bar_right"], 692, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 380, delta=6)

        # Bright UI/emote frame without dark track must be rejected
        f_ui = np.full((90, 762, 3), (185, 178, 192), dtype=np.uint8)
        f_ui[20:48, 220:340] = (241, 241, 241)
        res_ui = gv.detect_bar_and_fish(f_ui, special_rod="Astraeus Serenade")
        self.assertFalse(res_ui["active"])
        self.assertFalse(res_ui["bar_found"])


SCREENSHOT_PATH = "/home/df/.gemini/antigravity-cli/brain/007f3528-5751-4ca5-8d19-743e8843c151/.user_uploaded/uploaded_media_1795303767026.jpg"

class TestAstraeusRealScreenshotData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(SCREENSHOT_PATH):
            raise unittest.SkipTest(f"Screenshot file not found at {SCREENSHOT_PATH}")
        cls.img_bgr = cv2.imread(SCREENSHOT_PATH)
        cls.img_rgb = cv2.cvtColor(cls.img_bgr, cv2.COLOR_BGR2RGB)

    def test_real_screenshot_bar_and_fish_detection(self):
        top = config.BAR_TOP - getattr(config, 'BAR_TOP_EXTRA', 18)
        bottom = config.BAR_BOTTOM
        left = config.BAR_LEFT
        right = config.BAR_RIGHT
        crop = self.img_rgb[top:bottom, left:right]

        res = detect_astraeus(crop)
        self.assertTrue(res["active"], "Minigame must be detected as active in real screenshot")
        self.assertTrue(res["bar_found"], "Player bar must be detected in real screenshot")
        self.assertTrue(res["fish_found"], "Star marker target must be detected in real screenshot")

        bar_w = res["bar_right"] - res["bar_left"]
        self.assertLess(bar_w, 350, f"Detected bar width ({bar_w} px) should be the real bar, NOT track width ~571 px")
        self.assertGreater(bar_w, 150, f"Detected bar width ({bar_w} px) should be >= 150 px")
        self.assertAlmostEqual(res["bar_left"], 254, delta=25)
        self.assertAlmostEqual(res["bar_right"], 498, delta=25)
        self.assertAlmostEqual(res["bar_center"], 376, delta=25)
        self.assertAlmostEqual(res["fish_x"], 380, delta=15)

    def test_real_screenshot_game_vision_wrapper(self):
        top = config.BAR_TOP - getattr(config, 'BAR_TOP_EXTRA', 18)
        bottom = config.BAR_BOTTOM
        left = config.BAR_LEFT
        right = config.BAR_RIGHT
        crop = self.img_rgb[top:bottom, left:right]

        gv = GameVision()
        res = gv.detect_bar_and_fish(crop, special_rod="Astraeus Serenade")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertLess(res["bar_right"] - res["bar_left"], 350)
        self.assertAlmostEqual(res["fish_x"], 380, delta=15)

    def test_real_screenshot_shifted_bar_left_and_right(self):
        top = config.BAR_TOP - getattr(config, 'BAR_TOP_EXTRA', 18)
        bottom = config.BAR_BOTTOM
        left = config.BAR_LEFT
        right = config.BAR_RIGHT
        real_crop = self.img_rgb[top:bottom, left:right]

        bar_w = 244
        bar_slice = real_crop[:, 254:498].copy()
        bg_tile = np.tile(real_crop[:, 550:600], (1, 5, 1))[:, :bar_w]

        # Shift bar to the left (x=120..364)
        shifted_l = real_crop.copy()
        shifted_l[:, 254:498] = bg_tile
        shifted_l[:, 120:120+bar_w] = bar_slice

        res_l = detect_astraeus(shifted_l)
        self.assertTrue(res_l["active"])
        self.assertTrue(res_l["bar_found"])
        detected_w = res_l["bar_right"] - res_l["bar_left"]
        self.assertGreater(detected_w, 180, f"Detected bar width ({detected_w} px) should not be cut off")
        self.assertAlmostEqual(res_l["bar_left"], 120, delta=25)
        self.assertAlmostEqual(res_l["bar_right"], 364, delta=25)

        # Shift bar to the right (x=390..634)
        shifted_r = real_crop.copy()
        shifted_r[:, 254:498] = bg_tile
        shifted_r[:, 390:390+bar_w] = bar_slice

        res_r = detect_astraeus(shifted_r)
        self.assertTrue(res_r["active"])
        self.assertTrue(res_r["bar_found"])
        self.assertAlmostEqual(res_r["bar_left"], 390, delta=25)
        self.assertAlmostEqual(res_r["bar_right"], 634, delta=25)

    def test_all_water_slices_inactive(self):
        # Test various water slices from the real screenshot to ensure zero false positives
        left = config.BAR_LEFT
        right = config.BAR_RIGHT
        gv = GameVision()

        for y in [200, 300, 400, 500, 600, 700]:
            water_slice = self.img_rgb[y:y+46, left:right]
            res = detect_astraeus(water_slice)
            self.assertFalse(res["active"], f"Water slice at y={y} must not be reported as active")
            self.assertFalse(res["bar_found"], f"Water slice at y={y} must not report a bar")
            self.assertFalse(res["fish_found"], f"Water slice at y={y} must not report a fish marker")

            res_gv = gv.detect_bar_and_fish(water_slice, special_rod="Astraeus Serenade")
            self.assertFalse(res_gv["active"], f"GameVision on water slice at y={y} must not be active")
            self.assertFalse(res_gv["bar_found"])
            self.assertFalse(res_gv["fish_found"])

    def test_real_screenshot_obscuration_robustness(self):
        top = config.BAR_TOP - getattr(config, 'BAR_TOP_EXTRA', 18)
        bottom = config.BAR_BOTTOM
        left = config.BAR_LEFT
        right = config.BAR_RIGHT
        crop = self.img_rgb[top:bottom, left:right].copy()

        # Cover right arrow with water/noise to simulate water splashes
        crop[:, 640:680] = crop[:, 540:580]
        res = detect_astraeus(crop)
        # Minigame remains active via star core and left arrow
        self.assertTrue(res["active"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 380, delta=15)
        # Fish must not jump to the stationary left arrow (~98)
        self.assertNotAlmostEqual(res["fish_x"], 98, delta=15)

    def test_real_screenshot_empty_water_slice_inactive(self):
        water_slice = self.img_rgb[400:446, config.BAR_LEFT:config.BAR_RIGHT]
        res = detect_astraeus(water_slice)
        self.assertFalse(res["active"], "Empty water slice must not be reported as active minigame")
        self.assertFalse(res["bar_found"], "Empty water slice must not report a player bar")
        self.assertFalse(res["fish_found"], "Empty water slice must not report a fish marker")

        gv = GameVision()
        res_gv = gv.detect_bar_and_fish(water_slice, special_rod="Astraeus Serenade")
        self.assertFalse(res_gv["active"])
        self.assertFalse(res_gv["bar_found"])
        self.assertFalse(res_gv["fish_found"])

    def test_real_screenshot_controller_steering_and_reach(self):
        ctrl = ReelController()
        ctrl.update(
            bar_center=376, fish_x=380, frame_width=762,
            bar_left=254, bar_right=498, special_rod="Astraeus Serenade"
        )

        ctrl.reset()
        ctrl.is_holding = True
        # Target outside reachable left bound (fish_x < min_reach ~192)
        ctrl.update(
            bar_center=254, fish_x=50, frame_width=762,
            bar_left=254, bar_right=498, special_rod="Astraeus Serenade"
        )
        self.assertFalse(ctrl.is_holding, "Controller must release when fish is beyond left min reach")

        ctrl.reset()
        # Target outside reachable right bound (fish_x > max_reach ~570)
        ctrl.update(
            bar_center=498, fish_x=680, frame_width=762,
            bar_left=254, bar_right=498, special_rod="Astraeus Serenade"
        )
        self.assertTrue(ctrl.is_holding, "Controller must hold when fish is beyond right max reach")


if __name__ == "__main__":
    unittest.main()

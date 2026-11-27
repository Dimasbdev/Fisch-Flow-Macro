"""
Unit test suite untuk Tryhard Rod (FischFlow)
Menguji helper vision, run finder, multi-tier scanning, PD controller, dan edge cases.
"""

import os
import sys
import unittest
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    parse_color_list,
    rod_cap,
    find_row_runs,
    merge_runs,
    try_track_px,
    try_track_at,
    try_gap_bright,
    try_fish_line_at,
    tryhard_scan,
    GameVision
)
from fischflow.core.controller import ReelController


class TestTryhardHelpers(unittest.TestCase):
    def test_parse_color_list_empty(self):
        self.assertEqual(parse_color_list(""), [])
        self.assertEqual(parse_color_list(None), [])
        self.assertEqual(parse_color_list("   "), [])

    def test_parse_color_list_various_formats(self):
        # AHK standard format
        res = parse_color_list("0x9E0406, 0x37080C")
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0], (0x9E, 0x04, 0x06))
        self.assertEqual(res[1], (0x37, 0x08, 0x0C))

        # CSS hash format and semicolon delimiters
        res2 = parse_color_list("#30070C; #1F121A")
        self.assertEqual(len(res2), 2)
        self.assertEqual(res2[0], (0x30, 0x07, 0x0C))
        self.assertEqual(res2[1], (0x1F, 0x12, 0x1A))

        # Mixed with invalid tokens
        res3 = parse_color_list("0x30070C, invalid, #1F121A")
        self.assertEqual(len(res3), 2)
        self.assertEqual(res3[0], (0x30, 0x07, 0x0C))
        self.assertEqual(res3[1], (0x1F, 0x12, 0x1A))

    def test_rod_cap(self):
        bar_rgb = (158, 4, 6)
        track_rgbs = [(31, 18, 26)]
        # Track is far: distance in R is 127 -> tol remains unchanged
        self.assertEqual(rod_cap(bar_rgb, track_rgbs, 20), 20)

        # Track is close: difference is small
        close_track = [(160, 4, 6)]
        # d = max(2, 0, 0) = 2. c = (2-1)//2 = 0
        self.assertEqual(rod_cap(bar_rgb, close_track, 20), 0)

        # No track
        self.assertEqual(rod_cap(bar_rgb, [], 20), 20)

    def test_find_row_runs(self):
        # Empty and all False
        self.assertEqual(find_row_runs(np.array([], dtype=bool)), [])
        self.assertEqual(find_row_runs(np.zeros(10, dtype=bool)), [])

        # Single run
        mask1 = np.array([0, 1, 1, 1, 0, 0], dtype=bool)
        self.assertEqual(find_row_runs(mask1, gap=0), [(1, 3)])

        # Multiple runs without gap merging
        mask2 = np.array([0, 1, 1, 0, 1, 1, 0], dtype=bool)
        self.assertEqual(find_row_runs(mask2, gap=0), [(1, 2), (4, 5)])

        # Multiple runs with gap=1 merging
        self.assertEqual(find_row_runs(mask2, gap=1), [(1, 5)])

        # Runs separated by gap=2 not merged if gap=1
        mask3 = np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=bool)
        self.assertEqual(find_row_runs(mask3, gap=1), [(1, 2), (5, 6)])
        self.assertEqual(find_row_runs(mask3, gap=2), [(1, 6)])

    def test_try_track_px(self):
        # Pixel conforming to AHK TryTrackPx:
        # R + 16 >= B and R < 70 and B < 70 and G >= 18 and (G < 40 or (G < 48 and R >= G))
        valid_px = np.array([40, 25, 30], dtype=np.uint8)
        self.assertTrue(try_track_px(valid_px))

        # Too bright R
        bright_px = np.array([100, 25, 30], dtype=np.uint8)
        self.assertFalse(try_track_px(bright_px))

        # Too low G
        low_g_px = np.array([40, 10, 30], dtype=np.uint8)
        self.assertFalse(try_track_px(low_g_px))

    def test_try_gap_bright(self):
        w = 100
        # Row with bright red pixels
        row_rgb = np.zeros((100, 3), dtype=np.uint8)
        row_rgb[10:15, 0] = 150  # bright red
        self.assertTrue(try_gap_bright(row_rgb, 10, 14, w))

        # Row with dark pixels
        row_rgb_dark = np.zeros((100, 3), dtype=np.uint8)
        row_rgb_dark[10:15, 0] = 50
        self.assertFalse(try_gap_bright(row_rgb_dark, 10, 14, w))

        # Gap too wide (> 6% of w = 6 px)
        row_rgb[20:30, 0] = 150  # length 10 > 6
        self.assertFalse(try_gap_bright(row_rgb, 20, 29, w))

    def test_merge_runs(self):
        # Empty
        self.assertEqual(merge_runs([]), [])
        # Overlapping and within gap
        runs = [(10, 15), (14, 20), (22, 25)]
        merged = merge_runs(runs, gap=1)
        self.assertEqual(merged, [(10, 25)])

        # Outside gap
        runs2 = [(10, 15), (20, 25)]
        merged2 = merge_runs(runs2, gap=1)
        self.assertEqual(merged2, [(10, 15), (20, 25)])

    def test_try_fish_line_at_boundary_float(self):
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Float c near upper boundary (e.g. 761.6) must not raise IndexError
        res = try_fish_line_at(frame, bar_offset_y=18, c=761.6, k=5, w=762, h_bar=28)
        self.assertFalse(res)
        # Negative c
        self.assertFalse(try_fish_line_at(frame, bar_offset_y=18, c=-1.5, k=5, w=762, h_bar=28))

    def test_try_track_at_float_index(self):
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Track pixel gelap (0, 0, 0) cocok dengan warna track TryTrackAt
        self.assertTrue(try_track_at(frame, bar_offset_y=18, x=50.0, w=762, h_bar=28))
        # Pixel terang bukan track
        frame[18:, 50] = [200, 200, 200]
        self.assertFalse(try_track_at(frame, bar_offset_y=18, x=50.0, w=762, h_bar=28))
        # Out of bounds
        self.assertFalse(try_track_at(frame, bar_offset_y=18, x=-2.4, w=762, h_bar=28))
        self.assertFalse(try_track_at(frame, bar_offset_y=18, x=762.0, w=762, h_bar=28))

    def test_try_gap_bright_bounds_and_types(self):
        row_rgb = np.zeros((100, 3), dtype=np.uint8)
        # Float and negative bounds
        self.assertFalse(try_gap_bright(row_rgb, -1, 5, 100))
        self.assertFalse(try_gap_bright(row_rgb, 95, 105, 100))
        self.assertFalse(try_gap_bright(row_rgb, 10.0, 14.0, 100))


class TestTryhardDetectionScenarios(unittest.TestCase):
    def setUp(self):
        # Base frame 46 rows (18 top padding + 28 bar), 762 cols
        self.W = 762
        self.H = 46
        self.frame = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        # Fill track in rows 18 to 45
        self.frame[18:, :] = [40, 25, 30]

    def test_case_a_marker_above_bright_bar(self):
        """Case A: Fish marker above the bar (offsets 3, 5, 7 px above bar)."""
        # Place bright red bar at cols 300 to 360
        self.frame[18:, 300:361] = [190, 12, 14]
        # Place marker at rows 11, 13, 15 (offsets 7, 5, 3 above row 18) at cols 325 to 333 (width 9)
        self.frame[11, 325:334] = [47, 2, 12]
        self.frame[13, 325:334] = [47, 2, 12]
        self.frame[15, 325:334] = [47, 2, 12]

        found, bL, bR, bC, fX = tryhard_scan(self.frame)
        self.assertTrue(found)
        self.assertEqual(bL, 300)
        self.assertEqual(bR, 360)
        self.assertEqual(bC, 330)
        self.assertEqual(fX, 329)

    def test_case_b_marker_above_dark_bar(self):
        """Case B: Fish is outside bar, bar is dark red (avg red <= 90)."""
        # Place dark red bar at cols 300 to 360
        self.frame[18:, 300:361] = [51, 3, 11] # TryPrm1 (Red = 51 <= 90)
        # Place fish marker far to the right at cols 450 to 458
        self.frame[11, 450:459] = [47, 2, 12]
        self.frame[13, 450:459] = [47, 2, 12]
        self.frame[15, 450:459] = [47, 2, 12]

        found, bL, bR, bC, fX = tryhard_scan(self.frame)
        self.assertTrue(found)
        self.assertEqual(bL, 300)
        self.assertEqual(bR, 360)
        self.assertEqual(fX, 454)

    def test_case_c_fallback_1_notch_inside_bright_bar(self):
        """Case C: Fish inside bright bar creating dark notch, no marker above."""
        self.frame[18:, 300:361] = [190, 12, 14]
        # Notch inside bar at cols 328 to 332
        self.frame[18:, 328:333] = [30, 10, 10]

        found, bL, bR, bC, fX = tryhard_scan(self.frame)
        self.assertTrue(found)
        self.assertEqual(bL, 300)
        self.assertEqual(bR, 360)
        self.assertAlmostEqual(fX, 330, delta=2)

    def test_case_d_fallback_2_notch_on_track(self):
        """Case D: Fish outside bar on track (0x3A0608), no marker above."""
        self.frame[18:, 300:361] = [190, 12, 14]
        # Track pixel: 0x3A0608 -> (58, 6, 8) at cols 480 to 486
        self.frame[18:, 480:487] = [58, 6, 8]

        found, bL, bR, bC, fX = tryhard_scan(self.frame)
        self.assertTrue(found)
        self.assertEqual(bL, 300)
        self.assertEqual(bR, 360)
        self.assertAlmostEqual(fX, 483, delta=2)

    def test_case_e_no_bar(self):
        """Case E: No bar present (empty water/black screen)."""
        empty_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        found, bL, bR, bC, fX = tryhard_scan(empty_frame)
        self.assertFalse(found)
        self.assertEqual(bC, -1)
        self.assertEqual(fX, -1)

    def test_case_f_extra_colors(self):
        """Case F: Custom/extra colors for bar and fish."""
        # Custom bar color: (158, 4, 6)
        self.frame[18:, 250:311] = [158, 4, 6]
        # Fish line contrast inside bar corresponding to marker at 275:283
        self.frame[18:, 277:280] = [80, 2, 3]
        # Custom fish color: (48, 7, 12) above bar
        self.frame[11, 275:283] = [48, 7, 12]
        self.frame[13, 275:283] = [48, 7, 12]
        self.frame[15, 275:283] = [48, 7, 12]

        found, bL, bR, bC, fX = tryhard_scan(
            self.frame,
            extra_bar_colors=[(158, 4, 6)],
            extra_bar_tol=20,
            extra_fish_colors=[(48, 7, 12)],
            extra_fish_tol=14
        )
        self.assertTrue(found)
        self.assertEqual(bL, 250)
        self.assertEqual(bR, 310)
        self.assertEqual(fX, 278)

    def test_case_g_partial_color_matches_merge(self):
        """Case G: Fish marker with partial matches (default + custom color) must merge."""
        self.frame[18:, 250:311] = [190, 12, 14]
        # Fish line contrast inside bar corresponding to marker at 275:278
        self.frame[18:, 276:279] = [80, 2, 3]
        # Marker: cols 275..276 default color (47, 2, 12), cols 277..278 custom color (40, 10, 20)
        self.frame[11, 275:277] = [47, 2, 12]
        self.frame[11, 277:279] = [40, 10, 20]
        self.frame[13, 275:277] = [47, 2, 12]
        self.frame[13, 277:279] = [40, 10, 20]
        self.frame[15, 275:277] = [47, 2, 12]
        self.frame[15, 277:279] = [40, 10, 20]

        found, bL, bR, bC, fX = tryhard_scan(
            self.frame,
            extra_fish_colors=[(40, 10, 20)],
            extra_fish_tol=14
        )
        self.assertTrue(found)
        self.assertAlmostEqual(fX, 277, delta=2)

    def test_invalid_and_empty_frames(self):
        """Frame None, dimensi salah, atau dimensi kecil return False."""
        self.assertEqual(tryhard_scan(None), (False, -1, -1, -1, -1))
        self.assertEqual(tryhard_scan(np.zeros((10, 10), dtype=np.uint8)), (False, -1, -1, -1, -1))
        self.assertEqual(tryhard_scan(np.zeros((5, 100, 3), dtype=np.uint8)), (False, -1, -1, -1, -1))
        self.assertEqual(tryhard_scan(np.zeros((30, 20, 3), dtype=np.uint8)), (False, -1, -1, -1, -1))


class TestGameVisionIntegration(unittest.TestCase):
    def test_standard_rod_backward_compatibility(self):
        vision = GameVision()
        # 1. 46px frame with standard white bar at cols 200..300 and dark fish line at col 250
        frame_46 = np.zeros((46, 762, 3), dtype=np.uint8)
        frame_46[18:, 200:301] = [241, 241, 241] # COLOR_BAR
        frame_46[18:, 249:252] = [67, 75, 91]     # COLOR_FISH

        info_std = vision.detect_bar_and_fish(frame_46, special_rod="None")
        self.assertTrue(info_std["active"])
        self.assertTrue(info_std["bar_found"])
        self.assertEqual(info_std["bar_left"], 200)
        self.assertEqual(info_std["bar_right"], 300)
        self.assertTrue(info_std["fish_found"])
        self.assertEqual(info_std["fish_x"], 250)

        # 2. 28px frame (legacy/raw bar without top padding)
        frame_28 = np.zeros((28, 762, 3), dtype=np.uint8)
        frame_28[:, 200:301] = [241, 241, 241]
        frame_28[:, 249:252] = [67, 75, 91]

        info_std2 = vision.detect_bar_and_fish(frame_28, special_rod="None")
        self.assertTrue(info_std2["active"])
        self.assertTrue(info_std2["bar_found"])
        self.assertEqual(info_std2["bar_left"], 200)

    def test_tryhard_rod_selection(self):
        vision = GameVision()
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:, :] = [40, 25, 30]
        frame[18:, 300:361] = [190, 12, 14]
        frame[11, 325:334] = [47, 2, 12]
        frame[13, 325:334] = [47, 2, 12]
        frame[15, 325:334] = [47, 2, 12]

        info = vision.detect_bar_and_fish(frame, special_rod="Tryhard Rod")
        self.assertTrue(info["active"])
        self.assertTrue(info["bar_found"])
        self.assertEqual(info["bar_left"], 300)
        self.assertEqual(info["bar_right"], 360)
        self.assertTrue(info["fish_found"])
        self.assertEqual(info["fish_x"], 329)
        self.assertEqual(info["special_rod"], "Tryhard Rod")

    def test_controller_stopping_multiplier(self):
        controller = ReelController()
        # Verify default stopping multiplier
        self.assertEqual(config.STOPPING_DISTANCE_MULTIPLIER, 3.0)
        # Verify Tryhard stopping multiplier exists
        self.assertTrue(hasattr(config, 'TRYHARD_STOPPING_DISTANCE_MULTIPLIER'))

    def test_continuity_with_last_fish_x(self):
        """Mengecek apakah kandidat yang lebih dekat dengan last_fish_x diprioritaskan saat ada 2 marker."""
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:, :] = [40, 25, 30]
        frame[18:, 300:361] = [190, 12, 14]
        # Marker 1 di col 200 (width 8)
        frame[11, 200:208] = [47, 2, 12]
        frame[13, 200:208] = [47, 2, 12]
        frame[15, 200:208] = [47, 2, 12]
        # Marker 2 di col 500 (width 8)
        frame[11, 500:508] = [47, 2, 12]
        frame[13, 500:508] = [47, 2, 12]
        frame[15, 500:508] = [47, 2, 12]

        # Jika last_fish_x = 490 -> pilih marker 2 (~503)
        found1, _, _, _, fx1 = tryhard_scan(frame, last_fish_x=490)
        self.assertTrue(found1)
        self.assertAlmostEqual(fx1, 503, delta=2)

        # Jika last_fish_x = 210 -> pilih marker 1 (~203)
        found2, _, _, _, fx2 = tryhard_scan(frame, last_fish_x=210)
        self.assertTrue(found2)
        self.assertAlmostEqual(fx2, 203, delta=2)

    def test_edge_case_small_frame(self):
        """Frame terlalu kecil (< 40 lebar atau < 6 tinggi) harus gracefully return False."""
        tiny_frame = np.zeros((5, 30, 3), dtype=np.uint8)
        found, bL, bR, bC, fX = tryhard_scan(tiny_frame)
        self.assertFalse(found)
        self.assertEqual(fX, -1)

    def test_try_fish_line_at(self):
        """Menguji TryFishLineAt: mendeteksi perbedaan kontras di titik c terhadap tetangga."""
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Background warna gelap (30, 30, 30)
        frame[18:, :] = [30, 30, 30]
        # Titik kontras di c = 350 (warna terang: 100, 100, 100)
        frame[18:, 350] = [100, 100, 100]

        # Validasi dengan k = 5
        self.assertTrue(try_fish_line_at(frame, bar_offset_y=18, c=350, k=5, w=762, h_bar=28))
        # Titik rata tanpa kontras di c = 100
        self.assertFalse(try_fish_line_at(frame, bar_offset_y=18, c=100, k=5, w=762, h_bar=28))

    def test_dark_bar_edge_adjustment(self):
        """Memverifikasi penyesuaian tepi bar saat marker ikan berada di dekat tepi bar gelap."""
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:, :] = [40, 25, 30]
        # Bar gelap red = 51 di 300..360
        frame[18:, 300:361] = [51, 3, 11]
        # Marker ikan tepat di tepi kiri: col 301
        frame[11, 298:304] = [47, 2, 12]
        frame[13, 298:304] = [47, 2, 12]
        frame[15, 298:304] = [47, 2, 12]

        found, bL, bR, bC, fX = tryhard_scan(frame)
        self.assertTrue(found)
        # Tepi kiri harus ditarik ke kanan sedikit (bL > 300)
        self.assertGreaterEqual(bL, 300)

    def test_controller_min_max_reach(self):
        """Controller harus melepaskan klik jika ikan di luar MinReach (kiri) dan menahan jika di MaxReach (kanan)."""
        ctrl = ReelController()
        # Bar width 60, bar_center 100, bar_left 70, bar_right 130 -> half_w = 30.5
        # frame_width = 762
        # MinReach = 30.5, MaxReach = 731.5

        # Fish at x = 10 (less than min_reach 30.5) -> must release
        ctrl.hold()
        self.assertTrue(ctrl.is_holding)
        ctrl.update(bar_center=100, fish_x=10, frame_width=762, bar_left=70, bar_right=130)
        self.assertFalse(ctrl.is_holding)

        # Fish at x = 750 (greater than max_reach 731.5) -> must hold
        ctrl.release()
        self.assertFalse(ctrl.is_holding)
        ctrl.update(bar_center=100, fish_x=750, frame_width=762, bar_left=70, bar_right=130)
        self.assertTrue(ctrl.is_holding)

    def test_controller_tryhard_parameter_override(self):
        """Controller update dengan special_rod='Tryhard Rod' menggunakan multiplier Tryhard."""
        ctrl = ReelController()
        config.TRYHARD_STOPPING_DISTANCE_MULTIPLIER = 4.5
        ctrl.reset()
        # Bar di kanan target -> release (is_holding=False)
        ctrl.update(bar_center=350, fish_x=300, frame_width=762, special_rod="Tryhard Rod")
        self.assertFalse(ctrl.is_holding)

        # Bar di kiri target -> hold (is_holding=True)
        ctrl.update(bar_center=250, fish_x=300, frame_width=762, special_rod="Tryhard Rod")
        self.assertTrue(ctrl.is_holding)

    def test_outer_crimson_pill_over_sand_track(self):
        """Fallback 3 mendeteksi pil ikan crimson gelap [72,14,14] di atas track pasir [74,57,57]."""
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[18:46, :] = [74, 57, 57]
        frame[18:46, 170:263] = [165, 10, 12]
        # Pil ikan di x=378..384 dengan border kapsul gelap [38,30,30]
        frame[18:46, 376:378] = [38, 30, 30]
        frame[18:46, 378:385] = [72, 14, 14]
        frame[18:46, 385:387] = [38, 30, 30]

        gv = GameVision()
        info = gv.detect_bar_and_fish(frame, special_rod="Tryhard Rod")
        self.assertTrue(info["bar_found"])
        self.assertTrue(info["fish_found"])
        self.assertAlmostEqual(info["fish_x"], 381, delta=2)

    def test_white_pill_inside_bright_bar(self):
        """Fallback 1b mendeteksi pil ikan putih [255,255,255] di tengah bar merah terang tanpa tertipu panah tepi."""
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[18:46, :] = [74, 57, 57]
        frame[18:46, 334:427] = [175, 14, 14]
        # Panah tepi di ~10%
        frame[24:40, 342:346] = [200, 155, 155]
        # Pil ikan putih di tengah bar (376..383)
        frame[18:46, 376:384] = [255, 255, 255]

        found, bL, bR, bC, fX = tryhard_scan(frame, bar_offset_y=18, bar_height=28)
        self.assertTrue(found)
        self.assertAlmostEqual(fX, 380, delta=2)

    def test_edge_crimson_pill_not_swallowed_by_bar(self):
        """Pil ikan crimson dekat tepi bar dengan border gelap tidak ikut tergabung menjadi lebar bar."""
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, :] = [44, 30, 36]
        frame[18:46, 138:231] = [65, 14, 17]
        frame[18:46, 231:233] = [45, 32, 38]
        frame[18:46, 233:235] = [24, 17, 20]
        frame[18:46, 235:242] = [54, 8, 10]
        frame[18:46, 242:244] = [25, 18, 21]

        found, bL, bR, bC, fX = tryhard_scan(frame, bar_offset_y=18, bar_height=28)
        self.assertTrue(found)
        self.assertLessEqual(bR, 231)
        self.assertAlmostEqual(fX, 238, delta=2)

    def test_90px_sliding_in_detected_and_thin_progress_rejected(self):
        """Crop 90px menangkap bar Tryhard saat sliding-in di y=56..84 tetapi menolak progress bar tipis 5px."""
        gv = GameVision()
        # 1. Sliding-in bar setinggi 26px di band bawah
        f_slide = np.zeros((90, 762, 3), dtype=np.uint8)
        f_slide[56:82, :] = [44, 30, 36]
        f_slide[56:82, 330:425] = [170, 12, 14]
        info_slide = gv.detect_bar_and_fish(f_slide, special_rod="Tryhard Rod")
        self.assertTrue(info_slide["bar_found"])

        # 2. Progress bar tipis 5px pasca-tangkap harus ditolak
        gv.reset()
        f_prog = np.zeros((90, 762, 3), dtype=np.uint8)
        f_prog[:, :] = [120, 130, 140]
        f_prog[75:80, 190:570] = [210, 10, 10]
        info_prog = gv.detect_bar_and_fish(f_prog, special_rod="Tryhard Rod")
        self.assertFalse(info_prog["bar_found"])


if __name__ == "__main__":
    unittest.main()

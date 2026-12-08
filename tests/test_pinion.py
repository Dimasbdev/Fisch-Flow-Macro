"""
Unit test suite untuk Pinions Aria (FischFlow)
Menguji helper vision, progress reading, marker scanning, NoteScanner, PinionPlanner,
controller steady-target, dan integrasi GameVision.
"""

import os
import sys
import time
import unittest
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    parse_color_list,
    note_hold_zone,
    read_pinion_progress,
    pin_marker_x,
    pinion_scan,
    NoteScanner,
    PinionPlanner,
    detect_pinions,
    GameVision
)
from fischflow.vision.pinion import _detect_pinion_bar
from fischflow.core.controller import ReelController


class TestPinionConfig(unittest.TestCase):
    def test_default_config_values(self):
        self.assertEqual(config.NOTE_COLOR, "0xB2CFFF")
        self.assertEqual(config.NOTE_COLOR_TOLERANCE, 15)
        self.assertEqual(config.NOTE_BIAS, 100)
        self.assertEqual(config.NOTE_REGION_HEIGHT, 1000)
        self.assertEqual(config.NOTE_HANDOFF, 50)

    def test_bounding_boxes(self):
        self.assertIn("left", config.MONITOR_BAR_PINION)
        self.assertIn("top", config.MONITOR_BAR_PINION)
        self.assertIn("width", config.MONITOR_BAR_PINION)
        self.assertIn("height", config.MONITOR_BAR_PINION)
        self.assertGreater(config.MONITOR_BAR_PINION["height"], config.MONITOR_BAR["height"])

        self.assertIn("left", config.MONITOR_NOTE_REGION)
        self.assertIn("top", config.MONITOR_NOTE_REGION)
        self.assertGreater(config.MONITOR_NOTE_REGION["width"], 100)
        self.assertGreater(config.MONITOR_NOTE_REGION["height"], 100)

    def test_dynamic_note_region_update(self):
        # Update dengan tinggi kustom 500 px (mode fallback custom height)
        mon = config.update_note_region(500)
        self.assertEqual(mon["height"], 500)
        self.assertEqual(mon["top"], config.BAR_TOP - 500)

        # Kembalikan ke default Pinions Aria Shake Search Area (NoteIndep=True)
        mon_default = config.update_note_region(1000)
        expected_top = int(round(config.SCREEN_HEIGHT * (config.NOTE_SEARCH_AREA_TOP_PCT / 100.0)))
        expected_height = config.BAR_TOP - expected_top
        self.assertEqual(mon_default["top"], expected_top)
        self.assertEqual(mon_default["height"], expected_height)


class TestNoteHoldZone(unittest.TestCase):
    def test_hold_zone_calculation(self):
        # Sesuai formula AHK: z = w * 0.20, minimum 10
        self.assertEqual(note_hold_zone(100), 20.0)
        self.assertEqual(note_hold_zone(200), 40.0)
        self.assertEqual(note_hold_zone(20), 10.0)   # clamped to 10
        self.assertEqual(note_hold_zone(0), 10.0)    # clamped to 10


class TestPinionProgress(unittest.TestCase):
    def setUp(self):
        self.w = 762
        self.h = 120
        self.bar_offset_y = 18
        self.window_h = 1080
        # Di 1080p: BAR_TOP = round(1080 / 1.1871) = 910
        # PnProgRow = round(1080 * 0.9111) - 910 = 984 - 910 = 74
        # Target row in frame = 18 + 74 = 92
        self.target_row = 92

    def test_invalid_and_empty_frames(self):
        self.assertEqual(read_pinion_progress(None), -1.0)
        self.assertEqual(read_pinion_progress(np.zeros((10, 10, 3), dtype=np.uint8)), -1.0)
        # All black frame
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.assertEqual(read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h), -1.0)

    def test_half_progress_50_percent(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Sisi kiri (100..300) putih completed (0xDEE4FA: R 222, G 228, B 250)
        # Sisi kanan (300..500) ungu tersisa (0x998FE4: R 153, G 143, B 228)
        frame[self.target_row - 4:self.target_row + 5, 100:300] = [222, 228, 250]
        frame[self.target_row - 4:self.target_row + 5, 300:500] = [153, 143, 228]

        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(prog, 0.50, delta=0.02)

    def test_zero_progress(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Hanya ungu tersisa dari 100..500 (400px > 15% width)
        frame[self.target_row - 4:self.target_row + 5, 100:500] = [153, 143, 228]

        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(prog, 0.0, delta=0.01)

    def test_full_progress(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Hanya putih completed dari 100..500
        frame[self.target_row - 4:self.target_row + 5, 100:500] = [222, 228, 250]

        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(prog, 1.0, delta=0.01)

    def test_too_small_span_rejected(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Hanya 20px (kurang dari 15% dari 762 = ~114px)
        frame[self.target_row - 4:self.target_row + 5, 100:120] = [222, 228, 250]
        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertEqual(prog, -1.0)

    def test_progress_robust_against_stray_specks(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Speckle putih liar di x=20..22 (3px noise)
        frame[self.target_row - 4:self.target_row + 5, 20:23] = [222, 228, 250]
        # Progress bar nyata di x=150..550 (200px putih, 200px ungu)
        frame[self.target_row - 4:self.target_row + 5, 150:350] = [222, 228, 250]
        frame[self.target_row - 4:self.target_row + 5, 350:550] = [153, 143, 228]

        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(prog, 0.50, delta=0.02)

    def test_zero_progress_with_stray_speck(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Speckle putih liar di x=20..23
        frame[self.target_row - 4:self.target_row + 5, 20:23] = [222, 228, 250]
        # Progress bar 0% di x=150..550 (400px ungu murni)
        frame[self.target_row - 4:self.target_row + 5, 150:550] = [153, 143, 228]

        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(prog, 0.0, delta=0.01)

    def test_ignores_bottom_white_outline_border_when_interior_is_purple(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[self.target_row - 4:self.target_row + 3, 180:540] = [153, 143, 228]
        # Garis outline putih tipis di baris +4 bawah tidak boleh memicu pembacaan 100%
        frame[self.target_row + 4:self.target_row + 5, 180:540] = [245, 245, 245]
        prog = read_pinion_progress(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(prog, 0.0, delta=0.02)


class TestPinMarkerAndScan(unittest.TestCase):
    def setUp(self):
        self.w = 762
        self.h = 120
        self.window_h = 1080
        self.bar_offset_y = 18

    def test_pin_marker_magenta(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # PinRowsM[1] = round(1080 * 0.030) = 32
        # row = 18 + 32 = 50
        # Magenta 0xC580FC: R 197, G 128, B 252
        frame[50, 200:210] = [197, 128, 252]

        cx = pin_marker_x(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(cx, 204.5, delta=0.5)

    def test_pin_marker_cyan(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # PinRowsC[1] = -round(1080 * 0.009) = -10
        # row = 18 - 10 = 8
        # Cyan 0x5AF7F9: R 90, G 247, B 249
        frame[8, 350:360] = [90, 247, 249]

        cx = pin_marker_x(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertAlmostEqual(cx, 354.5, delta=0.5)

    def test_pin_marker_not_found(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        cx = pin_marker_x(frame, bar_offset_y=self.bar_offset_y, window_height=self.window_h)
        self.assertEqual(cx, -1)

    def test_pinion_scan(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        center_row = self.bar_offset_y + 14  # row 32
        # Fish run: R 67, G 75, B 91, width 8 (150..157)
        frame[center_row, 150:158] = [67, 75, 91]
        # Note run: R 178, G 207, B 255, width 4 (400..403)
        frame[center_row, 400:404] = [178, 207, 255]

        fish_x, note_x = pinion_scan(frame, bar_offset_y=self.bar_offset_y, bar_height=28)
        self.assertAlmostEqual(fish_x, 153.5, delta=0.5)
        self.assertAlmostEqual(note_x, 401.5, delta=0.5)


class TestNoteScanner(unittest.TestCase):
    def setUp(self):
        self.scanner = NoteScanner()
        self.w = 800
        self.h = 600
        self.note_colors = [(178, 207, 255)]  # 0xB2CFFF
        self.note_tol = 15

    def test_scan_all_single_note(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Gambar satu note pada y = 570..590, x = 300..320 (width 21)
        frame[570:590, 300:321] = [178, 207, 255]

        n = self.scanner.scan_all(frame, self.note_colors, self.note_tol)
        self.assertEqual(n, 1)
        cx, y = self.scanner.note_all[0]
        self.assertAlmostEqual(cx, 310.0, delta=2.0)
        self.assertEqual(y, 587)

    def test_scan_all_two_notes_ordering(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Note 1 (lebih bawah, lebih dekat mendarat): y = 570..590, x = 200..220
        frame[570:590, 200:221] = [178, 207, 255]
        # Note 2 (lebih atas): y = 430..450, x = 450..470
        frame[430:450, 450:471] = [178, 207, 255]

        n = self.scanner.scan_all(frame, self.note_colors, self.note_tol)
        self.assertEqual(n, 2)
        # Note pertama yang dipindai adalah yang terendah (y lebih besar)
        self.assertAlmostEqual(self.scanner.note_all[0][0], 210.0, delta=2.0)
        self.assertEqual(self.scanner.note_all[0][1], 587)
        self.assertAlmostEqual(self.scanner.note_all[1][0], 460.0, delta=2.0)

    def test_scan_lock_and_smoothing(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[570:590, 300:321] = [178, 207, 255]

        # Scan pertama: initial lock
        lock_x = self.scanner.scan(frame, note_origin_x=0, bar_left=0, bar_right=800,
                                   note_colors=self.note_colors, note_tol=self.note_tol)
        self.assertAlmostEqual(lock_x, 310.0, delta=2.0)
        self.assertEqual(self.scanner.note_lock_n, 1)

        # Scan kedua dengan note sedikit bergeser: smoothing diterapkan
        frame2 = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame2[570:590, 310:331] = [178, 207, 255]  # target 320
        lock_x2 = self.scanner.scan(frame2, note_origin_x=0, bar_left=0, bar_right=800,
                                    note_colors=self.note_colors, note_tol=self.note_tol)
        # note_lock_x += (new_x - note_lock_x) / 2
        self.assertGreater(lock_x2, lock_x)
        self.assertLess(lock_x2, 320.0)
        self.assertEqual(self.scanner.note_lock_n, 2)

    def test_resonance_handoff(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Note 1 sangat dekat dengan bagian bawah (y = 587 > 600 - 13 - 50 = 537)
        frame[570:590, 200:221] = [178, 207, 255]
        # Note 2 di atasnya (y = 443)
        frame[430:450, 500:521] = [178, 207, 255]

        # Dengan handoff 50, note pertama sudah di bawah ambang -> handoff ke note 2
        lock_x = self.scanner.scan(frame, note_origin_x=0, bar_left=0, bar_right=800,
                                   note_colors=self.note_colors, note_tol=self.note_tol,
                                   note_handoff=50)
        # Harus mengunci note 2 (x ~ 510)
        self.assertAlmostEqual(lock_x, 510.0, delta=3.0)

    def test_miss_grace_period_and_reset(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[570:590, 300:321] = [178, 207, 255]
        t0 = 1000.0
        self.scanner.scan(frame, note_origin_x=0, bar_left=0, bar_right=800,
                          note_colors=self.note_colors, note_tol=self.note_tol, now=t0)
        self.assertGreater(self.scanner.note_lock_x, 0)

        # Frame kosong pertama pada t0 + 0.10: miss_at dicatat di t0 + 0.10
        empty_frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.scanner.scan(empty_frame, note_origin_x=0, bar_left=0, bar_right=800,
                          note_colors=self.note_colors, note_tol=self.note_tol, now=t0 + 0.10)
        # Masih dalam 260ms (200ms setelah miss): pertahankan lock
        lock_held = self.scanner.scan(empty_frame, note_origin_x=0, bar_left=0, bar_right=800,
                                      note_colors=self.note_colors, note_tol=self.note_tol, now=t0 + 0.30)
        self.assertAlmostEqual(lock_held, 310.0, delta=2.0)

        # Setelah 300ms dari waktu miss (> 260ms, yaitu t0 + 0.40): lock dilepas
        lock_lost = self.scanner.scan(empty_frame, note_origin_x=0, bar_left=0, bar_right=800,
                                      note_colors=self.note_colors, note_tol=self.note_tol, now=t0 + 0.40)
        self.assertEqual(lock_lost, -1.0)

    def test_scan_when_not_fresh_uses_cache(self):
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Dua note: Note 1 di 300, Note 2 di 500
        frame[570:590, 300:321] = [178, 207, 255]
        frame[430:450, 500:521] = [178, 207, 255]

        # Scan awal fresh dengan note_handoff=0 agar tidak handoff dini
        lock_x = self.scanner.scan(frame, note_origin_x=0, bar_left=0, bar_right=800,
                                   note_colors=self.note_colors, note_tol=self.note_tol,
                                   note_handoff=0, note_fresh=True)
        self.assertAlmostEqual(lock_x, 310.0, delta=2.0)
        self.assertAlmostEqual(self.scanner.note_next_x, 510.0, delta=2.0)

        # Scan berikutnya throttled (note_fresh=False) dengan frame kosong/rusak sekalipun
        corrupt_frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        lock_cached = self.scanner.scan(corrupt_frame, note_origin_x=0, bar_left=0, bar_right=800,
                                        note_colors=self.note_colors, note_tol=self.note_tol,
                                        note_handoff=0, note_fresh=False)
        self.assertEqual(lock_cached, lock_x)
        # Menjaga note_next_x tetap aktif
        self.assertAlmostEqual(self.scanner.note_next_x, 510.0, delta=2.0)


class TestPinionPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = PinionPlanner(window_width=1920, window_height=1080, perfect_catch=False)
        self.run_width = 120
        self.bar_center = 400
        self.fish_x = 400

    def test_perfect_catch_shifts_bar_without_dropping_fish(self):
        pc_planner = PinionPlanner(window_width=1920, window_height=1080, perfect_catch=True)
        pc_planner.set_progress(0.60)
        now = 100.0
        # Bar=240px (half_w=120, fish_pad=91.2 -> safe_shift=28.8, reach_with_fish=134.8)
        # Fish=400, Note=530 (jarak 130 <= 134.8): bar bergeser ke 428.8 agar note (530 < 428.8+120=548.8) tertangkap
        # DAN ikan (400 >= 428.8-120=308.8, cushion 91.2px!) tetap aman di dalam bar!
        tgt, _ = pc_planner.plan(
            fish_x=400.0,
            note_x=530.0,
            bar_center=400.0,
            run_width=240,
            note_lock_y=250.0,
            note_h=770.0,
            note_bias=100,
            now=now,
        )
        self.assertAlmostEqual(tgt, 428.8, delta=2.0)
        self.assertTrue(pc_planner.pn_why.startswith("go"))

        # Note terlalu jauh (Fish=150, Note=680): tetap mengunci ikan agar Perfect Catch terjaga
        pc_planner_far = PinionPlanner(window_width=1920, window_height=1080, perfect_catch=True)
        pc_planner_far.set_progress(0.60)
        tgt_far, is_note_far = pc_planner_far.plan(
            fish_x=150.0,
            note_x=680.0,
            bar_center=150.0,
            run_width=240,
            note_lock_y=250.0,
            note_h=770.0,
            note_bias=100,
            now=now + 1.0,
        )
        self.assertEqual(tgt_far, 150.0)
        self.assertFalse(is_note_far)
        self.assertEqual(pc_planner_far.pn_why, "skip: keep perfect")

    def test_no_note_tracks_fish(self):
        target, is_note = self.planner.plan(
            fish_x=self.fish_x,
            note_x=-1.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_bias=100
        )
        self.assertEqual(target, self.fish_x)
        self.assertFalse(is_note)
        self.assertEqual(self.planner.pn_why, "no note")

    def test_zero_bias_ignores_notes(self):
        target, is_note = self.planner.plan(
            fish_x=self.fish_x,
            note_x=600.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_bias=0  # ignore notes
        )
        self.assertEqual(target, self.fish_x)
        self.assertFalse(is_note)
        self.assertEqual(self.planner.pn_why, "no note")

    def test_skip_too_far(self):
        now = 100.0
        # Note berjarak 800px (1200 - 400) dan tti rendah
        target, is_note = self.planner.plan(
            fish_x=self.fish_x,
            note_x=1200.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_lock_y=300.0,
            note_h=640.0,
            note_bias=100,
            now=now
        )
        self.assertEqual(target, self.fish_x)
        self.assertFalse(is_note)
        self.assertEqual(self.planner.pn_why, "skip: too far")

    def test_skip_low_progress(self):
        now = 100.0
        self.planner.set_progress(0.10)  # low catch progress 10%
        # Step 1: simpan posisi prev
        self.planner.plan(self.fish_x, 600.0, self.bar_center, self.run_width,
                          note_lock_y=200.0, note_h=640.0, note_bias=100, now=now)
        # Step 2: evaluasi keputusan
        target, is_note = self.planner.plan(
            fish_x=self.fish_x,
            note_x=600.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_lock_y=350.0,
            note_h=640.0,
            note_bias=100,
            now=now + 0.05
        )
        # Bar menolak meninggalkan ikan karena progress terlalu rendah
        self.assertEqual(target, self.fish_x)
        self.assertFalse(is_note)
        self.assertTrue(self.planner.pn_why.startswith("skip: progress"))

    def test_go_when_progress_sufficient(self):
        now = 100.0
        self.planner.set_progress(0.85)  # high progress 85%
        target, is_note = self.planner.plan(
            fish_x=self.fish_x,
            note_x=480.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_lock_y=250.0,
            note_h=640.0,
            note_bias=100,
            now=now
        )
        # Harusnya memutuskan pergi mengambil note
        self.assertEqual(target, 480.0)
        self.assertTrue(self.planner.pn_why.startswith("go"))
        self.assertEqual(self.planner.pn_state, 1)

        # Call berikutnya saat dalam state 1: status "hold"
        target_hold, is_note_hold = self.planner.plan(
            fish_x=self.fish_x,
            note_x=480.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_lock_y=380.0,
            note_h=640.0,
            note_bias=100,
            now=now + 0.05
        )
        self.assertEqual(target_hold, 480.0)
        self.assertEqual(self.planner.pn_why, "hold")

    def test_resonance_activation_by_glue(self):
        now = 100.0
        # Ikan terkunci di tengah bar
        self.planner.plan(400.0, -1.0, 400.0, self.run_width, now=now)
        # Bar menyapu > 8% lebar layar (1920 * 0.08 = 153.6px) selama >= 0.30s
        self.planner.plan(600.0, -1.0, 600.0, self.run_width, now=now + 0.35)

        self.assertEqual(self.planner.pn_res, 1)

    def test_resonance_activation_by_two_notes(self):
        now = 100.0
        # Dua note jatuh bersamaan selama 3 frame beruntun saat ikan di bar
        two_notes = [(200.0, 300.0), (500.0, 200.0)]
        for i in range(3):
            self.planner.plan(400.0, -1.0, 400.0, self.run_width,
                              note_all=two_notes, now=now + (i * 0.05))

        self.assertEqual(self.planner.pn_res, 1)

    def test_resonance_behavior_aggressive_catching(self):
        self.planner.pn_res = 1  # in resonance
        now = 100.0
        target, is_note = self.planner.plan(
            fish_x=self.fish_x,
            note_x=550.0,
            bar_center=self.bar_center,
            run_width=self.run_width,
            note_lock_y=300.0,
            note_h=640.0,
            now=now
        )
        # Di mode resonance, langsung mengejar note
        self.assertEqual(target, 550.0)
        self.assertTrue(is_note)
        self.assertEqual(self.planner.pn_why, "resonance: note")

    def test_resonance_exit_when_fish_lost(self):
        self.planner.pn_res = 1
        now = 100.0
        # Ikan menjauh (> 6% window width = > 115px)
        self.planner.plan(fish_x=650.0, note_x=-1.0, bar_center=400.0, run_width=self.run_width, now=now)
        self.planner.plan(fish_x=650.0, note_x=-1.0, bar_center=400.0, run_width=self.run_width, now=now + 0.30)

        # Keluar dari resonance
        self.assertEqual(self.planner.pn_res, 0)

    def test_fall_velocity_estimation_across_ticks(self):
        # Menguji estimasi kecepatan jatuh (PnFall) pada frekuensi tinggi
        # Note jatuh dari y=50 ke bawah pada kecepatan ~600 px/detik
        t = 100.0
        y = 50.0
        # Call awal
        self.planner.plan(fish_x=400.0, note_x=400.0, bar_center=400.0, run_width=self.run_width,
                          note_fresh=True, note_lock_y=y, note_h=1000.0, now=t)

        # 20 tick loop minigame @ 5ms (total 100ms)
        for i in range(20):
            t += 0.005
            y += 3.0  # 3px per 5ms = 600 px/s
            self.planner.plan(fish_x=400.0, note_x=400.0, bar_center=400.0, run_width=self.run_width,
                              note_fresh=True, note_lock_y=y, note_h=1000.0, now=t)

        self.assertGreaterEqual(self.planner.pn_fall_n, 3)
        self.assertGreater(self.planner.pn_fall, 0)
        self.assertAlmostEqual(self.planner.pn_fall, 600.0, delta=50.0)

    def test_tti_counts_down_between_fresh_frames(self):
        t0 = 100.0
        y0 = 200.0
        # Call fresh
        self.planner.plan(fish_x=400.0, note_x=400.0, bar_center=400.0, run_width=self.run_width,
                          note_fresh=True, note_lock_y=y0, note_h=1000.0, now=t0)
        v = self.planner.window_height * 0.60
        tti_initial = (1000.0 - y0) / v

        # 40ms kemudian tanpa fresh frame (menggunakan cached frame)
        t1 = t0 + 0.040
        self.planner.plan(fish_x=400.0, note_x=400.0, bar_center=400.0, run_width=self.run_width,
                          note_fresh=False, note_lock_y=y0, note_h=1000.0, now=t1)
        # PrevT tidak boleh ter-reset ke t1, sehingga tti harus berkurang ~0.040s
        self.assertAlmostEqual(t1 - self.planner.pn_prev_t, 0.040, delta=0.005)


class TestReelControllerWithPinion(unittest.TestCase):
    def setUp(self):
        self.ctrl = ReelController()

    def test_is_note_steady_target_dampening(self):
        # Bar at 400, note at 405 (within note hold zone ~24px)
        self.ctrl.prev_bar_x = 400.0
        self.ctrl.prev_fish_x = 405.0
        self.ctrl.prev_time = time.perf_counter() - 0.01

        # Calling update with is_note=True inside hold zone
        self.ctrl.update(400.0, 405.0, frame_width=762, bar_left=340, bar_right=460,
                         special_rod="Pinions Aria", is_note=True)
        # Because error is negative (bar < target) and within hold zone, should hold to reach target
        self.assertTrue(self.ctrl.is_holding)

    def test_is_note_zeroes_fish_velocity(self):
        # Saat is_note=True, fish_vel direset ke 0 (SteadyTarget)
        self.ctrl.prev_bar_x = 400.0
        self.ctrl.prev_fish_x = 400.0
        self.ctrl.fish_vel = 120.0
        self.ctrl.prev_time = time.perf_counter() - 0.05

        self.ctrl.update(400.0, 450.0, frame_width=762, bar_left=340, bar_right=460,
                         special_rod="Pinions Aria", is_note=True)
        self.assertEqual(self.ctrl.fish_vel, 0.0)

    def test_is_note_stopping_distance_multiplier(self):
        # Menguji pengereman SteadyTarget (stopping distance 1.6x)
        # Bar bergerak cepat ke kanan (bar_vel > 0)
        self.ctrl.prev_bar_x = 350.0
        self.ctrl.prev_fish_x = 420.0
        self.ctrl.prev_time = time.perf_counter() - 0.05

        # Tanpa is_note: bar_center=400, target=420 (pos_error = -20)
        self.ctrl.update(400.0, 420.0, frame_width=762, bar_left=340, bar_right=460,
                         special_rod="Pinions Aria", is_note=False)
        was_holding_normal = self.ctrl.is_holding

        # Dengan is_note: stop_dist 1.6x lebih besar sehingga bar mengerem lebih awal (release)
        self.ctrl.prev_bar_x = 350.0
        self.ctrl.prev_fish_x = 420.0
        self.ctrl.prev_time = time.perf_counter() - 0.05
        self.ctrl.update(400.0, 420.0, frame_width=762, bar_left=340, bar_right=460,
                         special_rod="Pinions Aria", is_note=True)
        # Dengan 1.6x stopping distance, bar harus release untuk mencegah overshoot
        self.assertFalse(self.ctrl.is_holding)


class TestGameVisionDetectPinions(unittest.TestCase):
    def setUp(self):
        self.w = 762
        self.h = 120
        self.note_w = 800
        self.note_h = 600

    def test_detect_pinions_full_pipeline(self):
        # Synthesize bar frame with white bar and fish
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        bar_offset = 18
        # Bar from 200..320
        frame[bar_offset:bar_offset + 28, 200:320] = [241, 241, 241]
        # Fish in middle of bar
        frame[bar_offset:bar_offset + 28, 258:262] = [67, 75, 91]
        # Progress 60%
        target_row = 92
        frame[target_row - 2:target_row + 3, 100:280] = [222, 228, 250]
        frame[target_row - 2:target_row + 3, 280:400] = [153, 143, 228]

        # Synthesize note frame with a note at y=400, x=450
        note_frame = np.zeros((self.note_h, self.note_w, 3), dtype=np.uint8)
        note_frame[390:410, 440:465] = [178, 207, 255]

        scanner = NoteScanner()
        planner = PinionPlanner()

        res = detect_pinions(
            frame,
            note_frame_rgb=note_frame,
            note_scanner=scanner,
            pinion_planner=planner,
            bar_offset_y=bar_offset,
            bar_height=28,
            fish_bar_left=579,
            fish_bar_right=1341
        )

        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_center"], 260.0, delta=2.0)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 260.0, delta=2.0)
        self.assertAlmostEqual(res["pn_prog"], 0.60, delta=0.05)
        self.assertEqual(res["special_rod"], "Pinions Aria")

    def test_game_vision_detect_bar_and_fish_pinion_dispatch(self):
        gv = GameVision()
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[18:46, 200:320] = [241, 241, 241]
        frame[18:46, 258:262] = [67, 75, 91]

        info = gv.detect_bar_and_fish(frame, special_rod="Pinions Aria")
        self.assertEqual(info["special_rod"], "Pinions Aria")
        self.assertTrue(info["active"])
        self.assertTrue(info["bar_found"])
        self.assertTrue(info["fish_found"])

    def test_detects_pastel_cyan_lavender_bar_and_mauve_outside_bar(self):
        planner = PinionPlanner()
        scanner = NoteScanner()

        # 1) Bar gradien aktif sian -> lavender pada track pastel
        frame_act = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame_act[18:46, :] = [176, 193, 215]
        frame_act[18:46, 260:380] = [177, 208, 255]
        frame_act[18:46, 380:498] = [203, 179, 255]
        frame_act[7:13, 377:383] = [89, 232, 255]  # marker ikan sian atas

        res1 = detect_pinions(
            frame_act,
            note_scanner=scanner,
            pinion_planner=planner,
            bar_offset_y=18,
            bar_height=28,
        )
        self.assertTrue(res1["bar_found"])
        self.assertAlmostEqual(res1["bar_left"], 260, delta=3)
        self.assertAlmostEqual(res1["bar_right"], 497, delta=3)
        self.assertAlmostEqual(res1["fish_x"], 380, delta=3)

        # 2) Bar translusen mauve saat ikan keluar bar + tepi vertikal terang
        frame_out = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame_out[18:46, :] = [176, 193, 215]
        frame_out[18:46, 20:258] = [157, 137, 162]
        frame_out[18:46, 256:259] = [194, 225, 253]
        frame_out[7:13, 320:326] = [89, 232, 255]
        res2 = detect_pinions(
            frame_out,
            note_scanner=scanner,
            pinion_planner=planner,
            bar_offset_y=18,
            bar_height=28,
        )
        self.assertTrue(res2["bar_found"])
        self.assertAlmostEqual(res2["bar_right"], 258, delta=4)
        self.assertAlmostEqual(res2["fish_x"], 323, delta=3)

        # 3) Tanpa marker & tanpa progress, background pastel/mauve pasca catch ditolak
        idle_after = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        idle_after[18:46, :] = [176, 193, 215]
        idle_after[18:46, 100:250] = [157, 137, 162]
        res3 = detect_pinions(idle_after, note_scanner=scanner, pinion_planner=PinionPlanner())
        self.assertFalse(res3["bar_found"])

    def test_planner_holds_through_bottom_impact_margin(self):
        planner = PinionPlanner(window_width=1920, window_height=1080)
        planner.set_progress(0.50)
        now = 200.0
        # Estimasi kecepatan jatuh & mulai GO saat note dalam jangkauan (fish=412 agar masih dalam batas Perfect Catch)
        planner.plan(fish_x=412.0, note_x=500.0, bar_center=412.0, run_width=240,
                     note_fresh=True, note_lock_y=150.0, note_h=640.0, now=now)
        planner.plan(fish_x=412.0, note_x=502.0, bar_center=426.0, run_width=240,
                     note_fresh=True, note_lock_y=360.0, note_h=640.0, now=now + 0.35)
        tgt_go, _ = planner.plan(fish_x=412.0, note_x=504.0, bar_center=440.8, run_width=240,
                                 note_fresh=True, note_lock_y=590.0, note_h=640.0, now=now + 0.72)
        self.assertEqual(planner.pn_state, 1)
        self.assertAlmostEqual(tgt_go, 440.8, delta=2.0)

        # Saat note lewat y=627 dan masuk margin bawah (note_miss_at=True, dt +0.08s), tetap HOLD
        tgt_hold, _ = planner.plan(fish_x=412.0, note_x=-1.0, bar_center=440.8, run_width=240,
                                   note_fresh=True, note_lock_y=-1.0, note_h=640.0,
                                   note_miss_at=True, now=now + 0.80)
        self.assertAlmostEqual(tgt_hold, 440.8, delta=2.0)
        self.assertEqual(planner.pn_why, "hold")

    def test_detect_pinions_with_direct_note_frame(self):
        # Memverifikasi bahwa detect_pinions dengan note_frame_rgb yang di-pass langsung tidak melempar NameError: now
        gv = GameVision()
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[18:46, 200:320] = [241, 241, 241]
        frame[18:46, 258:262] = [67, 75, 91]

        note_frame = np.zeros((self.note_h, self.note_w, 3), dtype=np.uint8)
        note_frame[400:420, 350:375] = [178, 207, 255]

        info = gv.detect_pinions(frame, note_frame_rgb=note_frame)
        self.assertEqual(info["special_rod"], "Pinions Aria")
        self.assertTrue(info["active"])
        self.assertGreater(info.get("note_x", -1), 0)

    def test_detect_bar_and_fish_with_note_frame_param(self):
        # Memverifikasi bahwa detect_bar_and_fish meneruskan note_frame_rgb ke detect_pinions
        gv = GameVision()
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[18:46, 200:320] = [241, 241, 241]
        frame[18:46, 258:262] = [67, 75, 91]

        note_frame = np.zeros((self.note_h, self.note_w, 3), dtype=np.uint8)
        note_frame[400:420, 350:375] = [178, 207, 255]

        info = gv.detect_bar_and_fish(frame, special_rod="Pinions Aria", note_frame_rgb=note_frame)
        self.assertEqual(info["special_rod"], "Pinions Aria")
        self.assertTrue(info["active"])
        self.assertGreater(info.get("note_x", -1), 0)

    def test_scan_all_misaligned_grid_note(self):
        # Note selebar 9 pixel (301..310) yang tidak sejajar kelipatan 4
        scanner = NoteScanner()
        frame = np.zeros((self.note_h, self.note_w, 3), dtype=np.uint8)
        frame[570:590, 301:310] = [178, 207, 255]

        n = scanner.scan_all(frame, [(178, 207, 255)], 15)
        self.assertGreaterEqual(n, 1)
        cx, y = scanner.note_all[0]
        self.assertAlmostEqual(cx, 305.0, delta=2.0)

    def test_color_format_rgb_interpretation(self):
        # 0xB2CFFF di AHK: R=0xB2 (178), G=0xCF (207), B=0xFF (255)
        cols = parse_color_list("0xB2CFFF")
        self.assertEqual(len(cols), 1)
        self.assertEqual(cols[0], (178, 207, 255))

        # Multiple colors
        cols_multi = parse_color_list("0xB2CFFF, 0x9EC0FF; #AABBCC")
        self.assertEqual(len(cols_multi), 3)
        self.assertEqual(cols_multi[0], (178, 207, 255))
        self.assertEqual(cols_multi[1], (158, 192, 255))
        self.assertEqual(cols_multi[2], (170, 187, 204))

    def test_shake_area_geometry_consistency(self):
        # Memverifikasi konsistensi formula Note Search Area Pinions Aria (1920x1080):
        # Left=29%, Right=71%, Top=13%, Bottom=88% (clamped to BAR_TOP=910)
        left = int(round(1920 * (config.NOTE_SEARCH_AREA_LEFT_PCT / 100.0)))
        right = int(round(1920 * (config.NOTE_SEARCH_AREA_RIGHT_PCT / 100.0)))
        top = int(round(1080 * (config.NOTE_SEARCH_AREA_TOP_PCT / 100.0)))
        bottom = int(round(1080 * (config.NOTE_SEARCH_AREA_BOTTOM_PCT / 100.0)))
        bar_top = int(round(1080 / 1.1871))

        self.assertEqual(left, 557)
        self.assertEqual(right, 1363)
        self.assertEqual(top, 140)
        self.assertEqual(bar_top, 910)
        self.assertGreater(bottom, bar_top)  # 950 > 910 -> clamped to bar_top

        # Bounding box NoteIndep
        w = right - left
        h = bar_top - top
        self.assertEqual(w, 806)
        self.assertEqual(h, 770)

    def test_scan_all_thin_note_6px(self):
        # Memverifikasi deteksi note tipis selebar 6px (misal 401..407)
        scanner = NoteScanner()
        frame = np.zeros((self.note_h, self.note_w, 3), dtype=np.uint8)
        frame[570:590, 401:407] = [178, 207, 255]

        n = scanner.scan_all(frame, [(178, 207, 255)], 15)
        self.assertGreaterEqual(n, 1)
        cx, y = scanner.note_all[0]
        self.assertAlmostEqual(cx, 404.0, delta=2.0)

    def test_scan_all_multipart_sub8px_segments_merged(self):
        # Note dengan 2 segmen terpisah masing-masing < 8px (4px + gap 10px + 5px)
        # Sesuai AHK, harus digabung jika jarak <= 45 px dan total lebar memenuhi note
        scanner = NoteScanner()
        frame = np.zeros((self.note_h, self.note_w, 3), dtype=np.uint8)
        frame[570:590, 500:504] = [178, 207, 255]
        frame[570:590, 514:519] = [178, 207, 255]

        n = scanner.scan_all(frame, [(178, 207, 255)], 15)
        self.assertGreaterEqual(n, 1)
        cx, y = scanner.note_all[0]
        self.assertAlmostEqual(cx, 509.5, delta=3.0)

    def test_detect_pinion_bar_crimson_outside_and_fish_split(self):
        # Bar outside crimson/coral + marker ikan cyan yang membelah tengah bar tetap terdeteksi utuh
        bf = np.zeros((28, 763, 3), dtype=np.uint8)
        bf[:, :] = [168, 184, 205]  # track
        bf[:, 150:390] = [206, 72, 88]  # bar outside crimson
        bf[:, 260:271] = [174, 190, 253]  # marker ikan membelah bar 11px
        run, is_primary = _detect_pinion_bar(bf, 763, allow_translucent=True, fish_x_hint=265)
        self.assertIsNotNone(run)
        self.assertFalse(is_primary)
        self.assertLessEqual(run[0], 155)
        self.assertGreaterEqual(run[1], 385)

        # Bar aktif terbelah marker ikan ~10px juga tetap digabung utuh
        bf2 = np.zeros((28, 763, 3), dtype=np.uint8)
        bf2[:, 100:210] = [160, 210, 250]
        bf2[:, 210:220] = [90, 120, 130]
        bf2[:, 220:340] = [190, 175, 248]
        run2, is_pri2 = _detect_pinion_bar(bf2, 763, allow_translucent=False, fish_x_hint=215)
        self.assertTrue(is_pri2)
        self.assertEqual(run2, (100, 339))

    def test_detect_pinion_bar_dim_lavender_and_rejects_detached_flash(self):
        bf = np.zeros((28, 763, 3), dtype=np.uint8)
        bf[:, :] = [180, 179, 217]
        bf[:, 350:550] = [198, 154, 216]  # bar lavender redup B=216
        run, _ = _detect_pinion_bar(bf, 763, allow_translucent=True, fish_x_hint=450)
        self.assertIsNotNone(run)
        self.assertLessEqual(run[0], 355)
        self.assertGreaterEqual(run[1], 545)

        # Kilatan palsu jauh di kanan tidak boleh membuat bar berteleportasi jika ada last_l/last_r & fish_x_hint
        bf_flash = np.zeros((28, 763, 3), dtype=np.uint8)
        bf_flash[:, :] = [180, 179, 217]
        bf_flash[:, 580:760] = [180, 210, 252]
        run_flash, _ = _detect_pinion_bar(
            bf_flash, 763, allow_translucent=True, med_w=240, last_l=180, last_r=419, fish_x_hint=300
        )
        self.assertIsNone(run_flash)

    def test_resonance_exits_after_fish_disappears(self):
        pl = PinionPlanner(window_width=1920, window_height=1080, perfect_catch=True)
        pl.pn_res = 1
        now = 100.0
        pl.plan(fish_x=-1, note_x=-1.0, bar_center=380, run_width=60, now=now)
        self.assertEqual(pl.pn_res, 1)
        pl.plan(fish_x=-1, note_x=-1.0, bar_center=380, run_width=60, now=now + 0.30)
        self.assertEqual(pl.pn_res, 0)


if __name__ == "__main__":
    unittest.main()

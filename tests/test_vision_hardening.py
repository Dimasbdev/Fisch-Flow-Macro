"""
Regression & hardening test suite untuk FischFlow:
1. Standard rod: stray white noise rejection (no min/max sweep), phantom fish rejection (no global median),
   dan 1-5 frame fish occlusion coasting.
2. Pinions Aria: multi-frame note_fresh update (memastikan note kedua setelah lock pertama tetap terdeteksi),
   stray white noise rejection pada bar Pinions, dan kecepatan scan_all vektorisasi.
3. Astraeus Serenade: anti-shrink history protection, arrow-fallback run selection, reset state saat inactive.
4. Black Fairy: fallback run-based fish selection tanpa terpengaruh phantom jauh.
5. BarOverlay: rendering strictly di bawah area tangkapan CV (non-overlapping) & repaint throttling.
6. Config: update_screen_resolution menyinkronkan MONITOR_NOTE_REGION & BELLONA_BAR_* globals.
7. ReelController: proteksi lonjakan kecepatan saat dt kecil atau jeda panjang.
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
    GameVision,
    NoteScanner,
    PinionPlanner,
    detect_pinions,
    detect_astraeus,
    detect_black_fairy,
)
from fischflow.core.controller import ReelController


class TestStandardRodHardening(unittest.TestCase):
    def test_stray_white_block_does_not_stretch_bar(self):
        """Blok putih liar di ujung kanan strip tidak boleh menarik bar_right ke x=759."""
        gv = GameVision()
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, 100:400] = (241, 241, 241)
        frame[18:46, 700:760] = (241, 241, 241)
        frame[18:46, 245:250] = (67, 75, 91)

        info = gv.detect_bar_and_fish(frame, special_rod="None")
        self.assertTrue(info["bar_found"])
        self.assertEqual(info["bar_left"], 100)
        self.assertEqual(info["bar_right"], 399)
        self.assertAlmostEqual(info["bar_center"], 249, delta=2)

    def test_phantom_fish_does_not_pull_median(self):
        """Dua pita gelap (ikan asli x=121 + phantom x=601) tidak boleh menghasilkan median x=361."""
        gv = GameVision()
        f1 = np.zeros((46, 762, 3), dtype=np.uint8)
        f1[18:46, 100:400] = (241, 241, 241)
        f1[18:46, 119:124] = (67, 75, 91)
        info1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertAlmostEqual(info1["fish_x"], 121, delta=2)

        f2 = f1.copy()
        f2[18:46, 599:604] = (67, 75, 91)
        info2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(info2["fish_found"])
        self.assertAlmostEqual(info2["fish_x"], 121, delta=3)

    def test_fish_occlusion_coasting_while_bar_visible(self):
        """Jika bar masih terlihat namun ikan tertutup 1-5 frame, posisi ikan dipertahankan lalu expire di frame 6."""
        gv = GameVision()
        f_with_fish = np.zeros((46, 762, 3), dtype=np.uint8)
        f_with_fish[18:46, 200:360] = (241, 241, 241)
        f_with_fish[18:46, 278:283] = (67, 75, 91)
        info1 = gv.detect_bar_and_fish(f_with_fish, special_rod="None")
        self.assertTrue(info1["fish_found"])
        self.assertAlmostEqual(info1["fish_x"], 280, delta=2)

        f_occluded = np.zeros((46, 762, 3), dtype=np.uint8)
        f_occluded[18:46, 200:360] = (241, 241, 241)
        for _ in range(5):
            res = gv.detect_bar_and_fish(f_occluded, special_rod="None")
            self.assertTrue(res["bar_found"])
            self.assertTrue(res["fish_found"])
            self.assertAlmostEqual(res["fish_x"], 280, delta=2)

        res_exp = gv.detect_bar_and_fish(f_occluded, special_rod="None")
        self.assertTrue(res_exp["bar_found"])
        self.assertFalse(res_exp["fish_found"])
        self.assertEqual(res_exp["fish_x"], -1)

    def test_standard_rod_rejects_snow_and_wide_track_borders(self):
        """Salju kebiruan di atas bar & border horizontal lebar di tepi track tidak boleh mengacaukan bar/fish."""
        gv = GameVision()
        # Simulasikan tangkapan diperluas 90x762 (y=892..982):
        # Baris atas (0..45) berisi salju kebiruan [214, 218, 244]
        # Baris bawah (45..85) berisi track gelap & bar putih netral [241, 241, 241] di x=250..598
        frame = np.zeros((90, 762, 3), dtype=np.uint8)
        frame[0:45, 50:700] = (214, 218, 244)  # salju kebiruan
        frame[45:85, :] = (32, 34, 42)          # track gelap
        frame[45:85, 250:599] = (241, 241, 241) # bar putih netral
        # Border horizontal track berwarna mirip COLOR_FISH di ujung kiri & kanan (lebar 55-60 px, tinggi 3 px)
        frame[46:49, 0:55] = (67, 75, 91)
        frame[46:49, 700:760] = (67, 75, 91)
        # Garis ikan vertikal sempit asli di x=316..320 (tinggi penuh)
        frame[47:83, 316:321] = (67, 75, 91)

        info = gv.detect_bar_and_fish(frame, special_rod="None")
        self.assertTrue(info["bar_found"])
        self.assertAlmostEqual(info["bar_left"], 250, delta=2)
        self.assertAlmostEqual(info["bar_right"], 598, delta=2)
        self.assertTrue(info["fish_found"])
        self.assertAlmostEqual(info["fish_x"], 318, delta=2)

        # Jika ikan asli hilang (tertutup slash), border lebar di x=0..55 dan x=700..760 TIDAK boleh terpilih
        frame_no_fish = frame.copy()
        frame_no_fish[47:83, 316:321] = (241, 241, 241)
        gv_fresh = GameVision()
        info_nf = gv_fresh.detect_bar_and_fish(frame_no_fish, special_rod="None")
        self.assertTrue(info_nf["bar_found"])
        self.assertFalse(info_nf["fish_found"], "Border horizontal lebar tidak boleh dipilih sebagai ikan")

    def test_standard_rod_translucent_bar_recovery_and_progress_bar_rejection(self):
        """Saat ikan keluar dari bar standar hingga bar berwarna zaitun/cokelat & muncul slash putih, bar tetap terlacak dan progress bar bawah ditolak."""
        gv = GameVision()
        f1 = np.full((90, 762, 3), (32, 40, 48), dtype=np.uint8)
        f1[18:48, 50:390] = (241, 241, 241)
        f1[85:90, 171:700] = (255, 255, 255)
        f1[12:52, 220:224] = (67, 75, 91)
        r1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertTrue(r1["bar_found"])
        self.assertLessEqual(abs(r1["bar_left"] - 50), 2)
        self.assertLessEqual(abs(r1["bar_right"] - 389), 2)

        f2 = np.full((90, 762, 3), (32, 40, 48), dtype=np.uint8)
        f2[18:48, 25:365] = (81, 76, 62)
        f2[18:48, 390:405] = (250, 250, 250)
        f2[85:90, 171:700] = (255, 255, 255)
        f2[6:17, 329:332] = (67, 75, 91)  # ujung atas ikan di atas bar (+108px)
        r2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(r2["bar_found"])
        self.assertLessEqual(abs(r2["bar_left"] - 25), 3)
        self.assertLessEqual(abs(r2["bar_right"] - 364), 3)
        self.assertTrue(r2["fish_found"])
        self.assertLessEqual(abs(r2["fish_x"] - 330), 3)

        # Frame 3: minigame selesai (tidak ada track gelap, hanya salju terang + tooltip oranye "Grants infinite Strength")
        f3 = np.full((90, 762, 3), (215, 222, 232), dtype=np.uint8)
        f3[24:44, 150:600] = (230, 100, 20)
        for _ in range(6):
            r3 = gv.detect_bar_and_fish(f3, special_rod="None")
        self.assertFalse(r3["bar_found"], "Tooltip pasca-tangkap tanpa track gelap tidak boleh menahan minigame loop")

    def test_standard_rod_rejects_post_catch_bait_tooltip_band(self):
        """Strip teks tooltip bait pasca-tangkap (tinggi 14px + salju/batu cokelat) tidak boleh mengunci _std_band palsu."""
        gv = GameVision()
        gv.standard_bar_widths = [342] * 6
        f_bait = np.full((90, 762, 3), (120, 118, 112), dtype=np.uint8)
        f_bait[:, :280] = (72, 48, 42)  # sisi kiri batu gelap (<75,<75,<85 tapi >65)
        # Strip teks tipis 14px di bawah (mirip "Current Bait: Seaweed")
        f_bait[76:90, 360:435] = (230, 230, 230)
        res = gv.detect_bar_and_fish(f_bait, special_rod="None")
        self.assertFalse(res["bar_found"], "Teks tooltip tipis <=15px pasca-tangkap tidak boleh terdeteksi sebagai bar")

    def test_standard_rod_reacquires_brown_bar_after_blink(self):
        """Jika bar sempat berkedip >5 frame lalu muncul lagi dalam warna cokelat (ikan berat keluar bar), vision harus mengunci ulang bar cokelat tersebut."""
        gv = GameVision()
        gv.standard_bar_widths = [349] * 6
        f_brown = np.full((90, 762, 3), (125, 118, 108), dtype=np.uint8)
        f_brown[18:48, :] = (28, 30, 34)  # track gelap minigame
        f_brown[18:48, 195:544] = (102, 78, 68)  # bar cokelat transparan
        f_brown[14:48, 150:155] = (67, 75, 91)  # ikan gelap di luar bar
        res = gv.detect_bar_and_fish(f_brown, special_rod="None")
        self.assertTrue(res["bar_found"], "Bar cokelat di atas track gelap harus terkunci ulang setelah blink")
        self.assertAlmostEqual(res["bar_left"], 195, delta=3)
        self.assertAlmostEqual(res["bar_right"], 543, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 152, delta=3)

        # Pastikan malam gelap penuh (tanpa track horizontal diskret) TIDAK mengunci ulang palsu
        gv_night = GameVision()
        gv_night.standard_bar_widths = [349] * 6
        f_night = np.full((90, 762, 3), (22, 26, 34), dtype=np.uint8)
        f_night[18:48, 195:544] = (102, 78, 68)
        res_n = gv_night.detect_bar_and_fish(f_night, special_rod="None")
        self.assertFalse(res_n["bar_found"], "Gelap malam seluruh crop tidak boleh memicu lock palsu")

    def test_standard_rod_ignores_bottom_overhang_rock_when_stab_occludes_fish(self):
        """Saat overhang bawah pita bar mengandung warna mirip ikan di tepi kanan, potong overhang agar fokus ke ikan asli."""
        gv = GameVision()
        f1 = np.zeros((90, 762, 3), dtype=np.uint8)
        f1[25:53, :] = (26, 30, 35)
        f1[25:53, 180:528] = (241, 241, 241)  # bar 28px (y=7..34 di sub_std)
        f1[53:59, 180:528] = (241, 241, 241)  # hanya untuk memperlebar _std_band jadi 34px di frame awal
        f1[25:53, 348:353] = (67, 75, 91)     # ikan asli di x=350
        r1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertTrue(r1["fish_found"])
        self.assertAlmostEqual(r1["fish_x"], 350, delta=3)

        # Frame berikut: pita bawah (53:59) berisi tanah latar berwarna mirip ikan di x=754..759
        f2 = np.zeros((90, 762, 3), dtype=np.uint8)
        f2[25:53, :] = (26, 30, 35)
        f2[25:53, 180:528] = (241, 241, 241)
        f2[25:53, 348:353] = (67, 75, 91)
        f2[53:59, 754:760] = (66, 78, 92)
        r2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(r2["fish_found"])
        self.assertAlmostEqual(r2["fish_x"], 350, delta=3)

    def test_standard_rod_reacquires_vertical_bar_shift_over_snow(self):
        """Saat bar spawn naik ke baris Y lebih tinggi, cache pita lama tidak boleh terkunci ke salju abu-abu di bawahnya."""
        gv = GameVision()
        f1 = np.full((90, 762, 3), (125, 118, 108), dtype=np.uint8)
        f1[58:88, :] = (24, 28, 32)
        f1[58:88, 207:555] = (241, 241, 241)
        f1[58:88, 378:382] = (67, 75, 91)
        r1 = gv.detect_bar_and_fish(f1, special_rod="None")
        self.assertTrue(r1["bar_found"])
        self.assertEqual(r1["bar_left"], 207)

        # Frame berikutnya: bar naik ke rows 25..55, sementara rows 58..88 berisi salju abu-abu terang di x=391..691
        f2 = np.full((90, 762, 3), (125, 118, 108), dtype=np.uint8)
        f2[25:55, :] = (24, 28, 32)
        f2[25:55, 207:555] = (241, 241, 241)
        f2[25:55, 378:382] = (67, 75, 91)
        f2[58:88, 391:691] = (155, 152, 148)
        r2 = gv.detect_bar_and_fish(f2, special_rod="None")
        self.assertTrue(r2["bar_found"])
        self.assertAlmostEqual(r2["bar_left"], 207, delta=3)
        self.assertAlmostEqual(r2["bar_right"], 554, delta=3)


class TestPinionMultiFrameHardening(unittest.TestCase):
    def test_detect_pinions_updates_note_on_subsequent_fresh_frames(self):
        """detect_pinions tidak boleh membekukan note_fresh=False setelah frame pertama."""
        gv = GameVision()
        bar_frame = np.zeros((111, 762, 3), dtype=np.uint8)
        bar_frame[18:46, 200:320] = (241, 241, 241)
        bar_frame[18:46, 258:262] = (67, 75, 91)

        note1 = np.zeros((640, 1114, 3), dtype=np.uint8)
        note1[300:320, 400:425] = (178, 207, 255)
        info1 = gv.detect_bar_and_fish(bar_frame, special_rod="Pinions Aria", note_frame_rgb=note1)
        first_note_x = info1["note_x"]
        self.assertGreater(first_note_x, 0)

        # Note pertama hilang, note baru muncul di x=700 (lebih dari 55px jauhnya)
        note2 = np.zeros((640, 1114, 3), dtype=np.uint8)
        note2[200:220, 700:725] = (178, 207, 255)

        # Pada frame ke-2 dengan note_miss, note_scanner menjaga lock singkat (<=0.26s),
        # lalu setelah >0.26s harus mengunci note baru di x=700!
        gv.note_scanner.note_miss_at = time.perf_counter() - 0.30
        info2 = detect_pinions(
            bar_frame,
            note_frame_rgb=note2,
            note_scanner=gv.note_scanner,
            pinion_planner=gv.pinion_planner,
            note_fresh=True,
            now=time.perf_counter()
        )
        # Setelah miss timeout, frame berikut dengan note_fresh=True mengunci note2
        info3 = detect_pinions(
            bar_frame,
            note_frame_rgb=note2,
            note_scanner=gv.note_scanner,
            pinion_planner=gv.pinion_planner,
            note_fresh=True,
            now=time.perf_counter()
        )
        self.assertGreater(info3["note_x"], first_note_x + 150)

    def test_detect_pinions_ignores_stray_white_noise(self):
        frame = np.zeros((111, 762, 3), dtype=np.uint8)
        frame[18:46, 150:270] = (241, 241, 241)
        frame[18:46, 700:740] = (241, 241, 241)
        frame[18:46, 208:212] = (67, 75, 91)

        info = detect_pinions(frame, note_scanner=NoteScanner(), pinion_planner=PinionPlanner())
        self.assertTrue(info["bar_found"])
        self.assertEqual(info["bar_left"], 150)
        self.assertEqual(info["bar_right"], 269)


class TestAstraeusAndFairyHardening(unittest.TestCase):
    def test_astraeus_anti_shrink_and_inactive_reset(self):
        gv = GameVision()
        gv.astraeus_bar_widths = [180, 180, 180]
        gv.last_fish_x = 300

        empty = np.zeros((46, 762, 3), dtype=np.uint8)
        res = gv.detect_bar_and_fish(empty, special_rod="Astraeus Serenade")
        self.assertFalse(res["active"])
        self.assertEqual(gv.last_fish_x, -1)

    def test_black_fairy_fallback_rejects_distant_phantom_fish(self):
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, 150:450] = (241, 241, 241)
        frame[18:46, 200:206] = (67, 75, 91)  # ikan asli (6px, tebal)
        frame[18:46, 650:652] = (67, 75, 91)  # phantom tipis (2px) di luar bar
        res = detect_black_fairy(frame, prev_fish_x=202)
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 202, delta=3)


class TestOverlayNonOverlappingAndConfig(unittest.TestCase):
    def test_bar_overlay_paints_below_cv_capture_region(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QPainter, QImage
        from fischflow.ui.overlay import BarOverlay

        _app = QApplication.instance() or QApplication(sys.argv)
        bar = BarOverlay()
        try:
            bar.set_special_rod("None")
            bar.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 265,
                "frame_width": 762,
                "special_rod": "None"
            })
            img = QImage(bar.size(), QImage.Format_ARGB32)
            img.fill(0)
            painter = QPainter(img)
            bar.render(painter)
            painter.end()

            capture_bottom = bar.bar_y_offset + bar.bar_height
            # Tidak ada piksel non-transparan di dalam area tangkapan CV [0 .. capture_bottom]
            ptr = img.bits()
            ptr.setsize(img.byteCount())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4))
            cv_region_alpha = arr[:capture_bottom + 1, :, 3]
            self.assertEqual(int(np.max(cv_region_alpha)), 0,
                             "BarOverlay tidak boleh menggambar piksel apa pun di dalam area tangkapan CV!")
            # Harus menggambar sesuatu di area HUD di bawah bar
            hud_region_alpha = arr[capture_bottom + 2:, :, 3]
            self.assertGreater(int(np.max(hud_region_alpha)), 0)
        finally:
            bar.close()

    def test_update_screen_resolution_syncs_note_and_bellona_globals(self):
        orig = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)
        try:
            config.update_screen_resolution(1280, 720, window_x=10, window_y=20)
            self.assertEqual(config.BELLONA_BAR_LEFT, 10 + int(round(1280 * 0.05)))
            self.assertEqual(config.MONITOR_NOTE_REGION["left"], config.NOTE_LEFT)
            self.assertEqual(config.MONITOR_NOTE_REGION["width"], config.NOTE_WIDTH)
            self.assertEqual(config.MONITOR_NOTE_REGION["height"], config.NOTE_HEIGHT)
        finally:
            config.update_screen_resolution(orig[0], orig[1], orig[2], orig[3])

    def test_reel_controller_clamps_tiny_dt_velocity_spike(self):
        ctrl = ReelController()
        ctrl.prev_bar_x = 200.0
        ctrl.prev_fish_x = 200.0
        ctrl.prev_time = time.perf_counter() - 0.00001  # 10 us jitter
        ctrl.update(204.0, 200.0, frame_width=762, bar_left=150, bar_right=250)
        # Dengan clamp dt >= 0.004, raw_bar_vel <= 1000 -> bar_vel <= 200 (bukan 400.000!)
        self.assertLessEqual(abs(ctrl.bar_vel), 250.0)

    def test_reel_controller_does_not_brake_prematurely_at_far_target(self):
        """Saat ikan jauh di kanan (69px) dan bar melaju moderat (150px/s), controller harus HOLD bukan melepas klik."""
        ctrl = ReelController()
        ctrl.prev_bar_x = 373.5
        ctrl.prev_fish_x = 450.0
        ctrl.bar_vel = 150.0
        ctrl.fish_vel = 0.0
        ctrl.prev_time = time.perf_counter() - 0.05
        # bar_center = 381, fish = 450 -> pos_error = -69 (harus HOLD agar cepat mengejar ikan)
        ctrl.update(381.0, 450.0, frame_width=762, bar_left=321, bar_right=441)
        self.assertTrue(ctrl.is_holding, "Controller tidak boleh melepas klik 69px sebelum mencapai ikan")

    def test_reel_controller_resets_opposing_velocity_on_direction_flip(self):
        """Saat arah gerak ikan berbalik mendadak, fish_vel lama harus langsung direset agar klik tidak telat berbalik."""
        ctrl = ReelController()
        now = time.perf_counter()
        ctrl.prev_bar_x = 380.0
        ctrl.prev_fish_x = 380.0
        ctrl.prev_time = now - 0.015
        ctrl.last_bar_move_t = now - 0.015
        ctrl.last_fish_move_t = now - 0.015
        ctrl.fish_vel = 350.0  # Sebelumnya ikan melesat cepat ke kanan

        # Sekarang ikan berbalik ke kiri (-12px)
        ctrl.update(380.0, 368.0, frame_width=762, bar_left=300, bar_right=460)
        self.assertLess(ctrl.fish_vel, 0.0, "fish_vel harus langsung negatif saat ikan berbalik ke kiri")
        self.assertFalse(ctrl.is_holding, "Harus langsung release (lepas klik) untuk mengejar ke kiri")

    def test_reel_controller_ctrhold_pwm_center_lock(self):
        """Saat ikan berada di zona tengah, CtrHold PWM harus aktif mengeklik-lepas cepat & mengoreksi bias ke tengah."""
        ctrl = ReelController()
        states = []
        for _ in range(12):
            ctrl.update(bar_center=381.0, fish_x=381.0, frame_width=762, bar_left=207, bar_right=555)
            states.append(ctrl.is_holding)
        # Harus melakukan pulsa hold dan release berulang (duty ~0.463 -> campuran True & False)
        self.assertIn(True, states)
        self.assertIn(False, states)

        # Jika ikan terus sedikit di kanan bar (pos_error < 0), ctr_bias harus meningkat positif
        ctrl.reset()
        for _ in range(10):
            ctrl.prev_time = time.perf_counter() - 0.015
            ctrl.update(bar_center=370.0, fish_x=381.0, frame_width=762, bar_left=200, bar_right=540)
        self.assertGreater(ctrl.ctr_bias, 0.0)

    def test_reel_controller_zeroes_inward_velocity_at_left_wall(self):
        """Saat bar menyentuh dinding kiri (bar_left=0), bar_vel negatif harus dinolkan agar tidak terus menahan klik lalu memantul."""
        ctrl = ReelController()
        ctrl.prev_bar_x = 180.0
        ctrl.prev_fish_x = 180.0
        ctrl.bar_vel = -840.0
        ctrl.fish_vel = -100.0
        ctrl.prev_time = time.perf_counter() - 0.01
        ctrl.last_bar_move_t = ctrl.prev_time
        ctrl.last_fish_move_t = ctrl.prev_time
        ctrl.update(bar_center=170.0, fish_x=179.0, frame_width=762, bar_left=0, bar_right=341, special_rod="None")
        self.assertEqual(ctrl.bar_vel, 0.0)
        self.assertFalse(ctrl.is_holding, "Saat bar mentok kiri dan ikan bergerak ke kiri, controller harus melepas klik")

    def test_bar_overlay_displays_true_worker_fps_when_provided(self):
        from PyQt5.QtWidgets import QApplication
        from fischflow.ui.overlay import BarOverlay

        _app = QApplication.instance() or QApplication(sys.argv)
        bar = BarOverlay()
        try:
            bar.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 265,
                "frame_width": 762,
                "fps": 185.4
            })
            self.assertAlmostEqual(bar.fps, 185.4, delta=0.1)
        finally:
            bar.close()

    def test_grab_fairy_combined_dimensions(self):
        gv = GameVision()
        bf, nf = gv.grab_fairy_combined()
        self.assertIsNotNone(bf)
        self.assertIsNotNone(nf)
        self.assertEqual(bf.shape[1], config.MONITOR_BAR["width"])
        self.assertEqual(bf.shape[0], config.MONITOR_BAR["height"])
        self.assertEqual(nf.shape[1], config.MONITOR_FAIRY_REGION["width"])
        self.assertEqual(nf.shape[0], config.MONITOR_FAIRY_REGION["height"])


if __name__ == "__main__":
    unittest.main()


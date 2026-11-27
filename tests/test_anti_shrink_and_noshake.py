"""
Unit test suite untuk Verifikasi Anti-Shrink Bar & Fitur Universal No-Shake (Bypass Shake)
Menguji:
1. Pengaturan Universal No-Shake (config.NO_SHAKE, GUI checkbox, CLI parsing, shake_loop non-spamming).
2. Pencegahan Bar Shrinking pada Black Fairy (FairyLwPush >= 80, penolakan pisau/dagger ~25-35px, coasting).
3. Pencegahan Bar Shrinking & Peningkatan Deteksi Tryhard Rod (bar kecil tidak terpotong saat ikan dekat, stabilisasi median, kontras track).
4. Pencegahan Bar Shrinking pada Standard Rods (bridging ikan gelap, stabilisasi median bar width).
"""

import sys
import os
import unittest
import time
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import (
    GameVision,
    fairy_lines,
    fairy_lw_push,
    fairy_lw_get,
    fairy_lw_clear,
    detect_black_fairy,
    tryhard_scan,
    find_row_runs
)
from main import FischFlowCLI, resolve_cli_rod


class TestNoShakeFeature(unittest.TestCase):
    def setUp(self):
        self.orig_no_shake = getattr(config, 'NO_SHAKE', False)
        config.NO_SHAKE = False

    def tearDown(self):
        config.NO_SHAKE = self.orig_no_shake

    def test_config_default_no_shake_is_boolean(self):
        self.assertIsInstance(config.NO_SHAKE, bool)

    def test_cli_parsing_no_shake_flag(self):
        original_argv = list(sys.argv)
        try:
            sys.argv = ["main.py", "--no-shake"]
            config.NO_SHAKE = False
            resolve_cli_rod()
            self.assertTrue(config.NO_SHAKE, "Flag --no-shake harus mengaktifkan config.NO_SHAKE")

            sys.argv = ["main.py", "--skip-shake"]
            config.NO_SHAKE = False
            resolve_cli_rod()
            self.assertTrue(config.NO_SHAKE, "Flag --skip-shake harus mengaktifkan config.NO_SHAKE")
        finally:
            sys.argv = original_argv

    def test_gui_checkbox_updates_config(self):
        from PyQt5.QtWidgets import QApplication
        from fischflow.ui.main_window import MainWindow
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        app = QApplication.instance() or QApplication(sys.argv)
        win = MainWindow()
        try:
            self.assertTrue(hasattr(win, 'chk_no_shake'), "MainWindow harus memiliki checkbox chk_no_shake")
            win.chk_no_shake.setChecked(True)
            win.update_config_settings()
            self.assertTrue(config.NO_SHAKE, "Mencentang chk_no_shake harus mengubah config.NO_SHAKE menjadi True")

            win.chk_no_shake.setChecked(False)
            win.update_config_settings()
            self.assertFalse(config.NO_SHAKE, "Menghapus centang chk_no_shake harus mengubah config.NO_SHAKE menjadi False")
        finally:
            win.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)

    def test_shake_loop_no_shake_does_not_spam_enter(self):
        """Memverifikasi bahwa saat NO_SHAKE aktif, bot tidak menekan tombol Enter sama sekali."""
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        cli = FischFlowCLI()
        try:
            cli.running = True

            # Mock keyboard controller
            pressed_keys = []
            cli.kb_ctrl.press = lambda k: pressed_keys.append(('press', k))
            cli.kb_ctrl.release = lambda k: pressed_keys.append(('release', k))

            # Mock frame & vision: minigame langsung aktif pada frame ke-1
            mock_info_active = {"active": True, "bar_found": True, "frame_width": 762}
            cli.vision.grab_frame = lambda *args, **kwargs: np.zeros((46, 762, 3), dtype=np.uint8)
            cli.vision.detect_bar_and_fish = lambda *args, **kwargs: mock_info_active

            config.NO_SHAKE = True
            res = cli.shake_loop()
            self.assertTrue(res, "shake_loop harus langsung strike saat bar aktif")
            self.assertEqual(len(pressed_keys), 0, "shake_loop dengan NO_SHAKE tidak boleh menekan tombol Enter")
        finally:
            cli.stop()
            cli.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


class TestBlackFairyAntiShrink(unittest.TestCase):
    def setUp(self):
        fairy_lw_clear()

    def tearDown(self):
        fairy_lw_clear()

    def test_fairy_lw_push_rejects_shrunken_widths(self):
        """Lebar bar yang tidak masuk akal (< 80 px) seperti knife dagger tidak boleh masuk buffer histori."""
        fairy_lw_push(30)
        fairy_lw_push(25)
        self.assertIsNone(fairy_lw_get(), "Histori tidak boleh mencatat lebar bar <= 30px")

        fairy_lw_push(372)
        self.assertEqual(fairy_lw_get(), 372.0, "Histori harus mencatat lebar bar valid >= 80px")

    def test_black_fairy_fallback_rejects_knife_dagger_size(self):
        """Deteksi warna putih standar Black Fairy tidak boleh menerima bar dengan lebar < 80 px."""
        gv = GameVision()
        bar_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        # Simulasikan pisau/dagger putih ~30px di tengah (x=366..396)
        bar_frame[18:46, 366:396] = (241, 241, 241)

        info = gv.detect_black_fairy(bar_frame)
        self.assertFalse(info["bar_found"], "Pisau/dagger putih 30px TIDAK boleh dideteksi sebagai bar pemain Black Fairy")
        self.assertIsNone(gv.last_fairy_bar_w, "last_fairy_bar_w tidak boleh diracuni oleh dagger 30px")

    def test_black_fairy_coasting_maintains_true_width(self):
        """Saat bar drop sesaat di tengah catch, lebar bar di histori tidak boleh mengecil dan posisi dipertahankan."""
        gv = GameVision()
        # Inisialisasi posisi bar valid (372px)
        gv.last_fairy_bar_l = 100
        gv.last_fairy_bar_w = 372
        gv.last_fairy_bar_age = 0

        # Frame kosong sementara di tengah minigame
        empty_frame = np.full((46, 762, 3), 30, dtype=np.uint8)
        # Frame 1: drop pertama
        res = gv.detect_black_fairy(empty_frame)
        self.assertTrue(res["bar_found"], "Bar harus tetap ditemukan (bar_found=True) lewat coasting saat drop sementara")
        self.assertEqual(gv.last_fairy_bar_l, 100, "last_fairy_bar_l harus dipertahankan")
        self.assertEqual(gv.last_fairy_bar_w, 372, "last_fairy_bar_w harus dipertahankan (tidak boleh mengecil)")
        self.assertEqual(gv.last_fairy_bar_age, 1, "Grace period age harus bertambah 1")

        # Frame 2-5: coasting tetap aktif
        for expected_age in range(2, 6):
            res_drop = gv.detect_black_fairy(empty_frame)
            self.assertTrue(res_drop["bar_found"], f"Bar harus tetap aktif pada frame {expected_age}")
            self.assertEqual(gv.last_fairy_bar_l, 100)
            self.assertEqual(gv.last_fairy_bar_w, 372)
            self.assertEqual(gv.last_fairy_bar_age, expected_age)

        # Frame 6: age > 5, coasting bar_found berakhir
        res_expired = gv.detect_black_fairy(empty_frame)
        self.assertFalse(res_expired["bar_found"], "Coasting Black Fairy harus berakhir setelah frame 5 tanpa needle")


class TestTryhardAntiShrinkAndRobustness(unittest.TestCase):
    def test_small_tryhard_bar_not_cut_inward(self):
        """Memverifikasi bar Tryhard kecil (<= 40 px) tidak dipotong ke dalam saat ikan berada di tepi."""
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Background track gelap
        frame[18:46, :] = [30, 20, 25]

        # Bar merah Tryhard 28 px di x=200..228
        frame[18:46, 200:228] = [190, 12, 14]

        # Ikan berada tepat di tepi kiri bar (x=200)
        # Marker ikan di atas bar
        frame[15, 199:202] = [47, 2, 12]
        frame[13, 199:202] = [47, 2, 12]

        found, bl, br, bc, fx = tryhard_scan(frame, bar_offset_y=18, bar_height=28)
        self.assertTrue(found, "Bar Tryhard harus ditemukan")
        bw = br - bl + 1
        self.assertGreaterEqual(bw, 20, f"Bar Tryhard tidak boleh mengecil drastis (dideteksi: {bw}px)")

    def test_tryhard_median_width_stabilization(self):
        """GameVision harus menstabilkan lebar bar Tryhard jika terpotong sebagian tanpa meracuni median buffer."""
        gv = GameVision()
        gv.tryhard_bar_widths = [26, 26, 26, 26]

        # Simulasikan hasil scan sementara yang hanya mendeteksi 14 px di x=200..214
        frame = np.zeros((46, 762, 3), dtype=np.uint8)
        frame[18:46, :] = [30, 20, 25]
        frame[18:46, 200:214] = [190, 12, 14]
        frame[15, 205:209] = [47, 2, 12]
        frame[13, 205:209] = [47, 2, 12]

        for _ in range(5):
            info = gv.detect_tryhard(frame)
            self.assertTrue(info["bar_found"])
            bw = info["bar_right"] - info["bar_left"] + 1
            self.assertGreaterEqual(bw, 24, "Lebar bar Tryhard harus distabilkan oleh median history buffer tanpa degradasi berulang")

    def test_tryhard_fish_memory_coasting_on_occlusion(self):
        """Saat marker ikan Tryhard terhalang (occluded) oleh bar, posisi last_fish_x harus dipertahankan 1-5 frame."""
        gv = GameVision()

        # Frame 1: Bar ada dan ikan ada di x=210
        frame_fish = np.zeros((46, 762, 3), dtype=np.uint8)
        frame_fish[18:46, :] = [30, 20, 25]
        frame_fish[18:46, 200:230] = [190, 12, 14]
        frame_fish[15, 208:212] = [47, 2, 12]
        frame_fish[13, 208:212] = [47, 2, 12]

        info = gv.detect_tryhard(frame_fish)
        self.assertTrue(info["bar_found"])
        self.assertTrue(info["fish_found"])
        orig_fish_x = info["fish_x"]
        self.assertGreaterEqual(orig_fish_x, 0)
        self.assertEqual(gv.tryhard_fish_age, 0)

        # Frame 2-6: Ikan terhalang (tidak ada marker di y=13..15), bar tetap ada
        frame_no_fish = np.zeros((46, 762, 3), dtype=np.uint8)
        frame_no_fish[18:46, :] = [30, 20, 25]
        frame_no_fish[18:46, 200:230] = [190, 12, 14]

        for expected_age in range(1, 6):
            res_occ = gv.detect_tryhard(frame_no_fish)
            self.assertTrue(res_occ["bar_found"])
            self.assertTrue(res_occ["fish_found"], f"Fish harus tetap terdeteksi pada age {expected_age} via memory coasting")
            self.assertEqual(res_occ["fish_x"], orig_fish_x, "Posisi fish_x harus dipertahankan sama dengan frame sebelumnya")
            self.assertEqual(gv.tryhard_fish_age, expected_age)

        # Frame 7: Age > 5, memory berakhir dan fish_found menjadi False
        res_expired = gv.detect_tryhard(frame_no_fish)
        self.assertTrue(res_expired["bar_found"])
        self.assertFalse(res_expired["fish_found"], "Fish memory harus berakhir setelah lebih dari 5 frame")
        self.assertEqual(res_expired["fish_x"], -1)
        self.assertEqual(gv.last_fish_x, -1)

    def test_tryhard_bar_coasting_lifecycle(self):
        """Saat bar Tryhard drop pada frame kosong, posisi bar harus dipertahankan 1-5 frame dan berakhir pada frame 6."""
        gv = GameVision()
        gv.last_tryhard_bar_l = 200
        gv.last_tryhard_bar_r = 230
        gv.last_tryhard_age = 0
        gv.last_fish_x = 215

        empty_frame = np.zeros((46, 762, 3), dtype=np.uint8)

        for expected_age in range(1, 6):
            res = gv.detect_tryhard(empty_frame)
            self.assertTrue(res["bar_found"], f"Bar Tryhard harus coasting pada age {expected_age}")
            self.assertEqual(res["bar_left"], 200)
            self.assertEqual(res["bar_right"], 230)
            self.assertEqual(gv.last_tryhard_age, expected_age)
            self.assertTrue(res["fish_found"])
            self.assertEqual(res["fish_x"], 215)

        # Frame 6 (age > 5): bar coasting berakhir
        res_expired = gv.detect_tryhard(empty_frame)
        self.assertFalse(res_expired["bar_found"], "Coasting bar Tryhard harus berakhir setelah frame 5")
        self.assertFalse(res_expired["fish_found"])
        self.assertIsNone(gv.last_tryhard_bar_l)


class TestStandardRodAntiShrink(unittest.TestCase):
    def test_dark_fish_in_white_bar_bridges_gap(self):
        """Ikan gelap di dalam bar putih tidak boleh membelah bar menjadi dua potongan kecil."""
        gv = GameVision()
        bar_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        # Bar putih total 160 px dari x=200 ke x=360
        bar_frame[18:46, 200:360] = (241, 241, 241)
        # Ikan gelap 20 px tepat di tengah bar (x=270..290)
        bar_frame[18:46, 270:290] = (67, 75, 91)

        info = gv.detect_bar_and_fish(bar_frame, special_rod="None")
        self.assertTrue(info["bar_found"])
        detected_w = info["bar_right"] - info["bar_left"]
        self.assertGreaterEqual(detected_w, 140, f"Bar putih dengan ikan di tengah harus di-bridge (dideteksi: {detected_w}px)")
        self.assertTrue(info["fish_found"])
        self.assertAlmostEqual(info["fish_x"], 280, delta=5)

    def test_standard_bar_median_stabilization(self):
        """Jika satu sisi bar putih terhalang atau redup berulang kali, median buffer tidak boleh terdegradasi."""
        gv = GameVision()
        gv.standard_bar_widths = [180, 180, 180, 180, 180]

        # Frame di mana hanya sebagian bar putih (90 px) terlihat
        bar_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        bar_frame[18:46, 200:290] = (241, 241, 241)

        for _ in range(5):
            info = gv.detect_bar_and_fish(bar_frame, special_rod="None")
            self.assertTrue(info["bar_found"])
            bw = info["bar_right"] - info["bar_left"] + 1
            self.assertGreaterEqual(bw, 170, f"Lebar bar harus distabilkan ke median ~180px tanpa degradasi berulang, didapat: {bw}px")

    def test_standard_bar_median_stabilization_small_partial_bar(self):
        """Bar yang mengecil drastis (<= 20px) akibat terhalang ikan harus tetap distabilkan jika median valid."""
        gv = GameVision()
        gv.standard_bar_widths = [180, 180, 180, 180, 180]

        # Frame di mana hanya 15px bar putih terlihat
        bar_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        bar_frame[18:46, 200:215] = (241, 241, 241)

        info = gv.detect_bar_and_fish(bar_frame, special_rod="None")
        self.assertTrue(info["bar_found"], "Bar 15px harus tetap ditemukan via stabilisasi median")
        bw = info["bar_right"] - info["bar_left"] + 1
        self.assertGreaterEqual(bw, 170, f"Lebar bar harus dipulihkan ke median, didapat: {bw}px")

    def test_standard_bar_coasting_lifecycle_on_empty_and_noise_frames(self):
        """Saat bar drop atau tertutup noise (<20px), coasting 1-5 frame harus aktif dan berakhir di frame 6."""
        gv = GameVision()
        gv.last_std_bar_l = 200
        gv.last_std_bar_r = 380
        gv.last_std_bar_age = 0
        gv.last_fish_x = 290

        # Frame dengan noise kecil 5px (yang sebelumnya memotong dan mematikan coasting)
        noise_frame = np.zeros((46, 762, 3), dtype=np.uint8)
        noise_frame[18:46, 500:505] = (241, 241, 241)

        for expected_age in range(1, 6):
            res = gv.detect_bar_and_fish(noise_frame, special_rod="None")
            self.assertTrue(res["bar_found"], f"Bar standard harus coasting pada frame noise {expected_age}")
            self.assertEqual(res["bar_left"], 200)
            self.assertEqual(res["bar_right"], 380)
            self.assertEqual(gv.last_std_bar_age, expected_age)
            self.assertTrue(res["fish_found"])
            self.assertEqual(res["fish_x"], 290)

        # Frame 6: coasting berakhir
        res_expired = gv.detect_bar_and_fish(noise_frame, special_rod="None")
        self.assertFalse(res_expired["bar_found"], "Coasting bar standard harus berakhir setelah frame 5")
        self.assertFalse(res_expired["fish_found"])
        self.assertIsNone(gv.last_std_bar_l)


class TestShiftLockAndPauseMenuSafety(unittest.TestCase):
    def test_ensure_safe_cast_cursor_skips_warp_inside_playfield(self):
        from fischflow.core.controller import ensure_safe_cast_cursor

        class _DummyMouse:
            def __init__(self, pos):
                self._pos = pos
                self.set_calls = []

            @property
            def position(self):
                return self._pos

            @position.setter
            def position(self, val):
                self.set_calls.append(val)
                self._pos = val

        config.update_resolution(1920, 1080)
        # Di dalam area aman playfield (misal kursor normal atau ShiftLock) -> tidak boleh warp!
        m_safe = _DummyMouse((1265, 629))
        self.assertFalse(ensure_safe_cast_cursor(m_safe))
        self.assertEqual(m_safe.set_calls, [])

        m_center = _DummyMouse((960, 540))
        self.assertFalse(ensure_safe_cast_cursor(m_center))
        self.assertEqual(m_center.set_calls, [])

        # Di luar area aman (top bar / di atas hotbar) -> pindah sekali ke CAST_POS
        m_top = _DummyMouse((200, 40))
        self.assertTrue(ensure_safe_cast_cursor(m_top))
        self.assertEqual(m_top.set_calls, [(config.CAST_POS_X, config.CAST_POS_Y)])

    def test_pause_menu_and_hotbar_slot1_detection(self):
        gv = GameVision()
        f_norm = np.full((1080, 1920, 3), (85, 95, 110), dtype=np.uint8)
        self.assertFalse(gv.is_pause_menu_open(f_norm))
        self.assertFalse(gv.is_hotbar_slot_equipped(1, f_norm))

        # Simulasi Menu Escape Roblox terbuka (RGB)
        f_esc = np.full((1080, 1920, 3), (36, 36, 38), dtype=np.uint8)
        f_esc[1004:1010, 1104:1354] = (235, 235, 235)  # garis batas atas putih tombol
        f_esc[1013:1058, 1113:1344] = (30, 55, 145)    # tombol biru Resume/Lanjutkan (RGB)
        self.assertTrue(gv.is_pause_menu_open(f_esc))

        # Simulasi Slot 1 hotbar memiliki bingkai putih aktif
        f_hot = np.full((1080, 1920, 3), (25, 25, 30), dtype=np.uint8)
        f_hot[1008:1016, 650:718] = (240, 240, 240)
        self.assertTrue(gv.is_hotbar_slot_equipped(1, f_hot))

    def test_cli_skips_esc_when_pause_menu_closed_and_skips_unequip_on_init(self):
        from pynput.keyboard import Key
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        cli = FischFlowCLI()
        try:
            keys = []
            cli.kb_ctrl.press = lambda k: keys.append(('press', k))
            cli.kb_ctrl.release = lambda k: keys.append(('release', k))
            cli.mouse_ctrl.position = (960, 540)
            cli.mouse_ctrl.click = lambda *a, **kw: None
            cli.mouse_ctrl.release = lambda *a, **kw: None

            # 1. Pause menu tertutup & Slot 1 sudah aktif -> tidak boleh tekan ESC maupun toggle slot 1!
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.is_hotbar_slot_equipped = lambda *a, **kw: True
            cli.initial_equip_rod()
            self.assertEqual(keys, [])

            cli.vision.is_hotbar_slot_equipped = lambda *a, **kw: False
            cli.force_unstick_recovery()
            self.assertNotIn(('press', Key.esc), keys, "Tidak boleh menekan Key.esc jika menu pause tertutup")

            # 2. Pause menu benar-benar terbuka -> force_unstick_recovery menekan Key.esc untuk menutup
            keys.clear()
            cli.vision.is_pause_menu_open = lambda *a, **kw: True
            cli.force_unstick_recovery()
            self.assertIn(('press', Key.esc), keys)
        finally:
            cli.stop()
            cli.vision.close()
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


if __name__ == "__main__":
    unittest.main()

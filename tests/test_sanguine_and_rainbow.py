"""
Unit test suite untuk dua profil joran khusus baru:
1. Sanguine Spire (`Sanguine Spire`): bar merah darah/crimson, slider pill outline terang,
   deteksi luar bar & chevron atas, anti-shrink, coasting, penolakan tooltip & batu cokelat.
2. Rainbow Cluster (`Rainbow Cluster`): bar gradien pastel rainbow, slider putih & ikon pelangi atas,
   anti-shrink, coasting, penolakan salju/progress bar tipis.
3. Integrasi penuh config, CLI (`--sanguine`, `--rainbow`), GUI combo box, ScreenOverlay / BarOverlay,
   serta ReelController steering.
"""

import os
import sys
import time
import unittest
import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.vision import GameVision
from fischflow.core.controller import ReelController
from main import resolve_cli_rod

USER_UPLOAD_DIR = "/home/df/.gemini/antigravity-cli/brain/007f3528-5751-4ca5-8d19-743e8843c151/.user_uploaded"
SANGUINE_IMG = os.path.join(USER_UPLOAD_DIR, "uploaded_media_0_1795659744850.png")
RAINBOW_IMG = os.path.join(USER_UPLOAD_DIR, "uploaded_media_1_1795659744850.png")


class TestSanguineSpireProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()

    def _make_sanguine_frame(self, bar_l=240, bar_r=500, fish_x=370, include_progress=True):
        """Membuat frame sintetis 90x762 ala Sanguine Spire lengkap dengan track gelap & progress bar merah."""
        frame = np.full((90, 762, 3), (12, 14, 16), dtype=np.uint8)
        frame[20:48, :] = (10, 11, 13)  # track gelap
        # Gradien bar crimson Sanguine (seperti screenshot asli R=35..80, G<=4, B<=4)
        frame[20:48, bar_l:bar_r + 1] = (52, 1, 2)
        if bar_r - bar_l > 30:
            frame[20:48, bar_l + 6:bar_l + 24] = (76, 1, 4)
        # Slider ikan pill vertikal dengan outline terang pinkish-white & tengah merah gelap
        if fish_x >= 0:
            fl = max(0, fish_x - 3)
            fr = min(761, fish_x + 3)
            frame[19:49, fl:fl + 2] = (78, 36, 39)
            frame[19:49, fr - 1:fr + 1] = (78, 36, 39)
            if fr - fl >= 3:
                frame[19:49, fl + 2:fr - 1] = (48, 8, 10)
            # Chevron crimson di atas bar
            frame[4:12, max(0, fish_x - 2):min(762, fish_x + 3)] = (45, 8, 12)
        if include_progress:
            # Progress bar merah tipis di bawah (tidak boleh membajak band utama)
            frame[78:83, 180:620] = (75, 18, 18)
        return frame

    def test_detects_bar_and_inside_fish(self):
        f = self._make_sanguine_frame(bar_l=244, bar_r=502, fish_x=376)
        res = self.gv.detect_bar_and_fish(f, special_rod="Sanguine Spire")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 244, delta=3)
        self.assertAlmostEqual(res["bar_right"], 502, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 376, delta=3)
        self.assertEqual(res["special_rod"], "Sanguine Spire")

    def test_detects_fish_outside_crimson_bar(self):
        f = self._make_sanguine_frame(bar_l=240, bar_r=500, fish_x=110)
        res = self.gv.detect_bar_and_fish(f, special_rod="Sanguine Spire")
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 240, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 110, delta=3)

    def test_rejects_brown_rock_false_positive_without_dark_track(self):
        """Batu cokelat kemerahan di peta (72, 48, 42) tanpa bar/track gelap tidak boleh memicu Sanguine."""
        f_rock = np.full((90, 762, 3), (72, 48, 42), dtype=np.uint8)
        res = self.gv.detect_bar_and_fish(f_rock, special_rod="Sanguine Spire")
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["active"])

    def test_bar_and_fish_coasting_for_5_frames(self):
        f_ok = self._make_sanguine_frame(bar_l=240, bar_r=500, fish_x=370)
        r0 = self.gv.detect_bar_and_fish(f_ok, special_rod="Sanguine Spire")
        self.assertTrue(r0["bar_found"])

        f_empty = np.full((90, 762, 3), (12, 14, 16), dtype=np.uint8)
        for _ in range(5):
            rc = self.gv.detect_bar_and_fish(f_empty, special_rod="Sanguine Spire")
            self.assertTrue(rc["bar_found"])
            self.assertTrue(rc["fish_found"])
        rexp = self.gv.detect_bar_and_fish(f_empty, special_rod="Sanguine Spire")
        self.assertFalse(rexp["bar_found"])

    @unittest.skipUnless(os.path.exists(SANGUINE_IMG), "Screenshot Sanguine Spire tidak ditemukan")
    def test_matches_real_sanguine_screenshot(self):
        raw = cv2.cvtColor(cv2.imread(SANGUINE_IMG), cv2.COLOR_BGR2RGB)
        up = cv2.resize(raw, (raw.shape[1] * 3, raw.shape[0] * 3), interpolation=cv2.INTER_LINEAR)
        for frame, scale in [(raw, 1), (up, 3)]:
            gv = GameVision()
            res = gv.detect_bar_and_fish(frame, special_rod="Sanguine Spire")
            self.assertTrue(res["bar_found"], f"Sanguine scale={scale}x gagal mendeteksi bar")
            self.assertTrue(res["fish_found"], f"Sanguine scale={scale}x gagal mendeteksi ikan")
            self.assertAlmostEqual(res["bar_left"], 81 * scale, delta=4 * scale)
            self.assertAlmostEqual(res["bar_right"], 167 * scale, delta=4 * scale)
            self.assertAlmostEqual(res["fish_x"], 125 * scale, delta=4 * scale)


class TestRainbowClusterProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()

    def _make_rainbow_frame(self, bar_l=294, bar_r=457, fish_x=376, hide_inside_slider=False):
        """Membuat frame sintetis 90x762 ala Rainbow Cluster (gradien pastel + slider putih + ikon ikan atas)."""
        frame = np.full((90, 762, 3), (14, 15, 16), dtype=np.uint8)
        frame[24:52, :] = (19, 21, 22)
        bw = max(1, bar_r - bar_l + 1)
        # Gradien pastel kiri -> kanan: koral -> kuning -> hijau -> biru -> ungu
        palette = np.array([
            [237, 144, 141],
            [229, 175, 141],
            [215, 232, 172],
            [178, 220, 227],
            [160, 205, 251],
            [147, 129, 199],
        ], dtype=np.uint8)
        for col in range(bar_l, bar_r + 1):
            t = (col - bar_l) / max(1, bw - 1)
            idx = min(len(palette) - 1, int(t * len(palette)))
            frame[24:52, col] = palette[idx]

        if fish_x >= 0:
            # Ikon ikan pelangi mengambang di atas bar
            frame[4:16, max(0, fish_x - 6):min(762, fish_x + 7)] = (225, 249, 205)
            # Slider putih vertikal di dalam/luar bar
            if not hide_inside_slider:
                frame[22:54, max(0, fish_x - 2):min(762, fish_x + 3)] = (232, 236, 228)

        # Progress bar pastel tipis di bawah
        frame[78:82, 200:540] = (180, 200, 210)
        return frame

    def test_detects_pastel_gradient_bar_without_shrinking_and_tracks_fish(self):
        f = self._make_rainbow_frame(bar_l=294, bar_r=457, fish_x=376)
        res = self.gv.detect_bar_and_fish(f, special_rod="Rainbow Cluster")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 294, delta=3)
        self.assertAlmostEqual(res["bar_right"], 457, delta=3)
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 376, delta=4)
        self.assertEqual(res["special_rod"], "Rainbow Cluster")

    def test_top_floating_rainbow_fish_fallback_and_outside_bar(self):
        # Uji ikon ikan atas saat slider dalam bar tertutup / saat ikan keluar ke kiri bar
        f_hid = self._make_rainbow_frame(bar_l=294, bar_r=457, fish_x=350, hide_inside_slider=True)
        r_hid = self.gv.detect_bar_and_fish(f_hid, special_rod="Rainbow Cluster")
        self.assertTrue(r_hid["fish_found"])
        self.assertAlmostEqual(r_hid["fish_x"], 350, delta=4)

        self.gv.reset()
        f_out = self._make_rainbow_frame(bar_l=320, bar_r=480, fish_x=180)
        r_out = self.gv.detect_bar_and_fish(f_out, special_rod="Rainbow Cluster")
        self.assertTrue(r_out["bar_found"])
        self.assertTrue(r_out["fish_found"])
        self.assertAlmostEqual(r_out["fish_x"], 180, delta=4)

    def test_rejects_bright_snow_tooltip_without_dark_track(self):
        """Salju / UI putih terang di seluruh crop tanpa track gelap tidak boleh mengunci Rainbow Cluster."""
        f_snow = np.full((90, 762, 3), (215, 222, 232), dtype=np.uint8)
        res = self.gv.detect_bar_and_fish(f_snow, special_rod="Rainbow Cluster")
        self.assertFalse(res["bar_found"])

    def test_rejects_grass_tooltip_and_strips_outer_glow_rows_on_shift(self):
        """Rumput hijau + lingkaran sihir + bayangan tipis tidak boleh stuck sebagai minigame, dan glow luar track tidak boleh melebarkan bar."""
        rng = np.random.default_rng(7)
        f_grass = np.zeros((90, 762, 3), dtype=np.uint8)
        f_grass[:, :] = (165, 192, 128)  # highlight rumput hijau kekuningan cerah
        # Tambahkan bayangan rumput gelap tipis/putus-putus (<70 col dark contiguous) & teks ungu tooltip
        f_grass[:, 30:75] = (48, 52, 42)
        f_grass[26:40, 120:260] = (176, 145, 235)
        noise = rng.integers(-6, 7, size=f_grass.shape, dtype=np.int16)
        f_grass = np.clip(f_grass.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        res_g = self.gv.detect_bar_and_fish(f_grass, special_rod="Rainbow Cluster")
        self.assertFalse(res_g["bar_found"])
        self.assertFalse(res_g["active"])

        # Simulasikan frame bar asli lalu frame bergeser ke atas dengan baris glow putih/rumput di pinggir track
        f1 = self._make_rainbow_frame(bar_l=260, bar_r=500, fish_x=380)
        f1[18:24, :] = (205, 225, 190)
        f1[52:60, :] = (205, 225, 190)
        r1 = self.gv.detect_bar_and_fish(f1, special_rod="Rainbow Cluster")
        self.assertTrue(r1["bar_found"])
        self.assertAlmostEqual(r1["bar_right"] - r1["bar_left"], 240, delta=6)

        # Geser bar ke atas agar cached band menyentuh pinggir glow
        f2 = np.full((90, 762, 3), (205, 225, 190), dtype=np.uint8)
        f2[18:46, :] = f1[24:52, :]
        r2 = self.gv.detect_bar_and_fish(f2, special_rod="Rainbow Cluster")
        self.assertTrue(r2["bar_found"])
        self.assertAlmostEqual(r2["bar_left"], 260, delta=4)
        self.assertAlmostEqual(r2["bar_right"], 500, delta=4)

    def test_rejects_post_catch_bait_tooltip_text_over_dark_night_stone(self):
        """Teks 'Current Bait' / tooltip enchant di atas batu malam gelap setelah catch tidak boleh membuat Rainbow Cluster stuck."""
        # Simulasi frame minigame aktif terlebih dahulu (warm state: med_w ~ 216, bar_l != None)
        self.gv.reset()
        f_act = self._make_rainbow_frame(bar_l=275, bar_r=491, fish_x=380)
        r_act = self.gv.detect_bar_and_fish(f_act, special_rod="Rainbow Cluster")
        self.assertTrue(r_act["bar_found"])

        # Setelah minigame berakhir: batu malam gelap (<65) memenuhi seluruh 90px & tooltip teks putih/kuning muncul di y=48..60
        f_post = np.full((90, 762, 3), (38, 40, 52), dtype=np.uint8)
        for x in range(254, 508, 12):
            f_post[50:60, x:x + 4] = (230, 230, 230)  # garis huruf tipis (~10px tinggi, fill ~33% dengan spasi antar kata)
            f_post[66:73, x:x + 5] = (240, 210, 80)

        # Harus coast maksimal 5 frame lalu berhenti (tidak reset bar_age=0 selamanya!)
        for _ in range(5):
            self.gv.detect_bar_and_fish(f_post, special_rod="Rainbow Cluster")
        r_done = self.gv.detect_bar_and_fish(f_post, special_rod="Rainbow Cluster")
        self.assertFalse(r_done["active"], "Tooltip pasca-tangkap tidak boleh menahan active=True")
        self.assertFalse(r_done["bar_found"], "Tooltip pasca-tangkap tidak boleh memicu bar palsu")

    @unittest.skipUnless(os.path.exists(RAINBOW_IMG), "Screenshot Rainbow Cluster tidak ditemukan")
    def test_matches_real_rainbow_screenshot(self):
        raw = cv2.cvtColor(cv2.imread(RAINBOW_IMG), cv2.COLOR_BGR2RGB)
        up = cv2.resize(raw, (raw.shape[1] * 3, raw.shape[0] * 3), interpolation=cv2.INTER_LINEAR)
        for frame, scale in [(raw, 1), (up, 3)]:
            gv = GameVision()
            res = gv.detect_bar_and_fish(frame, special_rod="Rainbow Cluster")
            self.assertTrue(res["bar_found"], f"Rainbow scale={scale}x gagal mendeteksi bar")
            self.assertTrue(res["fish_found"], f"Rainbow scale={scale}x gagal mendeteksi ikan")
            self.assertAlmostEqual(res["bar_left"], 98 * scale, delta=4 * scale)
            self.assertAlmostEqual(res["bar_right"], 152 * scale, delta=4 * scale)
            self.assertAlmostEqual(res["fish_x"], 125 * scale, delta=4 * scale)


class TestSanguineAndRainbowIntegration(unittest.TestCase):
    def test_controller_uses_custom_stopping_multipliers(self):
        self.assertAlmostEqual(config.SANGUINE_STOPPING_DISTANCE_MULTIPLIER, 2.0)
        self.assertAlmostEqual(config.RAINBOW_STOPPING_DISTANCE_MULTIPLIER, 2.4)

        for rod in ("Sanguine Spire", "Rainbow Cluster"):
            ctrl = ReelController()
            ctrl.update(bar_center=220, fish_x=420, frame_width=762, bar_left=140, bar_right=300, special_rod=rod)
            self.assertTrue(ctrl.is_holding, f"{rod} harus menahan klik saat mengejar ikan ke kanan")
            ctrl.prev_time = time.perf_counter() - 0.02
            ctrl.update(bar_center=500, fish_x=220, frame_width=762, bar_left=420, bar_right=580, special_rod=rod)
            self.assertFalse(ctrl.is_holding, f"{rod} harus melepas klik saat bar melewati ikan ke kanan")

    def test_overlay_and_gui_and_cli_integration(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QPainter, QImage
        from fischflow.ui.main_window import MainWindow
        from fischflow.ui.overlay import BarOverlay

        orig_argv = list(sys.argv)
        orig_rod = getattr(config, 'SPECIAL_ROD', 'None')
        try:
            sys.argv = ["main.py", "--sanguine"]
            self.assertEqual(resolve_cli_rod(), "Sanguine Spire")
            sys.argv = ["main.py", "--rod", "sanguine"]
            self.assertEqual(resolve_cli_rod(), "Sanguine Spire")
            sys.argv = ["main.py", "--rainbow"]
            self.assertEqual(resolve_cli_rod(), "Rainbow Cluster")
            sys.argv = ["main.py", "--rod=cluster"]
            self.assertEqual(resolve_cli_rod(), "Rainbow Cluster")
        finally:
            sys.argv = orig_argv
            config.SPECIAL_ROD = orig_rod

        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        _app = QApplication.instance() or QApplication(sys.argv)
        ov = BarOverlay()
        config.SPECIAL_ROD = "Sanguine Spire"
        win = MainWindow()
        try:
            items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            self.assertTrue(any("Sanguine Spire" in s for s in items))
            self.assertTrue(any("Rainbow Cluster" in s for s in items))
            self.assertIn("Sanguine", win.combo_rod.currentText())

            idx_rb = next((i for i, t in enumerate(items) if "rainbow" in t.lower()), -1)
            self.assertGreaterEqual(idx_rb, 0)
            win.combo_rod.setCurrentIndex(idx_rb)
            self.assertEqual(win.worker.special_rod, "Rainbow Cluster")

            for rod in ("Sanguine Spire", "Rainbow Cluster"):
                ov.set_special_rod(rod)
                ov.update_vision({
                    "active": True, "bar_found": True,
                    "bar_left": 240, "bar_right": 500, "bar_center": 370,
                    "fish_found": True, "fish_x": 376, "frame_width": 762,
                    "special_rod": rod,
                })
                img = QImage(ov.size(), QImage.Format_ARGB32)
                img.fill(0)
                p = QPainter(img)
                ov.render(p)
                p.end()
                self.assertFalse(img.isNull())
        finally:
            win.close()
            ov.close()
            config.SPECIAL_ROD = orig_rod
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


if __name__ == "__main__":
    unittest.main()

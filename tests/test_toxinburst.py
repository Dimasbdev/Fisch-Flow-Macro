"""
Unit test suite untuk profil joran khusus Toxinburst:
1. Deteksi bar multi-state: putih normal (241,241,241), ungu neon toxic burst (~155,62,242 / 125,65,147),
   dan bar translusen cokelat/tinted di atas pasir atau rumput tanpa kehilangan tracking.
2. Penolakan latar UI terang / batu abu-abu / aura ungu progress bar di luar track gelap, serta coasting.
3. Integrasi penuh config, CLI (--toxinburst / --toxin / --rod toxinburst), GUI combo box, Overlay & ReelController.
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
from fischflow.vision import GameVision
from fischflow.core.controller import ReelController
from main import resolve_cli_rod


class TestToxinburstProfile(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision()

    def _make_toxinburst_frame(self, bar_l=270, bar_r=486, fish_x=378, bar_color=(241, 241, 241), add_progress_burst=True):
        """Membuat frame sintetis 90x762 Toxinburst dengan track gelap & progress bar ungu di bawah."""
        frame = np.full((90, 762, 3), (75, 84, 82), dtype=np.uint8)
        frame[17:48, :] = (29, 31, 30)  # track gelap
        frame[17:48, bar_l:bar_r + 1] = bar_color
        if bar_r - bar_l > 40:
            # Panah abu-abu di dalam bar
            frame[27:39, bar_l + 20:bar_l + 26] = (131, 131, 131)
            frame[27:39, bar_r - 25:bar_r - 19] = (131, 131, 131)
        if fish_x >= 0:
            frame[15:50, max(0, fish_x - 3):min(762, fish_x + 4)] = (67, 75, 91)
        if add_progress_burst:
            frame[78:86, 170:360] = (159, 62, 255)
        return frame

    def test_detects_all_three_bar_states_and_tracks_fish(self):
        states = [
            ("white", (241, 241, 241), 270, 486, 378),
            ("neon_purple_burst", (155, 62, 242), 210, 426, 330),
            ("dim_purple_burst", (125, 65, 147), 424, 640, 520),
            ("brown_translucent", (82, 58, 50), 320, 536, 260),
            ("rose_translucent", (82, 42, 43), 300, 516, 400),
            ("lavender_burst", (218, 190, 245), 250, 466, 360),
            ("tinted_grass_translucent", (77, 99, 72), 388, 604, 658),
            ("tinted_sand_translucent", (79, 78, 61), 16, 232, 260),
        ]
        for label, col, bl, br, fx in states:
            self.gv.reset()
            f = self._make_toxinburst_frame(bar_l=bl, bar_r=br, fish_x=fx, bar_color=col)
            res = self.gv.detect_bar_and_fish(f, special_rod="Toxinburst")
            self.assertTrue(res["active"], f"State {label} harus aktif")
            self.assertTrue(res["bar_found"], f"State {label} harus mendeteksi bar")
            self.assertAlmostEqual(res["bar_left"], bl, delta=4, msg=label)
            self.assertAlmostEqual(res["bar_right"], br, delta=4, msg=label)
            self.assertTrue(res["fish_found"], f"State {label} harus mendeteksi ikan")
            self.assertAlmostEqual(res["fish_x"], fx, delta=4, msg=label)
            self.assertEqual(res["special_rod"], "Toxinburst")

    def test_continuous_state_transition_without_loss(self):
        """Simulasi transisi putih -> toxic purple burst -> cokelat luar tanpa putus deteksi."""
        seq = [
            ((241, 241, 241), 272, 488, 380),
            ((155, 62, 242), 260, 476, 360),
            ((82, 58, 50), 250, 466, 210),
            ((77, 99, 72), 240, 456, 200),
            ((241, 241, 241), 220, 436, 230),
        ]
        for col, bl, br, fx in seq:
            f = self._make_toxinburst_frame(bar_l=bl, bar_r=br, fish_x=fx, bar_color=col)
            res = self.gv.detect_bar_and_fish(f, special_rod="Toxinburst")
            self.assertTrue(res["bar_found"])
            self.assertTrue(res["fish_found"])
            self.assertAlmostEqual(res["bar_left"], bl, delta=4)
            self.assertAlmostEqual(res["bar_right"], br, delta=4)

    def test_rejects_inactive_fog_rock_and_neutral_grey_noise(self):
        """Batu abu-abu / kabut tanpa track gelap tidak boleh memicu Toxinburst."""
        f_rock = np.full((90, 762, 3), (88, 99, 97), dtype=np.uint8)
        f_rock[78:86, 170:360] = (159, 62, 255)
        res = self.gv.detect_bar_and_fish(f_rock, special_rod="Toxinburst")
        self.assertFalse(res["bar_found"])
        self.assertFalse(res["active"])

        # Di dalam track gelap, noise batu abu-abu akromatik (<90) di ujung kanan tidak boleh menarik lebar bar
        f_real = self._make_toxinburst_frame(bar_l=272, bar_r=488, fish_x=380, bar_color=(241, 241, 241))
        f_real[17:48, 700:760] = (92, 95, 93)
        res2 = self.gv.detect_bar_and_fish(f_real, special_rod="Toxinburst")
        self.assertTrue(res2["bar_found"])
        self.assertLessEqual(res2["bar_right"] - res2["bar_left"], 230)

    def test_bar_and_fish_coasting_for_5_frames(self):
        f_ok = self._make_toxinburst_frame(bar_l=272, bar_r=488, fish_x=380, bar_color=(155, 62, 242))
        r0 = self.gv.detect_bar_and_fish(f_ok, special_rod="Toxinburst")
        self.assertTrue(r0["bar_found"])

        f_empty = np.full((90, 762, 3), (29, 31, 30), dtype=np.uint8)
        for _ in range(5):
            rc = self.gv.detect_bar_and_fish(f_empty, special_rod="Toxinburst")
            self.assertTrue(rc["bar_found"])
            self.assertTrue(rc["fish_found"])
        rexp = self.gv.detect_bar_and_fish(f_empty, special_rod="Toxinburst")
        self.assertFalse(rexp["bar_found"])

    def test_rejects_purple_striped_water_and_post_catch_clam_shadow(self):
        """Air bergaris ungu [90,68,159]/[15,15,26] dan bayangan kerang pasca-tangkap tidak boleh memicu Toxinburst."""
        f_water = np.zeros((90, 762, 3), dtype=np.uint8)
        for x in range(0, 762, 16):
            f_water[:, x:min(762, x + 8)] = (90, 68, 159)
            f_water[:, min(762, x + 8):min(762, x + 16)] = (15, 15, 26)
        # Tambahkan bayangan kerang gelap ~150px di tengah bawah seperti screenshot pasca-tangkap
        f_water[50:90, 305:455] = (32, 30, 35)
        res_idle = self.gv.detect_bar_and_fish(f_water, special_rod="Toxinburst")
        self.assertFalse(res_idle["active"])
        self.assertFalse(res_idle["bar_found"])

        # Saat minigame aktif di atas air bergaris ungu + glow ungu di baris bawah, lebar bar tetap ~217px (bukan 540px)
        f_active = f_water.copy()
        f_active[17:48, :] = (19, 17, 34)
        f_active[17:48, 81:298] = (80, 50, 46)
        f_active[17:48, 180:186] = (67, 75, 91)
        f_active[49:54, :] = (100, 75, 170)
        self.gv.reset()
        res_act = self.gv.detect_bar_and_fish(f_active, special_rod="Toxinburst")
        self.assertTrue(res_act["bar_found"])
        self.assertAlmostEqual(res_act["bar_left"], 81, delta=4)
        self.assertAlmostEqual(res_act["bar_right"], 297, delta=4)
        self.assertTrue(res_act["fish_found"])
        self.assertAlmostEqual(res_act["fish_x"], 182, delta=4)


class TestToxinburstIntegration(unittest.TestCase):
    def test_controller_cli_gui_and_overlay_integration(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QPainter, QImage
        from fischflow.ui.main_window import MainWindow
        from fischflow.ui.overlay import BarOverlay

        self.assertAlmostEqual(config.TOXINBURST_STOPPING_DISTANCE_MULTIPLIER, 2.2)
        ctrl = ReelController()
        ctrl.update(bar_center=220, fish_x=420, frame_width=762, bar_left=112, bar_right=328, special_rod="Toxinburst")
        self.assertTrue(ctrl.is_holding)
        ctrl.prev_time = time.perf_counter() - 0.02
        ctrl.update(bar_center=500, fish_x=220, frame_width=762, bar_left=392, bar_right=608, special_rod="Toxinburst")
        self.assertFalse(ctrl.is_holding)

        orig_argv = list(sys.argv)
        orig_rod = getattr(config, 'SPECIAL_ROD', 'None')
        try:
            sys.argv = ["main.py", "--toxinburst"]
            self.assertEqual(resolve_cli_rod(), "Toxinburst")
            sys.argv = ["main.py", "--toxin"]
            self.assertEqual(resolve_cli_rod(), "Toxinburst")
            sys.argv = ["main.py", "--rod", "toxinburst"]
            self.assertEqual(resolve_cli_rod(), "Toxinburst")
        finally:
            sys.argv = orig_argv
            config.SPECIAL_ROD = orig_rod

        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        _app = QApplication.instance() or QApplication(sys.argv)
        ov = BarOverlay()
        config.SPECIAL_ROD = "Toxinburst"
        win = MainWindow()
        try:
            items = [win.combo_rod.itemText(i) for i in range(win.combo_rod.count())]
            self.assertTrue(any("Toxinburst" in s for s in items))
            self.assertIn("Toxinburst", win.combo_rod.currentText())

            idx_tx = next((i for i, t in enumerate(items) if "toxinburst" in t.lower()), -1)
            self.assertGreaterEqual(idx_tx, 0)
            win.combo_rod.setCurrentIndex(idx_tx)
            self.assertEqual(win.worker.special_rod, "Toxinburst")

            ov.set_special_rod("Toxinburst")
            ov.update_vision({
                "active": True, "bar_found": True,
                "bar_left": 270, "bar_right": 486, "bar_center": 378,
                "fish_found": True, "fish_x": 380, "frame_width": 762,
                "special_rod": "Toxinburst",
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

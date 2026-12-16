"""
Unit test suite for FischFlow In-Game HUD & Minigame Bar Overlay (overlay.py).
Tests:
1. Overlay config (ENABLE_SCREEN_OVERLAY, OVERLAY_HUD_* geometry).
2. MiniHudOverlay (transparency/click-through flags, stopwatch, state, profile, rendering).
3. BarOverlay (flags, bar geometry, Standard, Tryhard, Astraeus, Bellona, Black Fairy rendering).
4. BarOverlay robustness & edge cases (negative coords, empty info, dt=0, missing keys).
5. ScreenOverlayManager (show/hide coordination, update_vision / update_stats / update_state routing).
6. GUI & BotWorker integration (chk_overlay toggle, sig_state emission).
"""

import os
import sys
import time
import unittest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPainter, QImage

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.ui.overlay import MiniHudOverlay, BarOverlay, ScreenOverlayManager

# Ensure QApplication instance exists for Qt widget tests
app = QApplication.instance()
if app is None:
    app = QApplication(sys.argv)


class TestOverlayConfig(unittest.TestCase):
    def test_default_config_values(self):
        self.assertTrue(hasattr(config, 'ENABLE_SCREEN_OVERLAY'))
        self.assertIsInstance(config.ENABLE_SCREEN_OVERLAY, bool)
        self.assertTrue(hasattr(config, 'OVERLAY_HUD_X'))
        self.assertTrue(hasattr(config, 'OVERLAY_HUD_Y'))
        self.assertTrue(hasattr(config, 'OVERLAY_HUD_WIDTH'))
        self.assertTrue(hasattr(config, 'OVERLAY_HUD_HEIGHT'))


class TestMiniHudOverlay(unittest.TestCase):
    def setUp(self):
        self.hud = MiniHudOverlay()

    def tearDown(self):
        self.hud.close()

    def test_window_flags_and_attributes(self):
        flags = self.hud.windowFlags()
        self.assertTrue(flags & Qt.WindowStaysOnTopHint)
        self.assertTrue(flags & Qt.FramelessWindowHint)
        self.assertTrue(flags & Qt.WindowTransparentForInput)

        self.assertTrue(self.hud.testAttribute(Qt.WA_TranslucentBackground))
        self.assertTrue(self.hud.testAttribute(Qt.WA_TransparentForMouseEvents))
        self.assertTrue(self.hud.testAttribute(Qt.WA_ShowWithoutActivating))

    def test_state_updates_and_colors(self):
        self.hud.update_state("Playing minigame")
        self.assertEqual(self.hud.state_text, "Playing minigame")
        self.assertEqual(self.hud.state_color, "#3fb950")

        self.hud.update_state("Fase Shake")
        self.assertEqual(self.hud.state_color, "#e0a030")

        self.hud.update_state("Casting")
        self.assertEqual(self.hud.state_color, "#e6e6e6")

        self.hud.update_state("Safety Pause")
        self.assertEqual(self.hud.state_color, "#e5534b")

        self.hud.update_state("Idle / Paused")
        self.assertEqual(self.hud.state_color, "#8a8a8a")

    def test_profile_updates(self):
        self.hud.update_profile("None")
        self.assertEqual(self.hud.profile_name, "Default")

        self.hud.update_profile("Black Fairy")
        self.assertEqual(self.hud.profile_name, "Black Fairy")

        self.hud.update_profile("Astraeus Serenade")
        self.assertEqual(self.hud.profile_name, "Astraeus Serenade")

    def test_stats_and_stopwatch(self):
        self.hud.update_stats(cycles=5, caught=4, lost=1)
        self.assertEqual(self.hud.caught_count, 4)
        self.assertEqual(self.hud.lost_count, 1)

        self.assertEqual(self.hud.format_runtime(), "0:00:00")
        self.hud.elapsed_seconds = 75
        self.assertEqual(self.hud.format_runtime(), "0:01:15")
        self.hud.elapsed_seconds = 3665
        self.assertEqual(self.hud.format_runtime(), "1:01:05")

        self.hud.reset_stats()
        self.assertEqual(self.hud.caught_count, 0)
        self.assertEqual(self.hud.lost_count, 0)
        self.assertEqual(self.hud.elapsed_seconds, 0)

    def test_running_toggle(self):
        self.hud.set_running(True)
        self.assertTrue(self.hud.is_running)
        self.assertIsNotNone(self.hud.last_tick_time)

        self.hud.set_running(False)
        self.assertFalse(self.hud.is_running)
        self.assertIsNone(self.hud.last_tick_time)

    def test_render_paint_event(self):
        img = QImage(self.hud.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        # Verify paintEvent does not raise an unhandled exception
        self.hud.update_state("Playing minigame")
        self.hud.update_profile("Black Fairy")
        self.hud.update_stats(10, 8, 2)
        self.hud.render(painter)
        painter.end()
        self.assertFalse(img.isNull())


class TestBarOverlay(unittest.TestCase):
    def setUp(self):
        self.bar = BarOverlay()

    def tearDown(self):
        self.bar.close()

    def test_window_flags_and_attributes(self):
        flags = self.bar.windowFlags()
        self.assertTrue(flags & Qt.WindowStaysOnTopHint)
        self.assertTrue(flags & Qt.FramelessWindowHint)
        self.assertTrue(flags & Qt.WindowTransparentForInput)

        self.assertTrue(self.bar.testAttribute(Qt.WA_TranslucentBackground))
        self.assertTrue(self.bar.testAttribute(Qt.WA_TransparentForMouseEvents))
        self.assertTrue(self.bar.testAttribute(Qt.WA_ShowWithoutActivating))

    def test_geometry_covers_screen_bar(self):
        self.assertEqual(self.bar.width(), getattr(config, 'SCREEN_WIDTH', 1920))
        self.assertGreater(self.bar.height(), getattr(config, 'BAR_HEIGHT', 28))
        self.assertGreater(self.bar.bar_y_offset, 0)

    def test_paint_inactive_clean(self):
        # When minigame is inactive, render must not error
        self.bar.update_vision({
            "active": False,
            "bar_found": False,
            "fish_found": False
        })
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()

    def test_paint_standard_rod(self):
        self.bar.set_special_rod("None")
        info = {
            "active": True,
            "bar_found": True,
            "bar_left": 200,
            "bar_right": 350,
            "bar_center": 275,
            "fish_found": True,
            "fish_x": 280,
            "frame_width": 762,
            "special_rod": "None"
        }
        self.bar.update_vision(info)
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()

    def test_paint_tryhard_rod(self):
        self.bar.set_special_rod("Tryhard Rod")
        info = {
            "active": True,
            "bar_found": True,
            "bar_left": 150,
            "bar_right": 210,
            "bar_center": 180,
            "fish_found": True,
            "fish_x": 185,
            "frame_width": 762,
            "special_rod": "Tryhard Rod"
        }
        self.bar.update_vision(info)
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()

    def test_paint_astraeus_serenade(self):
        self.bar.set_special_rod("Astraeus Serenade")
        info = {
            "active": True,
            "bar_found": True,
            "bar_left": 180,
            "bar_right": 320,
            "bar_center": 250,
            "fish_found": True,
            "fish_x": 255,
            "frame_width": 762,
            "special_rod": "Astraeus Serenade"
        }
        self.bar.update_vision(info)
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()

    def test_paint_black_fairy(self):
        self.bar.set_special_rod("Black Fairy")
        info = {
            "active": True,
            "bar_found": True,
            "bar_left": 200,
            "bar_right": 360,
            "bar_center": 280,
            "fish_found": True,
            "fish_x": 280,
            "fairy_active": True,
            "star_x": 381,
            "star_y": 15,
            "needle_x": 370,
            "fairy_done": 1,
            "fairy_key": "SHIFT",
            "frame_width": 762,
            "special_rod": "Black Fairy"
        }
        self.bar.update_vision(info)
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()

    def test_paint_bellona_waraxe(self):
        self.bar.set_special_rod("Bellona's Waraxe")
        info = {
            "active": True,
            "special_rod": "Bellona's Waraxe",
            "frame_width": 1728,
            "bel_res": 2,
            "side1": {
                "bar_found": True,
                "bar_left": 120,
                "bar_right": 260,
                "fish_x": 180
            },
            "side2": {
                "bar_found": True,
                "bar_left": 980,
                "bar_right": 1120,
                "fish_x": 1050
            }
        }
        self.bar.update_vision(info)
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()

    def test_robustness_negative_and_extreme_values(self):
        # Test stability when receiving malformed / extreme boundary vision values
        info = {
            "active": True,
            "bar_found": True,
            "bar_left": -999,
            "bar_right": -100,
            "fish_x": -50,
            "target_x": -1,
            "needle_x": None,
            "star_x": -10,
            "frame_width": 0
        }
        self.bar.update_vision(info)
        img = QImage(self.bar.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        self.bar.render(painter)
        painter.end()


class TestScreenOverlayManager(unittest.TestCase):
    def setUp(self):
        self.manager = ScreenOverlayManager()

    def tearDown(self):
        self.manager.close()

    def test_initialization(self):
        self.assertIsNotNone(self.manager.hud)
        self.assertIsNotNone(self.manager.bar)
        self.assertIsInstance(self.manager.is_enabled, bool)

    def test_toggle_enabled(self):
        self.manager.set_hud_enabled(False)
        self.assertFalse(self.manager.is_enabled)
        self.assertFalse(config.ENABLE_SCREEN_OVERLAY)
        self.assertFalse(self.manager.hud.isVisible())
        # Bar remains independent of Mini HUD
        self.assertTrue(self.manager.bar.isVisible())

        self.manager.set_hud_enabled(True)
        self.assertTrue(self.manager.is_enabled)
        self.assertTrue(config.ENABLE_SCREEN_OVERLAY)
        self.assertTrue(self.manager.hud.isVisible())
        self.assertTrue(self.manager.bar.isVisible())

    def test_update_dispatch(self):
        self.manager.set_enabled(True)
        self.manager.update_state("Fase Shake")
        self.assertEqual(self.manager.hud.state_text, "Fase Shake")

        self.manager.update_status("RUNNING", "#00e676")
        self.assertTrue(self.manager.hud.is_running)

        self.manager.update_stats(3, 2, 1)
        self.assertEqual(self.manager.hud.caught_count, 2)
        self.assertEqual(self.manager.hud.lost_count, 1)

        self.manager.set_special_rod("Black Fairy")
        self.assertEqual(self.manager.hud.profile_name, "Black Fairy")
        self.assertEqual(self.manager.bar.special_rod, "Black Fairy")

        self.manager.update_status("PAUSED", "#ffb300")
        self.assertFalse(self.manager.hud.is_running)

    def test_pause_and_state_change_clears_stale_bar_tracking(self):
        """Verify that pausing or switching phases clears stale bar tracking."""
        self.manager.set_enabled(True)
        # 1. Simulate active minigame
        self.manager.update_vision({
            "active": True,
            "bar_found": True,
            "bar_left": 100,
            "bar_right": 250,
            "bar_center": 175,
            "fish_found": True,
            "fish_x": 180,
            "frame_width": 762
        })
        self.assertTrue(self.manager.bar.info.get("active"))

        # 2. User presses pause (F5) -> bar cleared and queued stale vision updates ignored
        self.manager.update_status("PAUSED", "#ffb300")
        self.assertEqual(self.manager.bar.info, {}, "Bar overlay must clear visual tracking when paused")
        self.manager.update_vision({"active": True, "bar_found": True, "bar_left": 100, "bar_right": 250, "fish_x": 180})
        self.assertEqual(self.manager.bar.info, {}, "Stale vision signals while PAUSED must not redraw bar overlay")

        # 3. Macro resumes RUNNING, minigame activates, then enters Restarting phase
        self.manager.update_status("RUNNING", "#00e676")
        self.manager.update_vision({"active": True, "bar_found": True, "bar_left": 100, "bar_right": 200, "fish_x": 150})
        self.assertTrue(self.manager.bar.info.get("active"))
        self.manager.update_state("Restarting")
        self.assertEqual(self.manager.bar.info, {}, "Bar overlay must clear visual tracking during Restarting phase")

        # 4. Enter Casting phase
        self.manager.update_vision({"active": True, "bar_found": True, "bar_left": 100, "bar_right": 200, "fish_x": 150})
        self.manager.update_state("Casting")
        self.assertEqual(self.manager.bar.info, {}, "Bar overlay must clear visual tracking during Casting phase")

    def test_set_special_rod_clears_stale_data(self):
        """Switching rod profiles must clear cached visual tracking state."""
        self.manager.update_vision({"active": True, "bar_found": True, "bar_left": 100, "bar_right": 200, "fish_x": 150})
        self.manager.set_special_rod("Bellona's Waraxe")
        self.assertEqual(self.manager.bar.info, {})
        self.assertEqual(self.manager.bar.special_rod, "Bellona's Waraxe")

    def test_hud_timer_stops_on_close(self):
        hud = MiniHudOverlay()
        self.assertTrue(hud.timer.isActive())
        hud.close()
        self.assertFalse(hud.timer.isActive())

    def test_fps_smoothing_gap_protection(self):
        """Verify inter-minigame gaps do not collapse smoothed FPS toward 0."""
        self.manager.bar.fps = 60.0
        self.manager.bar.last_frame_time = time.time() - 2.0  # 2-second idle gap
        self.manager.update_vision({"active": True, "bar_found": True, "bar_left": 100, "bar_right": 200, "fish_x": 150})
        self.assertGreater(self.manager.bar.fps, 40.0, "Smoothed FPS must not plummet due to inter-minigame gaps")


class TestGuiIntegration(unittest.TestCase):
    def setUp(self):
        self._orig_res = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)

    def tearDown(self):
        config.update_screen_resolution(*self._orig_res)

    def test_bot_worker_has_sig_state(self):
        from fischflow.ui.main_window import BotWorker
        worker = BotWorker()
        self.assertTrue(hasattr(worker, 'sig_state'))
        self.assertTrue(hasattr(worker, 'set_state'))
        self.assertEqual(worker.state, "Idle / Paused")

        state_recorder = []
        worker.sig_state.connect(lambda s: state_recorder.append(s))
        worker.set_state("Casting")
        self.assertEqual(worker.state, "Casting")
        self.assertIn("Casting", state_recorder)

    def test_toggle_hud_and_bar_overlay_independently(self):
        orig_screen = config.ENABLE_SCREEN_OVERLAY
        orig_bar = config.ENABLE_BAR_OVERLAY
        manager = ScreenOverlayManager()
        try:
            # 1. Mini HUD ON, Floating Bar OFF
            manager.set_hud_enabled(True)
            manager.set_bar_enabled(False)
            self.assertTrue(config.ENABLE_SCREEN_OVERLAY)
            self.assertFalse(config.ENABLE_BAR_OVERLAY)
            self.assertTrue(manager.hud.isVisible())
            self.assertFalse(manager.bar.isVisible())

            # 2. Mini HUD OFF, Floating Bar ON -> Bar must still display & update vision!
            manager.set_hud_enabled(False)
            manager.set_bar_enabled(True)
            self.assertFalse(config.ENABLE_SCREEN_OVERLAY)
            self.assertTrue(config.ENABLE_BAR_OVERLAY)
            self.assertFalse(manager.hud.isVisible())
            self.assertTrue(manager.bar.isVisible())
            manager.update_status("RUNNING", "#10b981")
            manager.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 100,
                "bar_right": 250,
                "bar_center": 175,
                "fish_found": True,
                "fish_x": 160,
                "fps": 60.0,
            })
            self.assertTrue(manager.bar.info.get("active", False))
        finally:
            manager.set_hud_enabled(orig_screen)
            manager.set_bar_enabled(orig_bar)
            manager.close()

    def test_main_window_has_overlay_controls(self):
        import os
        import tempfile
        from fischflow.app import settings as settings_manager
        from fischflow.ui.main_window import MainWindow

        orig = settings_manager.snapshot_config()
        win = MainWindow(persist_settings=False)
        try:
            self.assertTrue(hasattr(win, 'overlay_manager'))
            self.assertTrue(hasattr(win, 'chk_overlay'))
            self.assertTrue(hasattr(win, 'chk_bar_overlay'))
            self.assertEqual(win.chk_overlay.text(), "Mini HUD (On-screen status)")
            self.assertEqual(win.chk_bar_overlay.text(), "Floating Bar (Under minigame bar)")
            self.assertTrue(win.chk_overlay.shortcut().isEmpty())
            self.assertTrue(win.chk_bar_overlay.shortcut().isEmpty())

            # Toggle Floating Bar OFF while Mini HUD stays ON
            win.chk_bar_overlay.setChecked(False)
            self.assertFalse(config.ENABLE_BAR_OVERLAY)
            self.assertFalse(win.overlay_manager.bar_enabled)
            self.assertTrue(win.overlay_manager.hud_enabled)

            # Toggle Mini HUD OFF while Floating Bar turns back ON (must stay enabled!)
            win.chk_overlay.setChecked(False)
            win.chk_bar_overlay.setChecked(True)
            self.assertTrue(win.chk_bar_overlay.isEnabled())
            self.assertFalse(config.ENABLE_SCREEN_OVERLAY)
            self.assertFalse(win.overlay_manager.hud_enabled)
            self.assertTrue(config.ENABLE_BAR_OVERLAY)
            self.assertTrue(win.overlay_manager.bar_enabled)

            # Save / Load persistence check
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "settings.json")
                self.assertTrue(settings_manager.save_settings(path=path))
                settings_manager.reset_to_defaults(persist=False)
                self.assertTrue(config.ENABLE_SCREEN_OVERLAY)
                self.assertTrue(config.ENABLE_BAR_OVERLAY)
                settings_manager.load_settings(path=path)
                self.assertFalse(config.ENABLE_SCREEN_OVERLAY)
                self.assertTrue(config.ENABLE_BAR_OVERLAY)

            # Reset Defaults restores both to True and updates checkboxes
            win.reset_user_settings()
            self.assertTrue(config.ENABLE_SCREEN_OVERLAY)
            self.assertTrue(config.ENABLE_BAR_OVERLAY)
            self.assertTrue(win.chk_overlay.isChecked())
            self.assertTrue(win.chk_bar_overlay.isChecked())
            self.assertTrue(win.overlay_manager.hud_enabled)
            self.assertTrue(win.overlay_manager.bar_enabled)
        finally:
            win.close()
            settings_manager.apply_settings_dict(orig)


if __name__ == "__main__":
    unittest.main()

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pynput.keyboard import Key
from PyQt5.QtWidgets import QApplication

from fischflow.app import settings as settings_manager
from fischflow.app.shake import AutoShakeEngine
from fischflow.core import config
from fischflow.ui.main_window import MainWindow


class _DummyShakeHost:
    def __init__(self, active_sequence):
        self.running = True
        self.stop_requested = False
        self.app_mode = "shake"
        self.special_rod = "None"
        self._seq = iter(active_sequence)
        self.keys = []
        self.kb_ctrl = SimpleNamespace(
            press=lambda k: self.keys.append(("press", k)),
            release=lambda k: self.keys.append(("release", k)),
        )
        self.vision = SimpleNamespace(
            grab_frame=lambda special_rod="None": None,
            detect_bar_and_fish=lambda frame, special_rod="None": {"active": next(self._seq, False)},
        )


class AutoShakeTests(unittest.TestCase):
    def setUp(self):
        self._orig = settings_manager.snapshot_config()

    def tearDown(self):
        settings_manager.apply_settings_dict(self._orig)

    def test_shake_spams_enter_then_pauses_on_bite_and_resumes(self):
        config.SHAKE_ONLY_INTERVAL_MS = 15
        config.SHAKE_ONLY_PAUSE_ON_BITE = False
        config.SHAKE_ONLY_RESUME_DELAY = 0.0

        # 2 inactive frames -> spam Enter twice; 2 active frames -> bite detected (no Enter);
        # 4 inactive frames -> exits minigame and resumes Enter spam immediately when delay=0
        seq = [False, False, True, True] + [False] * 5
        host = _DummyShakeHost(seq)
        states = []
        eng = AutoShakeEngine(host, on_state=states.append)
        with patch("fischflow.app.shake.time.sleep", return_value=None):
            for _ in range(len(seq)):
                eng.run_iteration()

        self.assertEqual(eng.bites, 1)
        self.assertEqual(eng.presses, 4)
        self.assertEqual(host.keys.count(("press", Key.enter)), 4)
        self.assertIn("Reeling (Manual)", states)
        self.assertNotIn("Waiting Cast", states)

    def test_shake_pause_on_bite_stops_engine(self):
        config.SHAKE_ONLY_PAUSE_ON_BITE = True
        host = _DummyShakeHost([False, True, True])
        eng = AutoShakeEngine(host)
        with patch("fischflow.app.shake.time.sleep", return_value=None):
            for _ in range(3):
                if host.running:
                    eng.run_iteration()
        self.assertFalse(host.running)
        self.assertEqual(eng.bites, 1)
        self.assertEqual(eng.presses, 1)

    def test_shake_mode_ui_switch_and_settings_roundtrip(self):
        app = QApplication.instance() or QApplication([])
        orig_geom = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)
        with patch.object(MainWindow, "init_global_hotkeys", lambda self: None), \
             patch.object(MainWindow, "refresh_display_check", lambda self, log_result=False: None), \
             patch("fischflow.vision.GameVision.auto_detect_resolution", lambda self: None):
            win = MainWindow(persist_settings=False)
            try:
                win.set_app_mode("shake")
                self.assertEqual(win.worker.app_mode, "shake")
                self.assertEqual(win.left_mode_stack.currentIndex(), 2)
                self.assertTrue(win.monitor_card.isHidden())

                win.spin_shake_interval.setValue(45)
                win.chk_shake_pause_on_bite.setChecked(True)
                self.assertEqual(config.SHAKE_ONLY_INTERVAL_MS, 45)
                self.assertTrue(config.SHAKE_ONLY_PAUSE_ON_BITE)

                snap = settings_manager.snapshot_config()
                self.assertEqual(snap["shake_only_interval_ms"], 45)
                self.assertTrue(snap["shake_only_pause_on_bite"])
            finally:
                win.close()
                app.processEvents()
                config.update_screen_resolution(*orig_geom)


if __name__ == "__main__":
    unittest.main()

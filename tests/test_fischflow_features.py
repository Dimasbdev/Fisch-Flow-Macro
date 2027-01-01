"""
Test suite for FischFlow rebranding, cross-platform display/window checks,
persistent settings, rod-equipped preflight, focus guard, safety pauses,
minimalist HUD, and modular Rod Registry.
"""

import glob
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QPainter, QImage

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.core import rods
from fischflow import platform as platform_support
from fischflow.app import settings as settings_manager
from fischflow.app import updater
from fischflow.vision import GameVision
from main import FischFlowCLI, run_display_check
from fischflow.ui.overlay import MiniHudOverlay
from fischflow.ui.main_window import MainWindow

app = QApplication.instance() or QApplication(sys.argv)


class TestRebrandAndGitignore(unittest.TestCase):
    def test_no_legacy_brand_strings_anywhere_in_repo(self):
        files = (
            [os.path.join(PROJECT_DIR, "main.py"), os.path.join(PROJECT_DIR, "README.md")]
            + sorted(glob.glob(os.path.join(PROJECT_DIR, "fischflow", "**", "*.py"), recursive=True))
            + sorted(glob.glob(os.path.join(PROJECT_DIR, "tools", "*.py")))
            + sorted(glob.glob(os.path.join(PROJECT_DIR, "tests", "*.py")))
        )

        forbidden_a = "deep" + "fish"
        forbidden_b = "pe" + "arl"
        forbidden_c = "macro" + "fisch"
        for path in files:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().lower()
            self.assertNotIn(forbidden_a, content, f"Found '{forbidden_a}' in {path}")
            self.assertNotIn(forbidden_b, content, f"Found '{forbidden_b}' in {path}")
            self.assertNotIn(forbidden_c, content, f"Found leftover '{forbidden_c}' in {path}")

    def test_gitignore_excludes_sensitive_and_runtime_files(self):
        gi_path = os.path.join(PROJECT_DIR, ".gitignore")
        self.assertTrue(os.path.exists(gi_path))
        with open(gi_path, "r", encoding="utf-8") as f:
            gi = f.read()
        for entry in (".omop/", "__pycache__/", "fischflow_settings.json", ".env", "debug_*.png"):
            self.assertIn(entry, gi)


class TestRodRegistry(unittest.TestCase):
    def test_disambiguation_and_resolution(self):
        self.assertEqual(rods.resolve_rod_name(None), "None")
        self.assertEqual(rods.resolve_rod_name(""), "None")
        self.assertEqual(rods.resolve_rod_name("Standard Rod"), "None")
        self.assertEqual(rods.resolve_rod_name("toxic spire"), "Toxic Spire")
        self.assertEqual(rods.resolve_rod_name("sanguine spire"), "Sanguine Spire")
        self.assertEqual(rods.resolve_rod_name("verdant oath"), "Verdant Oath")
        self.assertEqual(rods.resolve_rod_name("ruinous oath"), "Ruinous Oath")
        self.assertEqual(rods.resolve_rod_name("glorp"), "Blade of Glorp")
        self.assertEqual(rods.resolve_rod_name("fairy"), "Black Fairy")
        self.assertGreater(rods.get_stopping_multiplier("Ruinous Oath"), 2.0)


class TestDisplayAndWindowCheck(unittest.TestCase):
    def test_1080p_fullscreen_100pct_scaling(self):
        env = platform_support.inspect_display_environment(
            win_info={"x": 0, "y": 0, "width": 1920, "height": 1080, "fullscreen": True, "title": "Roblox"},
            monitor_info={"left": 0, "top": 0, "width": 1920, "height": 1080},
            scale_pct=100,
        )
        self.assertTrue(env["roblox_found"])
        self.assertTrue(env["scale_ok"])
        self.assertTrue(env["is_fullscreen"])
        self.assertEqual(env["resolution_tier"], "1920x1080 Fullscreen")
        self.assertEqual(env["warnings"], [])

    def test_1920x1060_windowed_and_125pct_scaling_warnings(self):
        env = platform_support.inspect_display_environment(
            win_info={"x": 0, "y": 20, "width": 1920, "height": 1060, "fullscreen": False, "title": "Sober"},
            monitor_info={"left": 0, "top": 0, "width": 1920, "height": 1080},
            scale_pct=125,
        )
        self.assertTrue(env["roblox_found"])
        self.assertFalse(env["scale_ok"])
        self.assertFalse(env["is_fullscreen"])
        self.assertEqual(env["resolution_tier"], "1920x1060 Windowed")
        self.assertTrue(any("125%" in w for w in env["warnings"]))
        self.assertTrue(any("1920x1060" in w for w in env["warnings"]))

    def test_no_roblox_window_fallback(self):
        with patch.object(platform_support, "detect_roblox_window", return_value=None):
            env = platform_support.inspect_display_environment(
                win_info=None,
                monitor_info={"left": 0, "top": 0, "width": 1920, "height": 1080},
                scale_pct=100,
            )
        self.assertFalse(env["roblox_found"])
        self.assertEqual(env["width"], 1920)
        self.assertEqual(env["height"], 1080)
        self.assertTrue(len(env["warnings"]) >= 1)

    def test_cli_display_check_runs(self):
        orig_w, orig_h, orig_wx, orig_wy = config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y
        try:
            env = run_display_check()
            self.assertIn("os_label", env)
            self.assertIn("scale_pct", env)
        finally:
            config.update_screen_resolution(orig_w, orig_h, orig_wx, orig_wy)


class TestPersistentSettings(unittest.TestCase):
    def setUp(self):
        self._orig = settings_manager.snapshot_config()

    def tearDown(self):
        settings_manager.apply_settings_dict(self._orig)

    def test_legacy_forced_check_is_ignored_and_new_choice_round_trips(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"require_equipped_rod": true, "cast_hold_duration": 2.5}')
            settings_manager.reset_to_defaults(persist=False)
            settings_manager.load_settings(path)
            self.assertFalse(config.REQUIRE_EQUIPPED_ROD)
            self.assertEqual(config.CAST_HOLD_DURATION, 2.5)
            config.REQUIRE_EQUIPPED_ROD = True
            self.assertTrue(settings_manager.save_settings(path))
            settings_manager.reset_to_defaults(persist=False)
            self.assertFalse(config.REQUIRE_EQUIPPED_ROD)
            settings_manager.load_settings(path)
            self.assertTrue(config.REQUIRE_EQUIPPED_ROD)
            self.assertEqual(config.CAST_HOLD_DURATION, 2.5)

    def test_save_load_and_clamp_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            config.CAST_HOLD_DURATION = 1.75
            config.BOBBER_WAIT_DELAY = 0.65
            config.RESTART_DELAY = 1.45
            config.SPECIAL_ROD = "Black Fairy"
            config.FAIRY_KEY = "space"
            config.FAIRY_KEY_MS = -35
            config.NO_SHAKE = True
            config.FOCUS_GUARD_ENABLED = False

            self.assertTrue(settings_manager.save_settings(path=path))
            self.assertTrue(os.path.exists(path))

            # Reset in memory, then reload from file
            settings_manager.reset_to_defaults(persist=False)
            self.assertEqual(config.SPECIAL_ROD, "None")
            self.assertAlmostEqual(config.CAST_HOLD_DURATION, 1.0)

            loaded = settings_manager.load_settings(path=path)
            self.assertAlmostEqual(loaded["cast_hold_duration"], 1.75)
            self.assertAlmostEqual(config.CAST_HOLD_DURATION, 1.75)
            self.assertAlmostEqual(config.BOBBER_WAIT_DELAY, 0.65)
            self.assertAlmostEqual(config.RESTART_DELAY, 1.45)
            self.assertEqual(config.SPECIAL_ROD, "Black Fairy")
            self.assertEqual(config.FAIRY_KEY, "space")
            self.assertEqual(config.FAIRY_KEY_MS, -35)
            self.assertTrue(config.NO_SHAKE)
            self.assertFalse(config.FOCUS_GUARD_ENABLED)

            # Out-of-bounds values get clamped safely
            settings_manager.apply_settings_dict({"cast_hold_duration": 999.0, "fairy_key_ms": -9999})
            self.assertEqual(config.CAST_HOLD_DURATION, 10.0)
            self.assertEqual(config.FAIRY_KEY_MS, -500)

            # Custom Black Fairy keybind survives save/load roundtrip
            config.FAIRY_KEY = "e"
            self.assertTrue(settings_manager.save_settings(path=path))
            settings_manager.reset_to_defaults(persist=False)
            self.assertEqual(config.FAIRY_KEY, "shift")
            loaded2 = settings_manager.load_settings(path=path)
            self.assertEqual(loaded2["fairy_key"], "e")
            self.assertEqual(config.FAIRY_KEY, "e")

            settings_manager.apply_settings_dict({"fairy_key": "Left Ctrl"})
            self.assertEqual(config.FAIRY_KEY, "ctrl")


class TestRodEquippedPreflightAndSafetyHandlers(unittest.TestCase):
    def setUp(self):
        self._orig = settings_manager.snapshot_config()
        self._orig_res = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)

    def tearDown(self):
        settings_manager.apply_settings_dict(self._orig)
        config.update_screen_resolution(*self._orig_res)

    def test_detect_hotbar_state_all_cases(self):
        gv = GameVision()
        # 1. Empty hotbar visible (dark boxes at bottom, no white selection border)
        f_empty_hb = np.full((1080, 1920, 3), (90, 105, 120), dtype=np.uint8)
        f_empty_hb[1010:1065, 650:1270] = (28, 30, 34)
        hb_empty = gv.detect_hotbar_state(f_empty_hb)
        self.assertTrue(hb_empty["hotbar_visible"])
        self.assertFalse(hb_empty["any_equipped"])
        self.assertIsNone(hb_empty["equipped_slot"])
        self.assertGreaterEqual(hb_empty["dark_ratio"], 0.45)

        # 2. Slot 3 equipped (white top border on slot 3)
        f_slot3 = f_empty_hb.copy()
        x0 = int(1920 * (0.338 + 2 * 0.036))
        x1 = int(1920 * (0.338 + 2 * 0.036 + 0.034))
        f_slot3[1008:1016, x0:x1] = (240, 240, 240)
        hb_s3 = gv.detect_hotbar_state(f_slot3)
        self.assertTrue(hb_s3["hotbar_visible"])
        self.assertTrue(hb_s3["any_equipped"])
        self.assertEqual(hb_s3["equipped_slot"], 3)
        self.assertTrue(gv.is_hotbar_slot_equipped(3, f_slot3))
        self.assertFalse(gv.is_hotbar_slot_equipped(1, f_slot3))
        self.assertFalse(gv.is_hotbar_slot_equipped(0, f_slot3))
        self.assertFalse(gv.is_hotbar_slot_equipped(10, f_slot3))

        # 3. Snow/HUD text above unequipped Slot 1 & Slot 5 must NOT trigger false positive over equipped Slot 2
        f_snow = np.full((1080, 1920, 3), (90, 105, 120), dtype=np.uint8)
        f_snow[1010:1079, 648:1267] = (32, 34, 38)
        # Bright snow & white HUD prompt above slot 1 and slot 5 (y=1004..1009)
        f_snow[1004:1009, 648:718] = (240, 240, 240)
        f_snow[1004:1009, 925:995] = (240, 240, 240)
        # Real full border (top + bottom edge) on slot 2
        s2_x0 = int(1920 * (0.338 + 1 * 0.036))
        s2_x1 = int(1920 * (0.338 + 1 * 0.036 + 0.034))
        f_snow[1010:1012, s2_x0:s2_x1] = (254, 254, 254)
        f_snow[1076:1079, s2_x0:s2_x1] = (254, 254, 254)
        hb_s2 = gv.detect_hotbar_state(f_snow)
        self.assertTrue(hb_s2["hotbar_visible"])
        self.assertTrue(hb_s2["any_equipped"])
        self.assertEqual(hb_s2["equipped_slot"], 2)
        self.assertFalse(gv.is_hotbar_slot_equipped(1, f_snow))
        self.assertFalse(gv.is_hotbar_slot_equipped(5, f_snow))
        self.assertTrue(gv.is_hotbar_slot_equipped(2, f_snow))

        # 4. Pure #FFFFFF daylight snow around unequipped 540p hotbar must NOT false-trigger Slot 3/9
        f_white_540 = np.full((540, 960, 3), (254, 254, 254), dtype=np.uint8)
        f_white_540[505:539, 324:634] = (82, 85, 92)
        hb_w540 = gv.detect_hotbar_state(f_white_540)
        self.assertTrue(hb_w540["hotbar_visible"])
        self.assertFalse(hb_w540["any_equipped"])
        self.assertIsNone(hb_w540["equipped_slot"])

        # 5. Favorited (gold top border) item/rod equipped in Slot 5 must detect Slot 5 while
        # unequipped gold-bordered Slot 2 stays ignored.
        f_fav = np.full((1080, 1920, 3), (235, 235, 240), dtype=np.uint8)
        f_fav[1010:1078, 648:1267] = (68, 70, 74)
        s2_a, s2_b = int(1920 * (0.338 + 0.036)), int(1920 * (0.338 + 0.036 + 0.034))
        s5_a, s5_b = int(1920 * (0.338 + 4 * 0.036)), int(1920 * (0.338 + 4 * 0.036 + 0.034))
        f_fav[1010:1012, s2_a:s2_b] = (182, 182, 113)
        f_fav[1010:1012, s5_a:s5_b] = (182, 182, 113)
        f_fav[1076:1078, s5_a:s5_b] = (255, 255, 255)
        hb_fav = gv.detect_hotbar_state(f_fav)
        self.assertTrue(hb_fav["hotbar_visible"])
        self.assertTrue(hb_fav["any_equipped"])
        self.assertEqual(hb_fav["equipped_slot"], 5)

        # 6. Windows maximized Windowed client heights (e.g. 1920x1057, 1920x1009, 1280x720)
        # anchor the ~70px hotbar to the bottom edge (h - 70 .. h - 3), placing y_top above 0.935*h.
        for wh, ww in ((1057, 1920), (1009, 1920), (720, 1280)):
            f_win = np.full((wh, ww, 3), (78, 114, 124), dtype=np.uint8)
            f_win[wh - 70:wh - 2, int(ww * 0.338):int(ww * 0.662)] = (24, 32, 37)
            s1_a = int(ww * 0.338)
            s1_b = int(ww * (0.338 + 0.037))
            f_win[wh - 70, s1_a:s1_b] = (252, 255, 255)
            f_win[wh - 3, s1_a:s1_b] = (252, 255, 255)
            hb_win = gv.detect_hotbar_state(f_win)
            self.assertTrue(hb_win["hotbar_visible"], f"hotbar missing at {ww}x{wh}")
            self.assertTrue(hb_win["any_equipped"], f"slot 1 missed at {ww}x{wh}")
            self.assertEqual(hb_win["equipped_slot"], 1, f"wrong slot at {ww}x{wh}")

        # 7. Blended / 1px anti-aliased paired border in 1920x1057 over teal water must still detect Slot 1
        f_aa = np.full((1057, 1920, 3), (81, 117, 125), dtype=np.uint8)
        f_aa[1057 - 70:1057 - 2, int(1920 * 0.338):int(1920 * 0.662)] = (22, 30, 36)
        s1_a = int(1920 * 0.338)
        s1_b = int(1920 * (0.338 + 0.037))
        f_aa[1057 - 70, s1_a:s1_b] = (147, 167, 175)
        f_aa[1057 - 3, s1_a:s1_b] = (144, 163, 172)
        hb_aa = gv.detect_hotbar_state(f_aa)
        self.assertTrue(hb_aa["any_equipped"])
        self.assertEqual(hb_aa["equipped_slot"], 1)

        # 8. Fixed-width (~618px) centered hotbar at 1680x1050 (16:10), 1680x995 (windowed), and 2560x1440 (Slot 9)
        for ww, wh, slot_idx in ((1680, 1050, 1), (1680, 995, 1), (2560, 1440, 9)):
            f_fix = np.full((wh, ww, 3), (65, 85, 105), dtype=np.uint8)
            f_fix[wh - 70:wh - 2, ww // 2 - 309:ww // 2 + 309] = (28, 30, 34)
            fx0 = int(round(ww / 2.0 - 309.0 + (slot_idx - 1) * 68.8))
            fx1 = fx0 + 66
            f_fix[wh - 70, fx0:fx1] = (255, 255, 255)
            f_fix[wh - 3, fx0:fx1] = (255, 255, 255)
            hb_fix = gv.detect_hotbar_state(f_fix)
            self.assertTrue(hb_fix["hotbar_visible"], f"fixed hotbar missing at {ww}x{wh}")
            self.assertTrue(hb_fix["any_equipped"], f"fixed slot {slot_idx} missed at {ww}x{wh}")
            self.assertEqual(hb_fix["equipped_slot"], slot_idx, f"wrong slot at {ww}x{wh}")
            self.assertTrue(gv.is_hotbar_slot_equipped(slot_idx, f_fix))
            if slot_idx == 9:
                self.assertFalse(gv.is_hotbar_slot_equipped(8, f_fix))

        # 9. DPI-scaled UIs (125%, 133% Auto-Fit, 150%) and 1366x768 must resolve exact equipped slot
        for ww, wh, sc, slot_idx in (
            (1920, 1080, 1.25, 3),
            (1366, 768, 1.0, 1),
            (1366, 768, 1.25, 2),
            (1920, 1080, 1.50, 5),
            (1920, 1080, 1.33, 2),
        ):
            f_dpi = np.full((wh, ww, 3), (80, 110, 125), dtype=np.uint8)
            total_w = int(round(618 * sc))
            hb_h = int(round(70 * sc))
            y0 = wh - hb_h
            y1 = wh - max(3, int(round(3 * sc)))
            hb_l = ww // 2 - total_w // 2
            f_dpi[y0:y1 + 1, hb_l:hb_l + total_w] = (28, 32, 36)
            pitch = total_w / 9.0
            sx0 = int(round(hb_l + (slot_idx - 1) * pitch))
            sx1 = int(round(hb_l + slot_idx * pitch)) - 2
            f_dpi[y0, sx0:sx1] = (255, 255, 255)
            f_dpi[y1, sx0:sx1] = (255, 255, 255)
            hb_dpi = gv.detect_hotbar_state(f_dpi)
            self.assertTrue(hb_dpi["any_equipped"], f"DPI {sc}x slot {slot_idx} missed at {ww}x{wh}")
            self.assertEqual(hb_dpi["equipped_slot"], slot_idx, f"DPI {sc}x wrong slot at {ww}x{wh}")
            self.assertGreater(hb_dpi["border_score"], 0)
            self.assertTrue(gv.is_hotbar_slot_equipped(slot_idx, f_dpi))

        # 10. Per-window / per-monitor DPI routing passes hwnd & monitor point when inspecting display env
        with patch.object(platform_support, "detect_display_scaling_pct", return_value=125) as mock_scale:
            env = platform_support.inspect_display_environment(
                win_info={"x": 0, "y": 0, "width": 1920, "height": 1080, "fullscreen": True, "title": "Roblox", "hwnd": 4242},
                monitor_info={"left": 0, "top": 0, "width": 1920, "height": 1080},
            )
            mock_scale.assert_called_once_with(hwnd=4242, point=(960, 540))
            self.assertEqual(env["scale_pct"], 125)
            self.assertFalse(env["scale_ok"])

    def test_default_start_skips_hotbar_and_never_presses_a_slot(self):
        cli = FischFlowCLI()
        self.addCleanup(cli.vision.close)
        self.assertFalse(config.REQUIRE_EQUIPPED_ROD)
        with patch.object(cli.vision, "detect_hotbar_state") as detect, patch.object(
            cli.engine, "check_display_environment", return_value={"summary": "ok", "roblox_found": False}
        ), patch.object(cli.kb_ctrl, "press") as press, patch.object(cli.mouse_ctrl, "release"):
            cli.start_macro()
            self.assertTrue(cli.running)
            detect.assert_not_called()
            press.assert_not_called()

    def test_optional_check_logs_capture_failure_and_allows_start(self):
        config.REQUIRE_EQUIPPED_ROD = True
        cli = FischFlowCLI()
        self.addCleanup(cli.vision.close)
        with patch.object(cli.vision, "detect_hotbar_state", side_effect=RuntimeError("capture failed")), patch.object(
            cli.engine, "_on_log"
        ) as log:
            self.assertTrue(cli.engine.verify_rod_equipped_preflight())
            self.assertIn("capture failed", log.call_args.args[0])

    @patch.object(config, "REQUIRE_EQUIPPED_ROD", True)
    def test_start_macro_blocks_when_hotbar_has_no_equipped_rod_and_never_blind_presses_slot1(self):
        cli = FischFlowCLI()
        pressed = []
        cli.kb_ctrl.press = lambda k: pressed.append(("press", k))
        cli.kb_ctrl.release = lambda k: pressed.append(("release", k))
        cli.mouse_ctrl.release = lambda *a: None

        # Case A: Hotbar visible with no rod equipped -> start blocked!
        cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": False, "equipped_slot": None}
        with patch.object(cli.engine, "check_display_environment", return_value={"summary": "ok", "warnings": [], "roblox_found": False, "width": 1920, "height": 1080}):
            cli.start_macro()
        self.assertFalse(cli.running)
        self.assertEqual(pressed, [])

        # Case B: Rod is equipped in slot 2 -> start succeeds without pressing slot 1!
        cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": True, "equipped_slot": 2}
        with patch.object(cli.engine, "check_display_environment", return_value={"summary": "ok", "warnings": [], "roblox_found": False, "width": 1920, "height": 1080}):
            cli.start_macro()
        self.assertTrue(cli.running)
        self.assertEqual(pressed, [])

    def test_focus_guard_pauses_and_releases_inputs(self):
        cli = FischFlowCLI()
        cli.running = True
        cli.engine._roblox_window_present = True
        cli.engine._last_focus_check = 0.0
        cli.reel_ctrl.is_holding = True
        released = []
        cli.reel_ctrl.mouse.release = lambda b: released.append(b)
        cli.mouse_ctrl.release = lambda b: released.append(b)
        cli.kb_ctrl.release = lambda k: released.append(k)

        config.FOCUS_GUARD_ENABLED = True
        with patch("fischflow.app.engine.is_roblox_focused", return_value=False):
            triggered = cli.engine._check_focus_guard(force=True)
        self.assertTrue(triggered)
        self.assertFalse(cli.running)
        self.assertFalse(cli.reel_ctrl.is_holding)
        self.assertGreater(len(released), 0)

    def test_minigame_loop_releases_inputs_on_exception(self):
        cli = FischFlowCLI(special_rod="None")
        cli.running = True
        cli.reel_ctrl.is_holding = True
        released = []
        cli.reel_ctrl.mouse.release = lambda b: released.append(b)
        cli.mouse_ctrl.release = lambda b: released.append(b)
        cli.kb_ctrl.release = lambda k: released.append(k)
        cli.vision.grab_frame = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("grab failed"))

        with self.assertRaises(RuntimeError):
            cli.minigame_loop()
        self.assertFalse(cli.reel_ctrl.is_holding)
        self.assertGreater(len(released), 0)


class TestMinimalistHudAndGui(unittest.TestCase):
    def setUp(self):
        self._orig_res = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)

    def tearDown(self):
        config.update_screen_resolution(*self._orig_res)

    def test_minimalist_hud_render_and_states(self):
        hud = MiniHudOverlay()
        try:
            hud.update_profile("Tryhard Rod")
            hud.set_running(True)
            hud.update_state("Playing minigame")
            hud.update_stats(12, 10, 2)
            self.assertEqual(hud._short_state(), "REELING")
            hud.update_state("Cooldown 25s")
            self.assertEqual(hud._short_state(), "COOLDOWN 25S")
            hud.update_state("Safety Pause")
            self.assertEqual(hud._short_state(), "SAFETY PAUSE")
            img = QImage(hud.size(), QImage.Format_ARGB32)
            painter = QPainter(img)
            hud.render(painter)
            painter.end()
            self.assertFalse(img.isNull())
        finally:
            hud.close()

    def test_main_window_new_controls_and_settings_buttons(self):
        self.addCleanup(settings_manager.apply_settings_dict, settings_manager.snapshot_config())
        win = MainWindow(persist_settings=False)
        try:
            self.assertTrue(hasattr(win, "btn_resync"))
            self.assertTrue(hasattr(win, "btn_save_settings"))
            self.assertTrue(hasattr(win, "btn_reset_settings"))
            self.assertTrue(hasattr(win, "chk_focus_guard"))
            self.assertTrue(hasattr(win, "chk_safety_auto_retry"))
            self.assertTrue(win.chk_safety_auto_retry.isChecked())
            self.assertTrue(win.spin_safety_cooldown.isEnabled())
            self.assertTrue(win.spin_safety_retries.isEnabled())
            win.chk_safety_auto_retry.setChecked(False)
            self.assertFalse(config.SAFETY_AUTO_RETRY)
            self.assertFalse(win.spin_safety_cooldown.isEnabled())
            self.assertFalse(win.chk_require_rod.isChecked())
            self.assertFalse(config.REQUIRE_EQUIPPED_ROD)
            win.chk_require_rod.setChecked(True)
            win.update_config_settings()
            self.assertTrue(config.REQUIRE_EQUIPPED_ROD)
            self.assertTrue(hasattr(win, "lbl_display_pill"))
            # Button label tracks status (START <-> PAUSE), stats color only when > 0, and rod slot keeps height fixed
            self.assertEqual(win.btn_toggle.text(), "START (F5)")
            self.assertIn("#e6e6e6", win.lbl_catches.styleSheet())
            self.assertIn("#e6e6e6", win.lbl_fails.styleSheet())
            win.update_stats(4, 3, 1)
            self.assertEqual(win.lbl_accuracy.text(), "75%")
            self.assertIn("#3fb950", win.lbl_catches.styleSheet())
            self.assertIn("#e5534b", win.lbl_fails.styleSheet())
            win.update_stats(0, 0, 0)
            self.assertEqual(win.lbl_accuracy.text(), "--")
            self.assertIn("#e6e6e6", win.lbl_catches.styleSheet())
            self.assertIn("#e6e6e6", win.lbl_fails.styleSheet())

            self.assertEqual(win.lbl_state.text(), "")
            win.update_state_label("Playing minigame")
            self.assertEqual(win.lbl_state.text(), "Playing minigame")
            win.update_state_label("Idle / Paused")
            self.assertEqual(win.lbl_state.text(), "")

            win.update_status("RUNNING", "#e0a030")
            self.assertEqual(win.btn_toggle.text(), "PAUSE (F5)")
            win.update_status("PAUSED", "#d4d4d4")
            self.assertEqual(win.btn_toggle.text(), "START (F5)")

            win.show()
            self.assertFalse(win.checklist_details.isVisible())
            win.toggle_checklist_details()
            self.assertTrue(win.checklist_details.isVisible())
            win.toggle_checklist_details()
            self.assertFalse(win.checklist_details.isVisible())

            h_slot = win.rod_tuning_slot.height()
            for r_idx in range(min(5, win.combo_rod.count())):
                win.combo_rod.setCurrentIndex(r_idx)
                self.assertEqual(win.rod_tuning_slot.height(), h_slot)

            win.refresh_display_check(log_result=False)
            self.assertTrue(len(win.lbl_display_pill.text()) > 0)
        finally:
            win.close()

    def test_reset_user_settings_resets_all_fields_without_signal_clobbering(self):
        orig = settings_manager.snapshot_config()
        win = MainWindow(persist_settings=False)
        try:
            win.spin_cast.setValue(2.5)
            win.spin_bobber.setValue(3.5)
            win.spin_restart.setValue(2.0)
            win.spin_max_fails.setValue(12)
            win.chk_no_shake.setChecked(True)
            win.chk_require_rod.setChecked(True)
            win.chk_focus_guard.setChecked(False)
            win.txt_try_bar_col.setText("0x112233")
            win.chk_safety_auto_retry.setChecked(False)
            win.spin_safety_cooldown.setValue(45.0)
            win.spin_safety_retries.setValue(5)
            win.combo_fairy_key.setCurrentText("Space")
            win.spin_fairy_key_ms.setValue(125)
            win.combo_rod.setCurrentIndex(1)

            win.reset_user_settings()

            self.assertAlmostEqual(win.spin_cast.value(), 1.0)
            self.assertAlmostEqual(config.CAST_HOLD_DURATION, 1.0)
            self.assertAlmostEqual(win.spin_bobber.value(), 1.0)
            self.assertAlmostEqual(config.BOBBER_WAIT_DELAY, 1.0)
            self.assertAlmostEqual(win.spin_restart.value(), 1.0)
            self.assertAlmostEqual(config.RESTART_DELAY, 1.0)
            self.assertEqual(win.spin_max_fails.value(), 6)
            self.assertFalse(win.chk_no_shake.isChecked())
            self.assertFalse(config.NO_SHAKE)
            self.assertTrue(win.chk_focus_guard.isChecked())
            self.assertTrue(config.FOCUS_GUARD_ENABLED)
            self.assertTrue(config.SAFETY_AUTO_RETRY)
            self.assertTrue(win.chk_safety_auto_retry.isChecked())
            self.assertAlmostEqual(win.spin_safety_cooldown.value(), 25.0)
            self.assertEqual(win.spin_safety_retries.value(), 3)
            self.assertFalse(config.REQUIRE_EQUIPPED_ROD)
            self.assertFalse(win.chk_require_rod.isChecked())
            self.assertEqual(win.txt_try_bar_col.text(), "")
            self.assertEqual(win.combo_fairy_key.currentText(), "Shift")
            self.assertEqual(win.spin_fairy_key_ms.value(), 40)
            self.assertEqual(win.combo_rod.currentIndex(), 0)
            self.assertEqual(config.SPECIAL_ROD, "None")
        finally:
            win.close()
            settings_manager.apply_settings_dict(orig)

    @patch.object(config, "REQUIRE_EQUIPPED_ROD", True)
    def test_start_macro_focus_grace_and_missed_highlight_during_recovery(self):
        orig = settings_manager.snapshot_config()
        cli = FischFlowCLI()
        try:
            pressed = []
            cli.kb_ctrl.press = lambda k: pressed.append(("press", k))
            cli.kb_ctrl.release = lambda k: pressed.append(("release", k))
            cli.mouse_ctrl.release = lambda *a: None
            cli.mouse_ctrl.click = lambda *a: None
            cli.mouse_ctrl.position = (960, 540)
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.is_hotbar_slot_equipped = lambda *a, **kw: False
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": True, "equipped_slot": 3}

            config.FOCUS_GUARD_ENABLED = True
            with patch(
                "fischflow.app.engine.inspect_display_environment",
                return_value={"summary": "ok", "warnings": [], "roblox_found": True, "width": 1920, "height": 1080, "window_x": 0, "window_y": 0},
            ), patch("fischflow.app.engine.is_roblox_focused", return_value=False):
                cli.start_macro()

            self.assertTrue(cli.running)
            self.assertGreater(cli.engine._waiting_for_focus_until, 0.0)
            # A later missed highlight must never toggle the slot seen at startup.
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": False, "equipped_slot": None}
            with patch("fischflow.app.engine.is_roblox_focused", return_value=True):
                cli.force_unstick_recovery()
            self.assertEqual(pressed, [])
        finally:
            cli.stop()
            cli.vision.close()
            settings_manager.apply_settings_dict(orig)

    def test_win32_input_struct_has_full_union_size_and_hud_tracks_window_offset(self):
        import ctypes
        self.assertGreaterEqual(ctypes.sizeof(platform_support._WIN32_INPUT), 28)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(platform_support._WIN32_INPUT), 40)

        orig_wx, orig_wy = config.WINDOW_X, config.WINDOW_Y
        hud = MiniHudOverlay()
        try:
            config.WINDOW_X, config.WINDOW_Y = 1920, 40
            hud.recalculate_geometry()
            self.assertEqual(hud.x(), 1920 + config.OVERLAY_HUD_X)
            self.assertEqual(hud.y(), 40 + config.OVERLAY_HUD_Y)
        finally:
            config.WINDOW_X, config.WINDOW_Y = orig_wx, orig_wy
            hud.close()

    @patch.object(config, "BAG_SLOT_KEY", "9")
    @patch.object(config, "ROD_SLOT_KEY", "3")
    def test_unstick_stops_before_rod_key_if_paused_during_bag_swap(self):
        cli = FischFlowCLI()
        self.addCleanup(cli.vision.close)
        cli.running = True
        cli.vision.is_pause_menu_open = lambda: False
        cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": True, "equipped_slot": 3}
        with (
            patch.object(cli.kb_ctrl, "press") as press,
            patch.object(cli.kb_ctrl, "release"),
            patch.object(cli.mouse_ctrl, "release"),
            patch.object(cli.engine, "_sleep_interruptible", side_effect=lambda *a, **kw: cli.engine.pause_macro()),
        ):
            cli.force_unstick_recovery()
            press.assert_called_once_with("9")
            self.assertFalse(cli.running)

    def test_unstick_only_swaps_when_configured_rod_is_selected(self):
        orig = settings_manager.snapshot_config()
        orig_auto = config.AUTO_EQUIP_ON_START
        orig_bag = config.BAG_SLOT_KEY
        orig_rod = config.ROD_SLOT_KEY
        cli = FischFlowCLI()
        try:
            pressed = []
            clicked = []
            cli.kb_ctrl.press = lambda k: pressed.append(("press", k))
            cli.kb_ctrl.release = lambda k: pressed.append(("release", k))
            cli.mouse_ctrl.release = lambda *a: None
            cli.mouse_ctrl.click = lambda btn: clicked.append(btn)
            cli.mouse_ctrl.position = (960, 540)
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.is_hotbar_slot_equipped = lambda *a, **kw: False
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": False, "any_equipped": False, "equipped_slot": None}
            cli.cast_fail_count = 2
            cli.engine._bobber_out = False

            config.AUTO_EQUIP_ON_START = False
            config.BAG_SLOT_KEY = "9"
            config.ROD_SLOT_KEY = "1"
            cli.force_unstick_recovery()

            self.assertEqual(pressed, [])
            self.assertEqual(clicked, [])
            self.assertEqual(cli.cast_fail_count, 0)

            # When a bobber actually stayed out without slot re-equip, recovery recalls it once cleanly
            cli.engine._bobber_out = True
            cli.force_unstick_recovery()
            self.assertEqual(len(clicked), 1)
            self.assertFalse(cli.engine._bobber_out)

            # Startup auto-equip must never trigger during recovery.
            clicked.clear()
            pressed.clear()
            config.AUTO_EQUIP_ON_START = True
            config.BAG_SLOT_KEY = ""
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": False, "equipped_slot": None}
            cli.cast_fail_count = 2
            cli.force_unstick_recovery()
            self.assertEqual(pressed, [])
            self.assertEqual(clicked, [])
            self.assertEqual(cli.cast_fail_count, 0)

            # A configured bag swap needs a fresh match for the configured rod.
            config.AUTO_EQUIP_ON_START = False
            config.BAG_SLOT_KEY = "9"
            cli.force_unstick_recovery()
            self.assertEqual(pressed, [])
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": True, "equipped_slot": 3}
            cli.force_unstick_recovery()
            self.assertEqual(pressed, [])
            config.ROD_SLOT_KEY = "3"
            cli.force_unstick_recovery()
            self.assertEqual(
                pressed,
                [("press", "9"), ("release", "9"), ("press", "3"), ("release", "3")],
            )
            self.assertEqual(clicked, [])

        finally:
            config.AUTO_EQUIP_ON_START = orig_auto
            config.BAG_SLOT_KEY = orig_bag
            config.ROD_SLOT_KEY = orig_rod
            cli.stop()
            cli.vision.close()
            settings_manager.apply_settings_dict(orig)

    def test_game_vision_sct_per_thread_and_override_and_close(self):
        import threading

        created = []

        class _FakeSct:
            def __init__(self, tid):
                self.tid = tid
                self.closed = False

            def grab(self, mon):
                if self.tid != threading.get_ident():
                    raise AttributeError("srcdc")
                return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

            def close(self):
                self.closed = True

        def _make_fake_sct():
            inst = _FakeSct(threading.get_ident())
            created.append(inst)
            return inst

        gv = GameVision()
        try:
            with patch("fischflow.vision.detector.mss.MSS", side_effect=_make_fake_sct):
                main_sct_1 = gv.sct
                main_sct_2 = gv.sct
                self.assertIs(main_sct_1, main_sct_2)

                worker_results = []

                def _worker():
                    s1 = gv.sct
                    s2 = gv.sct
                    frame = gv.grab_frame(special_rod="None")
                    worker_results.append((s1, s2, frame.shape))

                t = threading.Thread(target=_worker)
                t.start()
                t.join(timeout=5.0)

                self.assertEqual(len(worker_results), 1)
                w_sct_1, w_sct_2, shape = worker_results[0]
                self.assertIs(w_sct_1, w_sct_2)
                self.assertIsNot(w_sct_1, main_sct_1)
                self.assertEqual(len(created), 2)
                self.assertEqual(shape[1], config.MONITOR_BAR_STANDARD["width"])

                # Closing GameVision closes all thread-local sct instances
                gv.close()
                self.assertTrue(all(inst.closed for inst in created))

            # Explicit override (vision.sct = mock) works across threads and skips mss creation
            mock_sct = _FakeSct(threading.get_ident())
            mock_sct.grab = lambda mon: np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)
            gv.sct = mock_sct
            self.assertIs(gv.sct, mock_sct)
            override_seen = []
            t2 = threading.Thread(target=lambda: override_seen.append(gv.sct))
            t2.start()
            t2.join(timeout=5.0)
            self.assertEqual(override_seen, [mock_sct])
            gv.close()
            self.assertTrue(mock_sct.closed)
        finally:
            gv.close()

    def test_window_class_priority_and_stale_fullscreen_flag_and_idle_sync(self):
        # 1. Non-game classes (terminals/browsers) titled "Roblox"/"Sober" are ignored; native game wins
        self.assertEqual(platform_support._classify_window_candidate("kitty.kitty", "roblox test"), 0)
        self.assertEqual(platform_support._classify_window_candidate("firefox.Firefox", "Roblox - Home"), 0)
        self.assertEqual(platform_support._classify_window_candidate("sober.org.vinegarhq.Sober", "Sober"), 2)

        wm_x_out = (
            "0x04000022  0 kitty.kitty                 t480  roblox ~/dev\n"
            "0x02a00011  0 sober.org.vinegarhq.Sober   t480  Sober\n"
        )
        xwi_game = (
            "  Absolute upper-left X:  954\n"
            "  Absolute upper-left Y:  130\n"
            "  Width: 800\n"
            "  Height: 600\n"
            "  Map State: IsViewable\n"
        )
        # Even if WM still reports _NET_WM_STATE_FULLSCREEN on an 800x600 window, monitor size check guards it
        xprop_stale_fs = "_NET_WM_STATE(ATOM) = _NET_WM_STATE_FULLSCREEN\n"

        def _fake_check_output(cmd, **kwargs):
            if cmd[:3] == ["wmctrl", "-l", "-x"]:
                return wm_x_out.encode()
            if cmd[:2] == ["xwininfo", "-id"]:
                return xwi_game.encode()
            if cmd[:2] == ["xprop", "-id"]:
                return xprop_stale_fs.encode()
            raise AssertionError(f"Unexpected cmd: {cmd}")

        from fischflow.platform import common as platform_common, linux_x11
        with patch.object(linux_x11.subprocess, "check_output", side_effect=_fake_check_output), patch.object(
            platform_common, "_get_monitor_rect_for_point", return_value={"left": 0, "top": 0, "width": 1920, "height": 1080}
        ):
            win = platform_support._detect_roblox_window_linux()

        self.assertIsNotNone(win)
        self.assertEqual(win["win_id"], "0x02a00011")
        self.assertEqual(win["width"], 800)
        self.assertEqual(win["height"], 600)
        self.assertFalse(win["fullscreen"])

        # 2. Idle sync updates config & emits display update when Roblox changes from fullscreen to windowed
        cli = FischFlowCLI()
        emitted = []
        cli.engine._on_display = lambda env: emitted.append(env["summary"])
        try:
            env_fs = {
                "os_label": "Linux (X11)", "roblox_found": True, "roblox_title": "Sober",
                "width": 1920, "height": 1080, "window_x": 0, "window_y": 0,
                "monitor_width": 1920, "monitor_height": 1080, "scale_pct": 100,
                "scale_ok": True, "is_fullscreen": True, "resolution_tier": "1920x1080 Fullscreen",
                "warnings": [], "summary": "Roblox: 1920x1080 Fullscreen | Scale: 100%",
            }
            env_win = {
                "os_label": "Linux (X11)", "roblox_found": True, "roblox_title": "Sober",
                "width": 800, "height": 600, "window_x": 954, "window_y": 130,
                "monitor_width": 1920, "monitor_height": 1080, "scale_pct": 100,
                "scale_ok": True, "is_fullscreen": False, "resolution_tier": "800x600 Windowed",
                "warnings": ["Roblox is windowed (800x600); fullscreen gives the most consistent bar tracking."],
                "summary": "Roblox: 800x600 Windowed | Scale: 100%",
            }
            with patch("fischflow.app.engine.inspect_display_environment", side_effect=[env_fs, env_fs, env_win]):
                self.assertTrue(cli.engine.sync_display_if_changed())
                self.assertFalse(cli.engine.sync_display_if_changed())
                self.assertTrue(cli.engine.sync_display_if_changed())

            self.assertEqual(len(emitted), 2)
            self.assertEqual(emitted[-1], "Roblox: 800x600 Windowed | Scale: 100%")
            self.assertEqual(config.SCREEN_WIDTH, 800)
            self.assertEqual(config.WINDOW_X, 954)
        finally:
            cli.stop()
            cli.vision.close()

    def test_frozen_exe_paths_and_crash_log_helper(self):
        from fischflow.app.cli import write_crash_log
        from fischflow.ui.styles import get_check_icon_url

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_exe = os.path.join(tmpdir, "FischFlow.exe")
            bundle_dir = os.path.join(tmpdir, "bundle")
            bundled_asset = os.path.join(bundle_dir, "fischflow", "ui", "assets", "check.png")
            os.makedirs(os.path.dirname(bundled_asset), exist_ok=True)
            with open(bundled_asset, "wb") as f:
                f.write(b"png")

            with patch.object(sys, "frozen", True, create=True), patch.object(
                sys, "executable", fake_exe
            ), patch.object(sys, "_MEIPASS", bundle_dir, create=True):
                self.assertEqual(settings_manager.get_runtime_base_dir(), tmpdir)
                self.assertEqual(get_check_icon_url(), bundled_asset.replace("\\", "/"))

            # Non-frozen assets resolve to actual files on disk
            self.assertTrue(os.path.exists(get_check_icon_url()))
            from fischflow.ui.styles import get_asset_url
            self.assertTrue(os.path.exists(get_asset_url("check_dark.png")))
            self.assertTrue(os.path.exists(get_asset_url("arrow_up.png")))
            self.assertTrue(os.path.exists(get_asset_url("arrow_down.png")))

            # Crash log writes readable traceback
            try:
                raise ValueError("test startup failure")
            except ValueError as err:
                log_path = write_crash_log(err, log_dir=tmpdir)
            self.assertTrue(os.path.exists(log_path))
            with open(log_path, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("ValueError: test startup failure", txt)

    def test_safety_cooldown_auto_retry_and_exhaustion(self):
        orig = settings_manager.snapshot_config()
        cli = FischFlowCLI()
        try:
            config.SAFETY_AUTO_RETRY = True
            config.SAFETY_RETRY_COOLDOWN = 0.05
            config.SAFETY_MAX_RETRIES = 2
            config.MAX_CONSECUTIVE_FAILS = 2
            config.UNSTICK_AFTER = 10  # isolate cooldown-retry path
            config.RESTART_DELAY = 0.01

            states = []

            def _record_state(s):
                states.append(s)
                if s == "Safety Pause":
                    cli.stop_requested = True

            cli.engine._on_state = _record_state
            cli.kb_ctrl.press = lambda *a: None
            cli.kb_ctrl.release = lambda *a: None
            cli.mouse_ctrl.release = lambda *a: None
            cli.mouse_ctrl.click = lambda *a: None
            cli.mouse_ctrl.position = (960, 540)
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": False, "any_equipped": True, "equipped_slot": None}

            # Simulate 2 consecutive fails -> cooldown retry #1 -> 2 fails -> cooldown retry #2 -> 2 fails -> Safety Pause
            cli.engine.cast_rod = lambda: None
            cli.engine.shake_loop = lambda: False

            cli.running = True
            cli.stop_requested = False
            cli.engine.run_loop()

            self.assertFalse(cli.running)
            self.assertEqual(cli.engine.safety_retries, 2)
            self.assertEqual(cli.engine.total_fails, 6)
            self.assertTrue(any(s.startswith("Cooldown ") for s in states))
            self.assertEqual(states[-1], "Safety Pause")

            # Also verify save/load settings roundtrip preserves cooldown tuning
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "settings.json")
                config.SAFETY_AUTO_RETRY = False
                config.SAFETY_RETRY_COOLDOWN = 60.0
                config.SAFETY_MAX_RETRIES = 7
                self.assertTrue(settings_manager.save_settings(path=path))
                settings_manager.reset_to_defaults(persist=False)
                self.assertTrue(config.SAFETY_AUTO_RETRY)
                settings_manager.load_settings(path=path)
                self.assertFalse(config.SAFETY_AUTO_RETRY)
                self.assertAlmostEqual(config.SAFETY_RETRY_COOLDOWN, 60.0)
                self.assertEqual(config.SAFETY_MAX_RETRIES, 7)
        finally:
            cli.stop()
            cli.vision.close()
            settings_manager.apply_settings_dict(orig)

    def test_safety_cooldown_aborts_immediately_if_window_closed(self):
        orig = settings_manager.snapshot_config()
        cli = FischFlowCLI()
        try:
            config.SAFETY_AUTO_RETRY = True
            config.SAFETY_RETRY_COOLDOWN = 10.0
            cli.running = True
            cli.stop_requested = False
            cli.engine._roblox_window_present = True
            cli.engine.safety_retries = 1
            cli.engine.consecutive_fails = 6
            states = []

            def _record_state(s):
                states.append(s)
                if s == "Safety Pause":
                    cli.stop_requested = True

            cli.engine._on_state = _record_state

            with patch("fischflow.app.engine.detect_roblox_window", return_value=None):
                ok = cli.engine._perform_safety_cooldown(3)

            self.assertFalse(ok)
            self.assertFalse(cli.running)
            self.assertEqual(states[-1], "Paused (Window Closed)")
        finally:
            cli.stop()
            cli.vision.close()
            settings_manager.apply_settings_dict(orig)


class _MockHTTPResponse:
    def __init__(self, body_bytes, headers=None):
        self._data = body_bytes
        self._pos = 0
        self.headers = headers or {"Content-Length": str(len(body_bytes))}

    def read(self, n=-1):
        if n is None or n < 0:
            chunk = self._data[self._pos:]
            self._pos = len(self._data)
            return chunk
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestAutoUpdater(unittest.TestCase):
    def test_semver_comparison(self):
        self.assertEqual(updater.parse_semver("v1.2.3"), (1, 2, 3))
        self.assertEqual(updater.parse_semver("2.0"), (2, 0))
        self.assertTrue(updater.is_newer_version("v1.0.1", "1.0.0"))
        self.assertTrue(updater.is_newer_version("v1.1.0", "1.0.9"))
        self.assertFalse(updater.is_newer_version("v1.0.0", "1.0.0"))
        self.assertFalse(updater.is_newer_version("v0.9.9", "1.0.0"))

    def test_check_for_updates_mocked_and_offline_error(self):
        import json

        payload = json.dumps({
            "tag_name": "v1.2.0",
            "html_url": "https://github.com/Dimasbdev/Fisch-Flow-Macro/releases/tag/v1.2.0",
            "body": "Bugfixes & updater",
            "assets": [
                {
                    "name": "FischFlow.exe",
                    "browser_download_url": "https://example.com/FischFlow.exe",
                    "size": 12345678,
                }
            ],
        }).encode("utf-8")

        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(payload)):
            info = updater.check_for_updates(current_version="1.0.0")
        self.assertTrue(info["ok"])
        self.assertTrue(info["update_available"])
        self.assertEqual(info["latest_version"], "1.2.0")
        self.assertEqual(info["download_url"], "https://example.com/FischFlow.exe")
        self.assertEqual(info["asset_size"], 12345678)

        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            err = updater.check_for_updates(current_version="1.0.0")
        self.assertFalse(err["ok"])
        self.assertFalse(err["update_available"])
        self.assertIn("offline", err["error"])

    def test_download_update_binary_validates_pe_header_and_size(self):
        valid_pe = b"MZ" + (b"\x90" * 2048)
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "FischFlow.exe.new")
            seen = []
            with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(valid_pe)):
                out = updater.download_update_binary(
                    "https://example.com/FischFlow.exe",
                    dest_path=dest,
                    progress_cb=lambda d, t: seen.append((d, t)),
                )
            self.assertEqual(out, dest)
            self.assertTrue(os.path.exists(dest))
            self.assertFalse(os.path.exists(dest + ".part"))
            self.assertEqual(seen[-1], (len(valid_pe), len(valid_pe)))

            # Reject HTML/invalid bytes pretending to be a Windows .exe
            bad_html = b"<html>404 Not Found</html>" + (b" " * 2048)
            bad_dest = os.path.join(tmpdir, "Bad.exe.new")
            with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(bad_html)):
                with self.assertRaises(ValueError):
                    updater.download_update_binary("https://example.com/Bad.exe", dest_path=bad_dest)
            self.assertFalse(os.path.exists(bad_dest))
            self.assertFalse(os.path.exists(bad_dest + ".part"))

    def test_windows_replace_script_contains_swap_and_relaunch(self):
        script = updater.build_windows_replace_script(
            r"C:\FischFlow\FischFlow.exe.new",
            r"C:\FischFlow\FischFlow.exe",
            pid=4321,
            log_path=r"C:\Temp\fischflow_update.log",
        )
        self.assertIn("PID eq 4321", script)
        self.assertIn("chcp 65001 >NUL", script)
        self.assertIn('set "_MEIPASS2="', script)
        self.assertIn("ping -n 2 127.0.0.1", script)
        self.assertIn('ren "%TARGET%" "FischFlow.exe.old"', script)
        self.assertIn('move /Y "%NEWFILE%" "%TARGET%"', script)
        self.assertIn('ren "%OLDFILE%" "%TARGETNAME%"', script)
        self.assertIn('start "" /D "%TARGETDIR%" "%TARGET%"', script)
        self.assertIn('del "%~f0"', script)

        import subprocess

        emoji_target = "C:\\Users\\Hype\\Documents\\Fisch Tools\U0001fabc\\FischFlow.exe"
        emoji_new = "C:\\Users\\Hype\\Documents\\Fisch Tools\U0001fabc\\FischFlow.exe.new"
        with tempfile.TemporaryDirectory() as tmpdir, patch("subprocess.Popen") as popen_mock, patch(
            "tempfile.gettempdir", return_value=tmpdir
        ):
            bat = updater.launch_windows_self_replace(
                emoji_new,
                target_exe_path=emoji_target,
                pid=9999,
            )
            self.assertTrue(os.path.exists(bat))
            with open(bat, "rb") as bf:
                bat_text = bf.read().decode("ascii")
            self.assertIn("chcp 65001 >NUL", bat_text)
            self.assertIn('ren "%TARGET%" "%TARGETOLDNAME%"', bat_text)
            popen_mock.assert_called_once()
            kwargs = popen_mock.call_args.kwargs
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
            self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
            self.assertEqual(kwargs["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
            self.assertEqual(kwargs["env"]["TARGET"], emoji_target)
            self.assertEqual(kwargs["env"]["NEWFILE"], emoji_new)
            self.assertEqual(kwargs["env"]["TARGETOLDNAME"], "FischFlow.exe.old")

    def test_clean_subprocess_env_and_stale_update_cleanup(self):
        clean = updater.build_clean_subprocess_env({
            "PATH": r"C:\Windows\System32",
            "_MEIPASS": r"C:\Temp\_MEI123",
            "_MEIPASS2": r"C:\Temp\_MEI123",
            "_PYI_ARCHIVE_FILE": r"C:\FischFlow\FischFlow.exe",
            "_PYI_PARENT_PROCESS_LEVEL": "1",
        })
        self.assertEqual(clean, {"PATH": r"C:\Windows\System32"})

        with tempfile.TemporaryDirectory() as tmpdir:
            exe = os.path.join(tmpdir, "FischFlow.exe")
            cfg = os.path.join(tmpdir, "fischflow_settings.json")
            for p in (exe, cfg, exe + ".old", exe + ".new", exe + ".new.part"):
                with open(p, "wb") as f:
                    f.write(b"x")
            updater.cleanup_stale_update_files(exe)
            self.assertTrue(os.path.exists(exe))
            self.assertTrue(os.path.exists(cfg))
            self.assertFalse(os.path.exists(exe + ".old"))
            self.assertFalse(os.path.exists(exe + ".new"))
            self.assertFalse(os.path.exists(exe + ".new.part"))

    def test_main_window_update_banner_and_settings_persistence(self):
        orig = settings_manager.snapshot_config()
        win = MainWindow(persist_settings=False)
        win.show()
        app.processEvents()
        try:
            self.assertFalse(win.update_banner.isVisible())
            self.assertIsNone(win.overlay_manager.hud.update_version)

            win.on_update_check_finished({
                "ok": True,
                "update_available": True,
                "latest_version": "9.9.9",
                "tag_name": "v9.9.9",
                "release_url": "https://github.com/Dimasbdev/Fisch-Flow-Macro/releases/tag/v9.9.9",
                "download_url": "https://example.com/FischFlow.exe",
            })
            self.assertTrue(win.update_banner.isVisible())
            self.assertIn("v9.9.9", win.lbl_update_msg.text())
            self.assertEqual(win.overlay_manager.hud.update_version, "9.9.9")

            win.dismiss_update_banner()
            self.assertFalse(win.update_banner.isVisible())
            self.assertIsNone(win.overlay_manager.hud.update_version)

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "settings.json")
                config.AUTO_CHECK_UPDATES = False
                self.assertTrue(settings_manager.save_settings(path=path))
                settings_manager.reset_to_defaults(persist=False)
                self.assertTrue(config.AUTO_CHECK_UPDATES)
                settings_manager.load_settings(path=path)
                self.assertFalse(config.AUTO_CHECK_UPDATES)
        finally:
            win.close()
            app.processEvents()
            settings_manager.apply_settings_dict(orig)

    def test_cli_test_self_update_flag_invokes_launcher(self):
        from fischflow.app import cli as cli_mod

        with patch.object(sys, "argv", ["main.py", "--test-self-update", "/tmp/FischFlow.exe.new"]), patch(
            "fischflow.app.updater.launch_windows_self_replace"
        ) as mock_launch:
            cli_mod.entry_point()
        mock_launch.assert_called_once_with("/tmp/FischFlow.exe.new")

    def test_pause_clears_live_bar_and_async_request_toggle_starts_cleanly(self):
        orig = settings_manager.snapshot_config()
        win = MainWindow(persist_settings=False)
        try:
            win.worker.running = True
            win.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 120,
                "bar_right": 420,
                "fish_x": 270,
                "frame_width": 762,
                "special_rod": "Astraeus Serenade",
            })
            self.assertEqual(win.vision_widget.bar_left, 120)

            win.worker.running = False
            win.update_status("PAUSED", "#f59e0b")
            self.assertEqual(win.vision_widget.bar_left, -1)
            self.assertEqual(win.vision_widget.fish_x, -1)

            # Stale queued active vision packet arriving after pause must be ignored
            win.update_vision({
                "active": True,
                "bar_found": True,
                "bar_left": 150,
                "bar_right": 450,
                "fish_x": 300,
                "frame_width": 762,
            })
            self.assertEqual(win.vision_widget.bar_left, -1)

            # Async request_toggle queues start without blocking caller thread and cancels cleanly
            win.worker.engine.request_toggle()
            self.assertTrue(win.worker.engine._start_requested)
            win.worker.engine.request_toggle()
            self.assertFalse(win.worker.engine._start_requested)
        finally:
            win.close()
            app.processEvents()
            settings_manager.apply_settings_dict(orig)

    def test_custom_start_pause_and_exit_hotkeys_gui_cli_and_settings(self):
        from PyQt5.QtCore import Qt, QEvent
        from PyQt5.QtGui import QKeyEvent
        from pynput import keyboard as pk
        from fischflow.core.controller import key_matches_binding, normalize_hotkey

        self.assertEqual(normalize_hotkey("f8"), "F8")
        self.assertEqual(normalize_hotkey("p"), "P")
        self.assertTrue(key_matches_binding(pk.Key.f8, "F8"))
        self.assertFalse(key_matches_binding(pk.Key.f5, "F8"))
        self.assertTrue(key_matches_binding(pk.KeyCode.from_char("p"), "P"))

        orig = settings_manager.snapshot_config()
        win = MainWindow(persist_settings=False)
        try:
            self.assertTrue(win.hotkey_panel.isHidden())
            self.assertEqual(win.btn_hotkey_toggle.text(), "▸ Change hotkeys (Start: F5 · Exit: F6)")
            win.toggle_hotkey_panel()
            self.assertFalse(win.hotkey_panel.isHidden())
            self.assertEqual(win.btn_hotkey_toggle.text(), "▾ Change hotkeys (Start: F5 · Exit: F6)")
            self.assertEqual(win.btn_bind_start_hotkey.text(), "Change (F5)")
            self.assertEqual(win.btn_bind_exit_hotkey.text(), "Change (F6)")

            # Bind Start/Pause to F8 via simulated interactive capture
            win.toggle_key_capture("start_pause")
            self.assertEqual(win.btn_bind_start_hotkey.text(), "Press any key...")
            ev_f8 = QKeyEvent(QEvent.KeyPress, Qt.Key_F8, Qt.NoModifier)
            self.assertTrue(win.eventFilter(win.btn_bind_start_hotkey, ev_f8))
            self.assertEqual(config.HOTKEY_START_PAUSE, "F8")
            self.assertEqual(win.btn_bind_start_hotkey.text(), "Change (F8)")
            self.assertEqual(win.btn_hotkey_toggle.text(), "▾ Change hotkeys (Start: F8 · Exit: F6)")
            self.assertEqual(win.btn_toggle.text(), "START (F8)")
            win.update_status("RUNNING", "#10b981")
            self.assertEqual(win.btn_toggle.text(), "PAUSE (F8)")

            # Bind Exit to P
            win.toggle_key_capture("exit")
            ev_p = QKeyEvent(QEvent.KeyPress, Qt.Key_P, Qt.NoModifier, "p")
            self.assertTrue(win.eventFilter(win.btn_bind_exit_hotkey, ev_p))
            self.assertEqual(config.HOTKEY_EXIT, "P")
            self.assertEqual(win.btn_bind_exit_hotkey.text(), "Change (P)")
            self.assertEqual(win.btn_exit.text(), "Exit (P)")

            # Duplicate collision is rejected safely
            win.toggle_key_capture("exit")
            ev_dup = QKeyEvent(QEvent.KeyPress, Qt.Key_F8, Qt.NoModifier)
            self.assertTrue(win.eventFilter(win.btn_bind_exit_hotkey, ev_dup))
            self.assertEqual(config.HOTKEY_EXIT, "P")

            # Persist and reload via settings_manager
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "settings.json")
                self.assertTrue(settings_manager.save_settings(path=path))
                settings_manager.reset_to_defaults(persist=False)
                self.assertEqual(config.HOTKEY_START_PAUSE, "F5")
                self.assertEqual(config.HOTKEY_EXIT, "F6")
                settings_manager.load_settings(path=path)
                self.assertEqual(config.HOTKEY_START_PAUSE, "F8")
                self.assertEqual(config.HOTKEY_EXIT, "P")

            # CLI respects custom hotkeys cleanly
            cli = FischFlowCLI()
            try:
                with patch.object(cli, "toggle_run") as m_tog, patch.object(cli, "stop") as m_stop:
                    cli.on_press(pk.Key.f8)
                    m_tog.assert_called_once()
                    ret = cli.on_press(pk.KeyCode.from_char("p"))
                    m_stop.assert_called_once()
                    self.assertFalse(ret)
            finally:
                cli.vision.close()

            # Rebind Start->F4 and Exit->F5: immediate global hook event / repeat right after bind must NOT close app
            win.toggle_key_capture("start_pause")
            self.assertTrue(win.eventFilter(win.btn_bind_start_hotkey, QKeyEvent(QEvent.KeyPress, Qt.Key_F4, Qt.NoModifier)))
            self.assertEqual(config.HOTKEY_START_PAUSE, "F4")
            win.toggle_key_capture("exit")
            self.assertTrue(win.eventFilter(win.btn_bind_exit_hotkey, QKeyEvent(QEvent.KeyPress, Qt.Key_F5, Qt.NoModifier)))
            self.assertEqual(config.HOTKEY_EXIT, "F5")

            exit_emitted = []
            win.sig_hotkey_exit.connect(lambda: exit_emitted.append(True))
            win._handle_global_key_press(pk.Key.f5)
            QApplication.processEvents()
            self.assertEqual(exit_emitted, [], "Post-bind race/repeat on F5 must not trigger immediate Exit")

            # Auto-repeat KeyPress while capturing stays ignored
            win.toggle_key_capture("exit")
            ev_rep = QKeyEvent(QEvent.KeyPress, Qt.Key_F9, Qt.NoModifier, "", True)
            self.assertTrue(win.eventFilter(win.btn_bind_exit_hotkey, ev_rep))
            self.assertEqual(config.HOTKEY_EXIT, "F5")
            win._stop_key_capture()

            # After key release + suppression cooldown expires, pressing Exit (F5) fires cleanly
            win._handle_global_key_release(pk.Key.f5)
            win._hotkey_suppress_until = 0.0
            win._handle_global_key_press(pk.Key.f5)
            QApplication.processEvents()
            self.assertEqual(len(exit_emitted), 1)
        finally:
            win.close()
            app.processEvents()
            settings_manager.apply_settings_dict(orig)

    def test_start_pause_start_recalls_bobber_with_zero_false_fails(self):
        import threading
        import time
        orig = settings_manager.snapshot_config()
        cli = FischFlowCLI()
        try:
            config.CAST_HOLD_DURATION = 0.01
            config.BOBBER_WAIT_DELAY = 0.01
            config.RESTART_DELAY = 0.01
            config.NO_SHAKE = True

            clicks = []
            cli.mouse_ctrl.press = lambda *a: None
            cli.mouse_ctrl.release = lambda *a: None
            cli.mouse_ctrl.click = lambda btn: clicks.append(btn)
            cli.mouse_ctrl.position = (960, 540)
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": True, "equipped_slot": 2}
            cli.engine._roblox_window_present = True

            shake_calls = {"n": 0}

            def fake_shake():
                shake_calls["n"] += 1
                if shake_calls["n"] == 1:
                    # User presses F5 Pause mid-wait while bobber is in water and Roblox has focus
                    cli.pause_macro()
                    return False
                # After resuming, next cycle catches cleanly!
                return True

            cli.engine.shake_loop = fake_shake
            cli.engine.minigame_loop = lambda: True

            with patch(
                "fischflow.app.engine.inspect_display_environment",
                return_value={"summary": "ok", "warnings": [], "roblox_found": True, "width": 1920, "height": 1080, "window_x": 0, "window_y": 0},
            ), patch("fischflow.app.engine.is_roblox_focused", return_value=True), patch(
                "fischflow.app.engine.detect_roblox_window",
                return_value={"title": "Roblox", "x": 0, "y": 0, "w": 1920, "h": 1080},
            ):
                cli.start_macro()
                t = threading.Thread(target=cli.main_loop, daemon=True)
                t.start()
                deadline = time.time() + 3.0
                while time.time() < deadline and shake_calls["n"] < 1:
                    time.sleep(0.02)
                # Wait briefly until paused cleanly with bobber retracted
                while time.time() < deadline and (cli.running or cli.engine._bobber_out):
                    time.sleep(0.02)
                self.assertEqual(cli.engine.total_fails, 0)
                self.assertFalse(cli.engine._bobber_out)
                self.assertEqual(len(clicks), 1)  # retracted old cast cleanly on Pause

                # Resume fishing -> completes cycle #2 with 0 fails and 1 catch
                cli.start_macro()
                while time.time() < deadline and cli.catch_count < 1:
                    time.sleep(0.02)
                cli.stop()
                t.join(timeout=3.0)

            self.assertEqual(cli.engine.total_fails, 0)
            self.assertEqual(cli.catch_count, 1)
        finally:
            cli.stop()
            cli.vision.close()
            settings_manager.apply_settings_dict(orig)

    @patch.object(config, "BAG_SLOT_KEY", "")
    def test_hotbar_snow_and_no_slot_toggles_on_unstick_or_shake_timeout(self):
        import threading

        orig = settings_manager.snapshot_config()
        cli = FischFlowCLI()
        try:
            gv = GameVision()
            # Bright blue-tinted snow around slots must NEVER false-trigger an equipped slot,
            # while darker translucent empty slots remain visible as hotbar_visible=True.
            f_snow_bg = np.full((1080, 1920, 3), (215, 224, 249), dtype=np.uint8)
            f_snow_bg[1010:1072, 648:1267] = (72, 75, 79)
            hb_snow = gv.detect_hotbar_state(f_snow_bg)
            self.assertTrue(hb_snow["hotbar_visible"])
            self.assertFalse(hb_snow["any_equipped"])
            self.assertIsNone(hb_snow["equipped_slot"])

            # Even a positive detection must not trigger a same-slot reset.
            config.CAST_HOLD_DURATION = 0.01
            config.BOBBER_WAIT_DELAY = 0.01
            config.RESTART_DELAY = 0.01
            pressed = []
            clicked = []
            cli.kb_ctrl.press = lambda k: pressed.append(("press", k))
            cli.kb_ctrl.release = lambda k: pressed.append(("release", k))
            cli.mouse_ctrl.press = lambda *a: None
            cli.mouse_ctrl.release = lambda *a: None
            cli.mouse_ctrl.click = lambda btn: clicked.append(btn)
            cli.mouse_ctrl.position = (960, 540)
            cli.vision.is_pause_menu_open = lambda *a, **kw: False
            cli.vision.detect_hotbar_state = lambda: {"hotbar_visible": True, "any_equipped": True, "equipped_slot": 1}
            cli.engine._bobber_out = False
            cli.cast_fail_count = 2
            cli.force_unstick_recovery()
            self.assertEqual(pressed, [])
            self.assertEqual(clicked, [])

            # Shake timeout recalls only the tracked bobber.
            pressed.clear()
            clicked.clear()
            shake_calls = {"n": 0}

            def fake_shake():
                shake_calls["n"] += 1
                if shake_calls["n"] == 1:
                    return False  # Simulate Shake timeout after missed cast
                cli.stop_requested = True
                return True

            cli.engine.shake_loop = fake_shake
            cli.engine.minigame_loop = lambda: True
            cli.engine._roblox_window_present = False
            cli.running = True
            cli.stop_requested = False
            t = threading.Thread(target=cli.main_loop, daemon=True)
            t.start()
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(len(clicked), 1)
            self.assertFalse(any(action == "press" for action, _ in pressed), pressed)
        finally:
            cli.stop()
            cli.vision.close()
            settings_manager.apply_settings_dict(orig)


if __name__ == "__main__":
    unittest.main()

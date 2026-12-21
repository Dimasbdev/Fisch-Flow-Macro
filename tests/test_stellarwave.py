"""
Tests for Stellarwave Melody rod support, vision detection (normal + Zodiac Wheel),
safe Zodiac sign clicking controller, resolution scaling, BarOverlay, and GUI/settings sync.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import QApplication

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.app import settings as settings_manager
from fischflow.core import config
from fischflow.core import rods
from fischflow.core.controller import Button, ReelController, StellarwaveController
from fischflow.ui.main_window import MainWindow
from fischflow.ui.overlay import BarOverlay
from fischflow.vision import GameVision
from fischflow.vision.stellarwave import (
    _BAR_GRAD_RGB,
    _ZODIAC_TPL,
    StellarwaveState,
    ZODIAC_NAMES,
    detect_stellarwave,
)

app = QApplication.instance() or QApplication(sys.argv)


class _FakeMouse:
    def __init__(self):
        self._pos = (0, 0)
        self.moves = []
        self.events = []

    @property
    def position(self):
        return self._pos

    @position.setter
    def position(self, val):
        self._pos = (int(val[0]), int(val[1]))
        self.moves.append(self._pos)

    def press(self, btn):
        self.events.append(("press", btn, self._pos))

    def release(self, btn):
        self.events.append(("release", btn, self._pos))


def _make_synthetic_stellarwave_frame(
    bar_left=620,
    bar_right=1080,
    fish_x=850,
    zodiac_active=False,
    lit_count=0,
    slot_to_glyph=None,
    crop_to_monitor=False,
):
    """Synthesize a 1920x1080 (or MONITOR_STELLARWAVE cropped) RGB frame."""
    h, w = 1080, 1920
    if zodiac_active:
        frame = np.full((h, w, 3), (10, 10, 18), dtype=np.uint8)
    else:
        frame = np.full((h, w, 3), (55, 85, 115), dtype=np.uint8)

    bar_top = 908
    bar_bot = 968
    bw = max(1, bar_right - bar_left)
    u = np.clip((np.arange(bar_left, bar_right + 1) - bar_left) / float(bw), 0.0, 0.999)
    bidx = np.clip((u * 64.0).astype(np.int32), 0, 63)
    grad_row = _BAR_GRAD_RGB[bidx].astype(np.uint8)
    frame[bar_top:bar_bot, bar_left : bar_right + 1] = grad_row[None, :, :]

    # Icy needle shaft across catching bar + tip cap right above bar
    nx0 = max(0, fish_x - 3)
    nx1 = min(w, fish_x + 4)
    frame[898:908, nx0:nx1] = (210, 225, 245)
    frame[908:968, nx0:nx1] = (185, 195, 245)

    # Overhead orange music note head
    ox0 = max(0, fish_x - 6)
    ox1 = min(w, fish_x + 7)
    frame[866:884, ox0:ox1] = (255, 145, 50)

    if zodiac_active:
        sb = 0.75
        star_y = int(round(0.7398 * h))
        star_pitch = 0.0625 * h
        for i in range(12):
            sx = int(round(w / 2.0 + (i - 5.5) * star_pitch))
            col = (240, 240, 248) if i < lit_count else (85, 65, 125)
            frame[star_y - 11 : star_y + 12, sx - 11 : sx + 12] = col

        if slot_to_glyph:
            slot_pitch = 115.5 * (w / 2560.0)
            sz = int(round(64.0 * sb))
            y0_sym = int(round(bar_top + 11.0 * sb))
            for k, glyph_idx in slot_to_glyph.items():
                cx = w / 2.0 + (k - 5.5) * slot_pitch
                x0_sym = int(round(cx - sz / 2.0))
                tpl = _ZODIAC_TPL[glyph_idx]
                for ty in range(16):
                    py0 = y0_sym + ty * 3
                    py1 = py0 + 3
                    for tx in range(16):
                        val = float(tpl[ty, tx])
                        if val >= 0.45:
                            px0 = x0_sym + tx * 3
                            px1 = px0 + 3
                            frame[py0:py1, px0:px1] = (245, 238, 252)

    if crop_to_monitor:
        mon = config.MONITOR_STELLARWAVE
        return frame[mon["top"] : mon["top"] + mon["height"], mon["left"] : mon["left"] + mon["width"]].copy()
    return frame


class TestStellarwaveSupport(unittest.TestCase):
    def setUp(self):
        self._saved_cfg = settings_manager.snapshot_config()
        config.update_screen_resolution(1920, 1080, 0, 0)

    def tearDown(self):
        settings_manager.apply_settings_dict(self._saved_cfg)
        config.update_screen_resolution(1920, 1080, 0, 0)

    def test_rod_profile_and_resolution_monitor(self):
        for alias in ("Stellarwave Melody", "stellarwave", "stellar", "melody"):
            self.assertEqual(rods.resolve_rod_name(alias), "Stellarwave Melody")

        prof = rods.get_rod_profile("Stellarwave Melody")
        self.assertTrue(prof.is_stellarwave)
        self.assertEqual(prof.has_tuning_panel, "stellarwave")
        self.assertGreater(rods.get_stopping_multiplier("Stellarwave Melody"), 2.0)

        mon = config.MONITOR_STELLARWAVE
        star_y = int(round(0.7398 * 1080))
        self.assertLessEqual(mon["top"], star_y - 12)
        self.assertGreaterEqual(mon["top"] + mon["height"], config.BAR_BOTTOM)
        self.assertEqual(mon["width"], config.STELLARWAVE_BAR_RIGHT - config.STELLARWAVE_BAR_LEFT)

        res2k = config.update_screen_resolution(2560, 1440, 10, 20)
        self.assertGreater(res2k["width"], 1920)
        self.assertGreater(config.MONITOR_STELLARWAVE["width"], mon["width"])
        self.assertEqual(config.MONITOR_STELLARWAVE["left"], config.STELLARWAVE_BAR_LEFT)

    def test_vision_detects_normal_and_zodiac_wheel_synthetic(self):
        state = StellarwaveState()
        full_normal = _make_synthetic_stellarwave_frame(bar_left=600, bar_right=1050, fish_x=1140, zodiac_active=False)
        res_norm = detect_stellarwave(full_normal, state=state)
        self.assertTrue(res_norm["bar_found"])
        self.assertTrue(res_norm["fish_found"])
        self.assertLessEqual(abs(res_norm["bar_left"] - 600), 6)
        self.assertLessEqual(abs(res_norm["bar_right"] - 1050), 6)
        self.assertLessEqual(abs(res_norm["fish_x"] - 1140), 6)
        self.assertFalse(res_norm["zodiac_active"])

        # Cropped MONITOR_STELLARWAVE during Zodiac Wheel (2 stars lit -> target Gemini at slot 8)
        slot_map = {k: (k + 4) % 12 for k in range(12)}  # Gemini (2) is at slot 10? Wait: (k+4)%12 == 2 -> k=10
        gemini_slot = next(k for k, g in slot_map.items() if g == 2)
        cropped_zodiac = _make_synthetic_stellarwave_frame(
            bar_left=520,
            bar_right=1120,
            fish_x=860,
            zodiac_active=True,
            lit_count=2,
            slot_to_glyph=slot_map,
            crop_to_monitor=True,
        )
        gv = GameVision(1920, 1080)
        res_z = gv.detect_bar_and_fish(cropped_zodiac, special_rod="Stellarwave Melody")
        self.assertTrue(res_z["bar_found"])
        self.assertTrue(res_z["fish_found"])
        self.assertTrue(res_z["zodiac_active"])
        self.assertEqual(res_z["lit_count"], 2)
        self.assertEqual(res_z["target_sign"], "Gemini")
        self.assertEqual(res_z["click_slot"], gemini_slot)
        self.assertGreater(res_z["click_screen_x"], config.STELLARWAVE_BAR_LEFT)
        self.assertLess(res_z["click_screen_x"], config.STELLARWAVE_BAR_RIGHT)

        # Idle blue/white snow strip without pastel->pink->purple bar must NEVER report active=True
        snow_frame = np.full((216, 1076, 3), (205, 220, 242), dtype=np.uint8)
        snow_frame[10:25, 130:136] = (210, 225, 245)  # snow highlight matching needle RGB
        gv_idle = GameVision(1920, 1080)
        res_idle = gv_idle.detect_bar_and_fish(snow_frame, special_rod="Stellarwave Melody")
        self.assertFalse(res_idle["bar_found"])
        self.assertFalse(res_idle["active"])

    def test_real_stellarwave_screenshots_when_present(self):
        import cv2

        p_basic = "/home/df/Pictures/barstellar2.png"
        p_zodiac = "/home/df/Pictures/stellarwave.png"
        if not (os.path.exists(p_basic) and os.path.exists(p_zodiac)):
            self.skipTest("Real Stellarwave screenshots not present in /home/df/Pictures")

        img_basic = cv2.cvtColor(cv2.imread(p_basic), cv2.COLOR_BGR2RGB)
        img_zodiac = cv2.cvtColor(cv2.imread(p_zodiac), cv2.COLOR_BGR2RGB)

        gv = GameVision(1920, 1080)
        rb = gv.detect_bar_and_fish(img_basic, special_rod="Stellarwave Melody")
        self.assertTrue(rb["bar_found"])
        self.assertTrue(rb["fish_found"])
        self.assertFalse(rb["zodiac_active"])

        rz = gv.detect_bar_and_fish(img_zodiac, special_rod="Stellarwave Melody")
        self.assertTrue(rz["bar_found"])
        self.assertTrue(rz["fish_found"])
        self.assertTrue(rz["zodiac_active"])
        self.assertEqual(rz["lit_count"], 2)
        self.assertEqual(rz["target_sign"], "Gemini")
        self.assertEqual(rz["click_slot"], 6)

    def test_stellarwave_controller_safe_clicking_and_cursor_park(self):
        fake_mouse = _FakeMouse()
        reel = ReelController(mouse_controller=fake_mouse)
        ctrl = StellarwaveController(mouse_controller=fake_mouse)
        vstate = StellarwaveState()

        base_info = {
            "active": True,
            "bar_found": True,
            "bar_left": 200,
            "bar_right": 550,
            "bar_center": 375,
            "fish_found": True,
            "fish_x": 380,
            "zodiac_active": True,
            "lit_count": 2,
            "click_slot": 6,
            "click_screen_x": 1003,
            "click_screen_y": 936,
            "target_sign": "Gemini",
        }

        with patch("fischflow.core.controller.time.sleep", return_value=None):
            # 1. Disabled via config -> never click
            config.STELLARWAVE_CLICK_SIGNS = False
            self.assertIsNone(ctrl.update(base_info, reel_ctrl=reel, vision_state=vstate, now=1.0))
            self.assertEqual(ctrl.click_count, 0)

            # 2. Enabled, but fish far outside catching bar -> skip click so reel tracks fish
            config.STELLARWAVE_CLICK_SIGNS = True
            outside = dict(base_info, fish_x=720)
            self.assertIsNone(ctrl.update(outside, reel_ctrl=reel, vision_state=vstate, now=1.1))
            self.assertEqual(ctrl.click_count, 0)

            # 3. Fish inside catching bar while holding -> release reel, hover+nudge+click, park cursor
            reel.is_holding = True
            res = ctrl.update(base_info, reel_ctrl=reel, vision_state=vstate, now=1.5)
            self.assertEqual(res, "Gemini")
            self.assertEqual(ctrl.click_count, 1)
            self.assertFalse(reel.is_holding)
            self.assertIn((1003, 936), fake_mouse.moves)
            self.assertIn((1004, 936), fake_mouse.moves)
            self.assertEqual(fake_mouse.position, (config.CAST_POS_X, config.CAST_POS_Y))
            self.assertTrue(any(ev[0] == "press" and ev[1] == Button.left for ev in fake_mouse.events))

            # 4. Same lit_count immediately after -> cooldown prevents double-click spam
            self.assertIsNone(ctrl.update(base_info, reel_ctrl=reel, vision_state=vstate, now=1.7))
            self.assertEqual(ctrl.click_count, 1)

            # 5. Lit count advances to 3 (Cancer at slot 4) -> unlocks immediately & finalizes slot 6
            next_info = dict(
                base_info,
                lit_count=3,
                click_slot=4,
                click_screen_x=830,
                target_sign="Cancer",
            )
            res2 = ctrl.update(next_info, reel_ctrl=reel, vision_state=vstate, now=1.75)
            self.assertEqual(res2, "Cancer")
            self.assertIn(6, vstate.clicked_slots)
            self.assertEqual(ctrl.click_count, 2)

    def test_gui_panel_settings_persistence_and_overlay(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = os.path.join(tmpdir, "fischflow_settings.json")
            win = MainWindow(persist_settings=False)
            try:
                idx = win.combo_rod.findText("Stellarwave Melody")
                self.assertGreaterEqual(idx, 0)
                win.combo_rod.setCurrentIndex(idx)
                self.assertIs(win.rod_tuning_slot.currentWidget(), win.stellarwave_group)

                win.chk_stellar_click_signs.setChecked(False)
                win.spin_stellar_stopping.setValue(4.2)
                self.assertFalse(config.STELLARWAVE_CLICK_SIGNS)
                self.assertAlmostEqual(config.STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER, 4.2, places=2)

                self.assertTrue(settings_manager.save_settings(settings_path))
                config.STELLARWAVE_CLICK_SIGNS = True
                config.STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER = 3.0
                self.assertTrue(settings_manager.load_settings(settings_path))
                self.assertFalse(config.STELLARWAVE_CLICK_SIGNS)
                self.assertAlmostEqual(config.STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER, 4.2, places=2)

                win.reset_user_settings()
                self.assertTrue(config.STELLARWAVE_CLICK_SIGNS)
                self.assertAlmostEqual(config.STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER, 3.0, places=2)
                self.assertTrue(win.chk_stellar_click_signs.isChecked())
                self.assertAlmostEqual(win.spin_stellar_stopping.value(), 3.0, places=2)
            finally:
                win.close()

        # Overlay paints safely for Stellarwave Melody
        ov = BarOverlay()
        ov.set_special_rod("Stellarwave Melody")
        ov.info = {
            "active": True,
            "bar_found": True,
            "bar_left": 180,
            "bar_right": 520,
            "fish_found": True,
            "fish_x": 350,
            "special_rod": "Stellarwave Melody",
            "zodiac_active": True,
            "lit_count": 2,
            "target_sign": "Gemini",
        }
        img = QImage(ov.width(), ov.height(), QImage.Format_ARGB32)
        img.fill(0)
        painter = QPainter(img)
        ov.render(painter)
        painter.end()
        ov.close()


if __name__ == "__main__":
    unittest.main()

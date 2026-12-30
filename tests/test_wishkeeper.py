"""
Unit test suite for Santa's Wishkeeper special rod (FischFlow).
Tests:
1. Rod profile registry & CLI resolution (--wishkeeper, --santa, aliases).
2. Red pill bar detection (ignoring wide white Santa sack mouth & anti-shrink clamping).
3. Slate-blue fish needle detection both outside (track) and inside (red bar).
4. Extended MONITOR_BAR_STANDARD crop & idle snow background rejection.
5. WishkeeperGiftController state machine (unlock gate, charge, launch, safety abort, landing blend, safe mode).
6. Settings schema round-trip for Wishkeeper options.
"""

import os
import sys
import unittest
from unittest.mock import patch
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fischflow.core import config
from fischflow.core.rods import list_rod_profiles, resolve_rod_name, get_rod_profile
from fischflow.core.controller import ReelController, WishkeeperGiftController
from fischflow.vision import GameVision, _wishkeeper_bar_mask, _detect_wishkeeper_fish, WishkeeperGiftTracker
from fischflow.app import settings as settings_manager
import main as cli_main


class MockMouse:
    def __init__(self):
        self.events = []
        self.held = False

    def press(self, btn):
        self.events.append(("press", btn))
        self.held = True

    def release(self, btn):
        self.events.append(("release", btn))
        self.held = False


def _make_wishkeeper_frame(
    bar_l=180,
    bar_r=583,
    fish_x=380,
    w=762,
    h=90,
    track_top=18,
    track_h=28,
    sack_mouth_wide=False,
    bg_color=(210, 228, 242),
    draw_bar=True,
    draw_fish=True,
):
    """Build a synthetic Santa's Wishkeeper RGB frame (snow background, charcoal track, red pill, slate needle)."""
    frame = np.full((h, w, 3), bg_color, dtype=np.uint8)
    y0 = track_top
    y1 = min(h, y0 + track_h)
    # Dark charcoal track
    frame[y0:y1, :] = (48, 53, 58)
    if draw_bar and bar_l >= 0 and bar_r >= bar_l:
        frame[y0:y1, bar_l:bar_r + 1] = (219, 45, 54)
        # Subtle dark-red inner edges
        frame[y0:y1, bar_l:min(bar_r + 1, bar_l + 3)] = (140, 28, 34)
        frame[y0:y1, max(bar_l, bar_r - 2):bar_r + 1] = (140, 28, 34)
        if sack_mouth_wide:
            # Wide cream-white Santa sack mouth stretching across the top ~36% of the red bar
            mouth_h = max(6, int(round(track_h * 0.36)))
            ml = min(bar_r, bar_l + 18)
            mr = max(ml + 1, bar_r - 18)
            frame[max(0, y0 - 4):y0 + mouth_h, ml:mr] = (238, 236, 232)
    if draw_fish and 0 <= fish_x < w:
        fl = max(0, fish_x - 3)
        fr = min(w, fish_x + 4)
        frame[y0:y1, fl:fr] = (68, 76, 88)
    return frame


class TestWishkeeperProfile(unittest.TestCase):
    def test_profile_and_cli_aliases(self):
        names = [p.name for p in list_rod_profiles()]
        self.assertIn("Santa's Wishkeeper", names)
        self.assertEqual(resolve_rod_name("wishkeeper"), "Santa's Wishkeeper")
        self.assertEqual(resolve_rod_name("santa"), "Santa's Wishkeeper")
        self.assertEqual(resolve_rod_name("Santa's Wishkeeper"), "Santa's Wishkeeper")
        profile = get_rod_profile("Santa's Wishkeeper")
        self.assertTrue(profile.is_wishkeeper)
        self.assertEqual(profile.has_tuning_panel, "wishkeeper")
        self.assertEqual(profile.stop_mult_attr, "WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER")

        for argv in (
            ["main.py", "--wishkeeper"],
            ["main.py", "--santa"],
            ["main.py", "--santas-wishkeeper"],
            ["main.py", "--rod", "wishkeeper"],
            ["main.py", "--rod=santa's wishkeeper"],
        ):
            with patch.object(sys, "argv", argv):
                self.assertEqual(cli_main.resolve_cli_rod(), "Santa's Wishkeeper")

    def test_settings_schema_includes_wishkeeper(self):
        snap = settings_manager.snapshot_config()
        self.assertIn("wishkeeper_collect_gifts", snap)
        self.assertIn("wishkeeper_gift_hold_s", snap)
        self.assertIn("wishkeeper_stopping_distance_multiplier", snap)


class TestWishkeeperVision(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision(1920, 1080)

    def test_detects_red_bar_and_fish_outside_and_inside(self):
        # Fish outside bar (over dark charcoal track)
        f1 = _make_wishkeeper_frame(bar_l=280, bar_r=683, fish_x=150)
        r1 = self.gv.detect_bar_and_fish(f1, special_rod="Santa's Wishkeeper")
        self.assertTrue(r1["active"])
        self.assertTrue(r1["bar_found"])
        self.assertAlmostEqual(r1["bar_left"], 280, delta=3)
        self.assertAlmostEqual(r1["bar_right"], 683, delta=3)
        self.assertTrue(r1["fish_found"])
        self.assertAlmostEqual(r1["fish_x"], 150, delta=4)
        self.assertEqual(r1["special_rod"], "Santa's Wishkeeper")

        # Fish inside red bar
        self.gv.reset()
        f2 = _make_wishkeeper_frame(bar_l=180, bar_r=583, fish_x=390)
        r2 = self.gv.detect_bar_and_fish(f2, special_rod="Santa's Wishkeeper")
        self.assertTrue(r2["bar_found"])
        self.assertTrue(r2["fish_found"])
        self.assertAlmostEqual(r2["fish_x"], 390, delta=4)

    def test_ignores_wide_white_sack_mouth(self):
        f = _make_wishkeeper_frame(bar_l=200, bar_r=560, fish_x=310, sack_mouth_wide=True)
        r = self.gv.detect_bar_and_fish(f, special_rod="Santa's Wishkeeper")
        self.assertTrue(r["bar_found"])
        self.assertAlmostEqual(r["bar_left"], 200, delta=4)
        self.assertAlmostEqual(r["bar_right"], 560, delta=4)
        self.assertTrue(r["fish_found"])
        self.assertAlmostEqual(r["fish_x"], 310, delta=4)

    def test_no_anti_shrink_clamp_when_squeezing_for_gifts(self):
        # Establish wide ~404px baseline
        for _ in range(5):
            f_wide = _make_wishkeeper_frame(bar_l=180, bar_r=583, fish_x=380)
            self.gv.detect_bar_and_fish(f_wide, special_rod="Santa's Wishkeeper")
        # Single-frame diagonal slash bisecting bar (404 -> 200) must be ignored (no false abort)
        f_slash = _make_wishkeeper_frame(bar_l=180, bar_r=380, fish_x=380)
        r_slash = self.gv.detect_bar_and_fish(f_slash, special_rod="Santa's Wishkeeper")
        self.assertTrue(r_slash["bar_found"])
        self.assertGreater(r_slash["bar_right"] - r_slash["bar_left"] + 1, 350)
        # Gradual real squeezing (404 -> 340 -> 280 -> 220) MUST track accurately without anti-shrink clamping
        for bl, br in ((210, 550), (240, 520), (270, 490)):
            f_sq = _make_wishkeeper_frame(bar_l=bl, bar_r=br, fish_x=380)
            r_sq = self.gv.detect_bar_and_fish(f_sq, special_rod="Santa's Wishkeeper")
        self.assertTrue(r_sq["bar_found"])
        width = r_sq["bar_right"] - r_sq["bar_left"] + 1
        self.assertLess(width, 250, f"Expected squeezed width <250px, got {width}")
        self.assertAlmostEqual(r_sq["bar_left"], 270, delta=4)
        self.assertAlmostEqual(r_sq["bar_right"], 490, delta=4)

    def test_idle_snow_background_returns_inactive(self):
        idle = np.full((90, 762, 3), (210, 228, 242), dtype=np.uint8)
        r = self.gv.detect_bar_and_fish(idle, special_rod="Santa's Wishkeeper")
        self.assertFalse(r["active"])
        self.assertFalse(r["bar_found"])

    def test_mask_rejects_snow_and_track(self):
        sample = np.array([[[219, 45, 54], [210, 228, 242], [48, 53, 58], [68, 76, 88]]], dtype=np.uint8)
        m = _wishkeeper_bar_mask(sample)[0]
        self.assertTrue(bool(m[0]))
        self.assertFalse(bool(m[1]))
        self.assertFalse(bool(m[2]))
        self.assertFalse(bool(m[3]))

    def test_gift_tracker_detects_real_falling_gift_and_ignores_static_blob(self):
        tr = WishkeeperGiftTracker()
        # Snow background with a static red hair/prop blob at center
        bg = np.full((280, 762, 3), (210, 228, 242), dtype=np.uint8)
        bg[30:80, 355:405] = (170, 75, 80)
        # Warm up background
        for t in (0.0, 0.05, 0.10):
            res = tr.update(bg.copy(), now=t, full_w=762)
            self.assertFalse(res["gift_airborne"])
            self.assertEqual(res["gift_drop_x"], -1)

        # Gift rising up on the right (y=220 -> 140 -> 60 at x=600)
        for t, gy in ((0.15, 220), (0.20, 140), (0.25, 60)):
            f = bg.copy()
            f[gy - 25:gy + 25, 575:625] = (206, 75, 46)
            res = tr.update(f, now=t, full_w=762)
        self.assertTrue(res["gift_airborne"])
        self.assertEqual(len(res["gifts_up"]), 1)
        self.assertAlmostEqual(res["gifts_up"][0]["x"], 600, delta=12)
        self.assertEqual(res["gift_drop_x"], -1)  # Still rising, not falling yet

        # Gift falling down on the left (y=50 -> 130 -> 210 at x=180)
        for t, gy in ((0.70, 50), (0.75, 130), (0.80, 210)):
            f = bg.copy()
            f[gy - 25:gy + 25, 155:205] = (206, 75, 46)
            res = tr.update(f, now=t, full_w=762)
        self.assertTrue(res["gift_airborne"])
        self.assertEqual(len(res["gifts_down"]), 1)
        self.assertAlmostEqual(res["gift_drop_x"], 180, delta=12)

        # Diagonal gift drifting left (x=360->300 while y=40->160) predicts land_x ahead of current x
        tr.reset()
        for t in (0.0, 0.05):
            tr.update(bg.copy(), now=t, full_w=762)
        seen = None
        for t, gx, gy in ((0.10, 360, 40), (0.14, 340, 80), (0.18, 320, 120), (0.22, 300, 160)):
            f = bg.copy()
            f[gy - 25:gy + 25, gx - 25:gx + 25] = (40, 190, 80)
            res_d = tr.update(f, now=t, full_w=762)
            if res_d["gifts_down"]:
                seen = res_d
        self.assertIsNotNone(seen)
        self.assertLess(seen["gift_drop_x"], seen["gifts_down"][0]["x"])

        # Same track rising up then reversing at apex inside sky must flip to 'down' without crossing y0
        tr.reset()
        for t in (0.0, 0.05):
            tr.update(bg.copy(), now=t, full_w=762)
        for t, gy in ((0.10, 220), (0.14, 150), (0.18, 80), (0.22, 60), (0.26, 90), (0.30, 130)):
            f = bg.copy()
            f[gy - 25:gy + 25, 475:525] = (40, 190, 80)
            res_a = tr.update(f, now=t, full_w=762)
        self.assertEqual(len(res_a["gifts_down"]), 1)
        self.assertEqual(len(res_a["gifts_up"]), 0)


class TestWishkeeperGiftController(unittest.TestCase):
    def _info(self, bar_l=180, bar_r=580, fish_x=380, fw=762, gifts_up=None, gifts_down=None, drop_x=-1):
        gup = gifts_up or []
        gdn = gifts_down or []
        return {
            "active": True,
            "bar_found": True,
            "bar_left": bar_l,
            "bar_right": bar_r,
            "bar_center": (bar_l + bar_r) // 2,
            "fish_found": True,
            "fish_x": fish_x,
            "frame_width": fw,
            "special_rod": "Santa's Wishkeeper",
            "gifts_up": gup,
            "gifts_down": gdn,
            "gift_airborne": bool(gup or gdn or drop_x >= 0),
            "gift_drop_x": drop_x,
        }

    def test_safe_mode_disables_gift_charging(self):
        mm = MockMouse()
        rc = ReelController(mouse_controller=mm)
        wk = WishkeeperGiftController()
        with patch.object(config, "WISHKEEPER_COLLECT_GIFTS", False):
            for t in (0.0, 2.2, 2.5, 3.0):
                ev = wk.step(self._info(), rc, now=t)
                self.assertEqual(ev, "")
                self.assertEqual(wk.state, "idle")
                self.assertEqual(wk.pulse_count, 0)
            # Safe mode still biases toward a real falling gift spawned by normal PWM
            inf_dn = self._info(200, 600, 400, gifts_down=[{"x": 490, "y": 240, "vy": 1200.0}], drop_x=490)
            wk.step(inf_dn, rc, now=3.2)
            self.assertEqual(wk.state, "idle")
            self.assertIn("target_x", inf_dn)
            self.assertGreater(inf_dn["target_x"], 400)

    def test_no_false_launch_without_sky_gift_confirmation(self):
        mm = MockMouse()
        rc = ReelController(mouse_controller=mm)
        wk = WishkeeperGiftController()
        with patch.object(config, "WISHKEEPER_COLLECT_GIFTS", True), \
             patch.object(config, "WISHKEEPER_GIFT_HOLD_S", 0.60), \
             patch.object(config, "WISHKEEPER_GIFT_COOLDOWN_S", 1.6):
            # Opening lock: stationary bar/fish at t=0.0..0.9 should not charge
            self.assertEqual(wk.step(self._info(180, 580, 380), rc, now=0.0), "")
            self.assertEqual(wk.state, "idle")
            self.assertEqual(wk.step(self._info(195, 595, 395), rc, now=0.4), "")
            self.assertEqual(wk.state, "idle")

            # After unlock window (t>=1.0 and fish moved >=24px from settled init_fish_x)
            rc.fish_vel = 0.0
            wk.step(self._info(180, 580, 425), rc, now=1.1)
            rc.fish_vel = 0.0
            if wk.state == "idle":
                wk.step(self._info(180, 580, 425), rc, now=1.2)
            if wk.state == "prep_release":
                wk.step(self._info(180, 580, 425), rc, now=1.26)
            self.assertEqual(wk.state, "charging")
            self.assertTrue(rc.is_holding)
            charge_t = wk.charge_start_t

            # Release at +0.62s WITHOUT any sky gift yet -> MUST NOT claim gift launched or emit drop_x!
            inf_rel = self._info(250, 610, 425)
            ev_rel = wk.step(inf_rel, rc, now=charge_t + 0.62)
            self.assertEqual(ev_rel, "charge_release")
            self.assertFalse(rc.is_holding)
            self.assertEqual(wk.pulse_count, 0)
            self.assertEqual(inf_rel["gift_drop_x"], -1)
            self.assertEqual(inf_rel["gift_state"], "idle")

            # Real rising gift confirmed by tracker -> increments pulse_count & emits gift_airborne
            inf_up = self._info(250, 610, 425, gifts_up=[{"x": 450, "y": 140, "vy": -1200.0}])
            ev_up = wk.step(inf_up, rc, now=charge_t + 0.78)
            self.assertEqual(ev_up, "gift_airborne:1")
            self.assertEqual(wk.pulse_count, 1)
            self.assertEqual(inf_up["gift_state"], "launching")
            self.assertEqual(inf_up["gift_drop_x"], -1)

            # Real falling gift at x=490 -> exposes true drop_x and biases target safely toward it
            inf_dn = self._info(250, 610, 425, gifts_down=[{"x": 490, "y": 240, "vy": 1200.0}], drop_x=490)
            wk.step(inf_dn, rc, now=charge_t + 1.55)
            self.assertEqual(inf_dn["gift_state"], "falling")
            self.assertEqual(inf_dn["gift_drop_x"], 490)
            self.assertIn("target_x", inf_dn)
            self.assertGreater(inf_dn["target_x"], 425)

    def test_safety_abort_when_fish_slips_left_or_bar_narrow(self):
        mm = MockMouse()
        rc = ReelController(mouse_controller=mm)
        wk = WishkeeperGiftController()
        with patch.object(config, "WISHKEEPER_COLLECT_GIFTS", True), \
             patch.object(config, "WISHKEEPER_GIFT_HOLD_S", 1.2):
            wk.state = "charging"
            wk.minigame_start_t = 0.0
            wk.seen_unlock = True
            wk.charge_start_t = 2.0
            rc.hold(allow_resend=False)

            ev = wk.step(self._info(220, 580, 235), rc, now=2.2)
            self.assertEqual(ev, "abort")
            self.assertEqual(wk.state, "idle")
            self.assertFalse(rc.is_holding)

            wk.state = "charging"
            wk.charge_start_t = 4.0
            rc.hold(allow_resend=False)
            ev2 = wk.step(self._info(300, 410, 355), rc, now=4.55)
            self.assertEqual(ev2, "charge_release")
            self.assertEqual(wk.state, "idle")
            self.assertFalse(rc.is_holding)

    def test_margin_aware_stop_and_right_wall_charge(self):
        mm = MockMouse()
        rc = ReelController(mouse_controller=mm)
        wk = WishkeeperGiftController()
        with patch.object(config, "WISHKEEPER_COLLECT_GIFTS", True), \
             patch.object(config, "WISHKEEPER_GIFT_HOLD_S", 1.2):
            wk.minigame_start_t = 0.0
            wk.seen_unlock = True

            # Fish too close to left edge (bar_l=200, fish=250 -> margin 50 < 72): must NOT start burst
            rc.fish_vel = 0.0
            wk.step(self._info(200, 600, 250), rc, now=2.0)
            self.assertEqual(wk.state, "idle")

            # Fish pinned cleanly at right wall (bar_r=760, fish=650 -> safe left room): starts burst (via prep_release if already holding)
            rc.release(force=True)
            rc.prev_fish_x = 650
            rc.fish_vel = 0.0
            wk.cooldown_until = 0.0
            ev = wk.step(self._info(360, 760, 650), rc, now=2.2)
            if wk.state == "prep_release":
                ev = wk.step(self._info(360, 760, 650), rc, now=2.26)
            self.assertEqual(ev, "charge_start")
            self.assertEqual(wk.state, "charging")

            # Fish fleeing left inside margin buffer (not at right wall): must abort immediately
            wk.charge_start_t = 2.2
            rc.fish_vel = -120.0
            ev_flee = wk.step(self._info(200, 600, 280), rc, now=2.35)
            self.assertEqual(ev_flee, "abort")
            self.assertEqual(wk.state, "idle")
            self.assertFalse(rc.is_holding)

    def test_falling_gift_far_from_fish_is_ignored_for_steering(self):
        mm = MockMouse()
        rc = ReelController(mouse_controller=mm)
        wk = WishkeeperGiftController()
        wk.minigame_start_t = 0.0
        wk.seen_unlock = True

        inf = self._info(100, 460, 200, gifts_down=[{"x": 650, "y": 240, "vy": 1200.0}], drop_x=650)
        wk.step(inf, rc, now=5.75)
        self.assertNotIn("target_x", inf)
        self.assertEqual(inf["gift_drop_x"], 650)  # Overlay still shows real gift X truthfully


if __name__ == "__main__":
    unittest.main()

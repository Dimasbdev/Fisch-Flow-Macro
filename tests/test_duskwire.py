"""Unit tests for Duskwire special rod config, vision, controller, and overlay."""

import os
import sys
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fischflow.core import config
from fischflow.core.rods import get_rod_profile, get_stopping_multiplier, resolve_rod_name
from fischflow.core.controller import ReelController
from fischflow.vision import GameVision, DuskwireScanner, detect_duskwire
from fischflow.app.settings import load_settings, save_settings


def _draw_duskwire_scene(
    w: int = 786,
    h: int = 118,
    bt: int = 18,
    bb: int = 58,
    bl: int = 317,
    bw: int = 116,
    fish_x: int | None = 392,
    lit: bool = True,
    snow: bool = False,
    progress_bar: bool = True,
    sparks: list[tuple[int, int]] | None = None,
    show_note: bool = True,
    bg_rgb: tuple[int, int, int] | None = None,
    track_rgb: tuple[int, int, int] | None = None,
    protruding_track: bool = True,
) -> np.ndarray:
    """Synthesize a realistic Duskwire frame matching observed 1080p RGB signatures."""
    sx = float(w) / 786.0
    sy = float(h) / 118.0
    bg = bg_rgb if bg_rgb is not None else ((232, 238, 246) if snow else (6, 9, 15))
    frame = np.full((h, w, 3), bg, dtype=np.uint8)

    # Outer catching track (~31px tall inside 41px bar caps over bright ground)
    pad5 = max(1, int(round(5.0 * sy))) if (protruding_track and (snow or bg_rgb is not None)) else 0
    trk_t = bt + pad5
    trk_b = max(trk_t + 4, bb - pad5)
    track_col = track_rgb if track_rgb is not None else ((84, 88, 100) if snow else (6, 9, 15))
    frame[trk_t:trk_b + 1, :] = track_col

    br = min(w - 1, bl + bw - 1)
    bc = (bl + br) // 2

    if lit:
        # Left-to-right neutral gray decaying fill + bright 1px top/bottom rims
        frame[bt + 1:bb, bl:br + 1] = (2, 2, 2)
        for x in range(bl, br + 1):
            frac = float(x - bl) / max(1.0, float(bw - 1))
            rim_v = int(round(max(1.0, 83.0 * (1.0 - frac * 1.45))))
            int_v = int(round(max(1.0, 35.0 * (1.0 - frac * 1.85))))
            frame[bt, x] = (rim_v, rim_v, rim_v)
            frame[bb, x] = (rim_v, rim_v, rim_v)
            if int_v > 2:
                frame[bt + 1:bb, x] = (int_v, int_v, int_v)
    else:
        # Dimmed state: opaque dark gradient [33..1] with warm 1px rims [23,12,11]
        for x in range(bl, br + 1):
            frac = float(x - bl) / max(1.0, float(bw - 1))
            v = int(round(max(1.0, 28.0 * (1.0 - frac * 1.45))))
            if track_col == (6, 9, 15) and bg == (6, 9, 15):
                frame[bt + 1:bb, x] = (4, 2, 2)
            else:
                frame[bt + 1:bb, x] = (v, max(1, int(v * 0.65)), max(1, int(v * 0.55)))
        frame[bt, bl:br + 1] = (23, 12, 11)
        frame[bb, bl:br + 1] = (22, 11, 10)

    # Centered bright white interior ♪ emblem (optional: can fade or burst above bar)
    if show_note:
        nt = bt + max(5, int(round(12.0 * sy)))
        nb = bb - max(4, int(round(7.0 * sy)))
        hw_stem = max(1, int(round(1.5 * sx)))
        nw_head = max(4, int(round(6.0 * sx)))
        frame[nt:nb + 1, max(0, bc - hw_stem):min(w, bc + hw_stem + 1)] = (242, 244, 248)
        head_t = max(nt + 2, nb - max(4, int(round(7.0 * sy))))
        frame[head_t:nb + 1, max(0, bc - nw_head):min(w, bc + 1)] = (244, 244, 248)
        flag_b = min(nb, nt + max(3, int(round(5.0 * sy))))
        frame[nt:flag_b, bc:min(w, bc + nw_head + 1)] = (244, 244, 248)

    # Tall achromatic white vertical fish needle (5-8px wide, protruding above bt & below bb)
    if fish_x is not None:
        ft = max(0, bt - int(round(12.0 * sy)))
        fb = min(h - 1, bb + int(round(10.0 * sy)))
        fnw = max(2, int(round(3.0 * sx)))
        frame[ft:fb + 1, max(0, fish_x - fnw):min(w, fish_x + fnw + 1)] = (248, 250, 252)

    # Thin lower white progress bar with grey border (must not hijack bt/bb or fish)
    if progress_bar and bb + int(round(36.0 * sy)) < h:
        pt = bb + int(round(28.0 * sy))
        pb = min(h - 2, pt + max(4, int(round(7.0 * sy))))
        pl = int(round(0.22 * w))
        pr = min(w - 2, pl + int(round(0.32 * w)))
        frame[pt - 1, pl:pr + 1] = (110, 110, 110)
        frame[pb + 1, pl:pr + 1] = (110, 110, 110)
        frame[pt:pb + 1, pl:pr + 1] = (248, 248, 250)

    # Orange/red fire sparks during dimmed state
    if sparks:
        for sx_p, sy_p in sparks:
            r0 = max(0, sy_p - 2)
            r1 = min(h, sy_p + 3)
            c0 = max(0, sx_p - 2)
            c1 = min(w, sx_p + 3)
            frame[r0:r1, c0:c1] = (255, 132, 38)

    return frame


class DummyController:
    def __init__(self):
        self.pressed = 0
        self.released = 0

    def press(self, _btn):
        self.pressed += 1

    def release(self, _btn):
        self.released += 1


class TestDuskwire(unittest.TestCase):
    def setUp(self):
        self._orig_res = (
            config.SCREEN_WIDTH,
            config.SCREEN_HEIGHT,
            config.WINDOW_X,
            config.WINDOW_Y,
            config.DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER,
        )
        config.update_screen_resolution(1920, 1080, 0, 0)

    def tearDown(self):
        w, h, wx, wy, mult = self._orig_res
        config.update_screen_resolution(w, h, wx, wy)
        config.DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER = mult

    def test_profile_aliases_and_resolution_scaling(self):
        for alias in ("Duskwire", "duskwire", "--duskwire", "  DUSKWIRE "):
            self.assertEqual(resolve_rod_name(alias), "Duskwire")

        prof = get_rod_profile("Duskwire")
        self.assertTrue(prof.is_duskwire)
        self.assertEqual(prof.stop_mult_attr, "DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER")
        self.assertAlmostEqual(get_stopping_multiplier("Duskwire"), config.DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER)

        config.update_screen_resolution(1280, 720, 10, 20)
        self.assertEqual(config.MONITOR_DUSKWIRE["left"], config.BAR_LEFT - config.DUSKWIRE_MARGIN_X)
        self.assertLess(config.MONITOR_DUSKWIRE["width"], 600)
        self.assertEqual(config.DUSKWIRE_BAR_BOTTOM_EXTRA, 47)

        config.update_screen_resolution(2560, 1440, 0, 0)
        self.assertEqual(config.MONITOR_DUSKWIRE["width"], config.BAR_WIDTH + 2 * config.DUSKWIRE_MARGIN_X)
        self.assertEqual(config.DUSKWIRE_BAR_BOTTOM_EXTRA, 93)

        gv = GameVision(1920, 1080)
        self.assertEqual(gv.monitor_duskwire, config.MONITOR_DUSKWIRE)
        gv.update_resolution(1280, 720, 0, 0)
        self.assertEqual(gv.monitor_duskwire, config.MONITOR_DUSKWIRE)

    def test_lit_calibration_and_dimmed_reconstruction_herculean_and_base(self):
        # 1. Herculean Duskwire (~116px bar): lit calibration -> dimmed reconstruction with fire sparks
        scanner = DuskwireScanner()
        lit_f = _draw_duskwire_scene(bl=317, bw=116, fish_x=392, lit=True)
        for _ in range(2):
            res_lit = detect_duskwire(lit_f, scanner=scanner)
        self.assertTrue(res_lit["active"])
        self.assertTrue(res_lit["bar_found"])
        self.assertTrue(res_lit["fish_found"])
        self.assertLessEqual(abs(res_lit["fish_x"] - 392), 2)
        self.assertLessEqual(abs(res_lit["bar_left"] - 317), 3)
        self.assertLessEqual(abs(res_lit["bar_right"] - 432), 4)
        self.assertGreaterEqual(len(scanner.clean_widths), 1)

        # Dimmed state: bar moves far left while fish stays right and orange sparks spawn near bar
        # (2 consecutive frames confirm >200px synthetic teleport)
        dim_f = _draw_duskwire_scene(
            bl=60,
            bw=116,
            fish_x=296,
            lit=False,
            sparks=[(115, 22), (180, 35), (240, 44), (420, 28)],
        )
        detect_duskwire(dim_f, scanner=scanner)
        res_dim = detect_duskwire(dim_f, scanner=scanner)
        self.assertTrue(res_dim["active"])
        self.assertTrue(res_dim["bar_found"])
        self.assertTrue(res_dim["fish_found"])
        self.assertLessEqual(abs(res_dim["fish_x"] - 296), 2)
        self.assertLessEqual(abs(res_dim["bar_center"] - 118), 3)
        self.assertTrue(108 <= (res_dim["bar_right"] - res_dim["bar_left"] + 1) <= 122)

        # 2. Unenchanted Duskwire (~76px narrow bar): calibrates cleanly to ~76px
        base_sc = DuskwireScanner()
        base_lit = _draw_duskwire_scene(bl=280, bw=76, fish_x=336, lit=True)
        for _ in range(2):
            res_b1 = detect_duskwire(base_lit, scanner=base_sc)
        self.assertTrue(res_b1["active"])
        self.assertTrue(70 <= (res_b1["bar_right"] - res_b1["bar_left"] + 1) <= 82)
        base_dim = _draw_duskwire_scene(bl=450, bw=76, fish_x=220, lit=False)
        detect_duskwire(base_dim, scanner=base_sc)
        res_b2 = detect_duskwire(base_dim, scanner=base_sc)
        self.assertTrue(res_b2["bar_found"])
        self.assertLessEqual(abs(res_b2["bar_center"] - 488), 3)

    def test_fish_overlapping_note_hotbar_shift_collapsed_hotbar_and_snow(self):
        scanner = DuskwireScanner()
        # Fish needle overlapping ♪ directly inside lit bar
        overlap = _draw_duskwire_scene(bl=335, bw=116, fish_x=392, lit=True)
        r1 = detect_duskwire(overlap, scanner=scanner)
        r2 = detect_duskwire(overlap, scanner=scanner)
        self.assertTrue(r2["active"])
        self.assertTrue(r2["bar_found"])
        self.assertTrue(r2["fish_found"])
        self.assertLessEqual(abs(r2["fish_x"] - 392), 2)
        self.assertLessEqual(abs(r2["bar_left"] - 335), 3)

        # Vertical hotbar popup (+6px downward) while dimmed (2 frames confirm >200px synthetic teleport)
        pop_dim = _draw_duskwire_scene(bt=24, bb=64, bl=120, bw=116, fish_x=260, lit=False)
        detect_duskwire(pop_dim, scanner=scanner)
        rp = detect_duskwire(pop_dim, scanner=scanner)
        self.assertTrue(rp["active"])
        self.assertLessEqual(abs(rp["bar_center"] - 178), 4)
        self.assertLessEqual(abs(rp["fish_x"] - 260), 2)

        # Collapsed hotbar near bottom of extended 118px box
        col_sc = DuskwireScanner()
        collapsed = _draw_duskwire_scene(bt=66, bb=106, bl=240, bw=116, fish_x=390, lit=True, progress_bar=False)
        detect_duskwire(collapsed, scanner=col_sc)
        rc = detect_duskwire(collapsed, scanner=col_sc)
        self.assertTrue(rc["active"])
        self.assertLessEqual(abs(rc["fish_x"] - 390), 2)

        # Bright snowy scene behind dark semi-transparent track
        snow_sc = DuskwireScanner()
        snow_f = _draw_duskwire_scene(bt=18, bb=58, bl=290, bw=116, fish_x=430, lit=True, snow=True)
        detect_duskwire(snow_f, scanner=snow_sc)
        rs = detect_duskwire(snow_f, scanner=snow_sc)
        self.assertTrue(rs["active"])
        self.assertTrue(rs["fish_found"])
        self.assertLessEqual(abs(rs["fish_x"] - 430), 2)

    def test_background_agnostic_and_no_emblem_environments(self):
        # 1. Dimmed in bright snow WITHOUT ♪ emblem inside bar (orange note popped up)
        snow_no_note = _draw_duskwire_scene(
            bl=89, bw=115, fish_x=260, lit=False, snow=True, show_note=False,
            bg_rgb=(175, 165, 185), track_rgb=(47, 44, 53),
        )
        r_sn = detect_duskwire(snow_no_note, scanner=None)
        self.assertTrue(r_sn["active"])
        self.assertTrue(r_sn["bar_found"])
        self.assertLessEqual(abs(r_sn["bar_left"] - 89), 4)
        self.assertLessEqual(abs(r_sn["bar_right"] - 203), 3)
        self.assertLessEqual(abs(r_sn["fish_x"] - 260), 2)

        # 2. Daytime Bright Sand, Bright Blue Ocean, Dark Red/Orange Lava, Dark Cave WITHOUT ♪
        env_cases = [
            ("bright_sand", (225, 198, 148), (74, 65, 48), True, False),
            ("bright_sand_dim_no_note", (225, 198, 148), (74, 65, 48), False, False),
            ("day_blue_ocean", (55, 145, 220), (22, 48, 72), False, True),
            ("dark_lava", (115, 26, 14), (36, 10, 6), False, False),
            ("dark_cave_no_note", (6, 9, 15), (6, 9, 15), False, False),
        ]
        for label, bg_c, trk_c, is_lit, has_n in env_cases:
            sc = DuskwireScanner()
            if label == "dark_cave_no_note":
                # First lit calibration, then dimmed frame where ♪ faded
                f_cal = _draw_duskwire_scene(bl=280, bw=116, fish_x=345, lit=True, show_note=True, bg_rgb=bg_c, track_rgb=trk_c)
                detect_duskwire(f_cal, scanner=sc)
                f_env = _draw_duskwire_scene(bl=220, bw=116, fish_x=380, lit=False, show_note=False, bg_rgb=bg_c, track_rgb=trk_c)
                detect_duskwire(f_env, scanner=sc)
                res = detect_duskwire(f_env, scanner=sc)
                exp_c, exp_fx = 278, 380
            else:
                f_env = _draw_duskwire_scene(bl=220, bw=115, fish_x=380, lit=is_lit, show_note=has_n, bg_rgb=bg_c, track_rgb=trk_c)
                detect_duskwire(f_env, scanner=sc)
                res = detect_duskwire(f_env, scanner=sc)
                exp_c, exp_fx = 277, 380
            self.assertTrue(res["active"], f"{label} should stay active")
            self.assertTrue(res["bar_found"], f"{label} bar missing")
            self.assertLessEqual(abs(res["bar_center"] - exp_c), 8, f"{label} bar_center off: {res['bar_center']} vs {exp_c}")
            self.assertLessEqual(abs(res["fish_x"] - exp_fx), 2, f"{label} fish_x off")

        # 3. Half-shadow (dark left) / half-sunlit sand (bright right) textured scene
        half_f = _draw_duskwire_scene(bl=260, bw=115, fish_x=340, lit=False, show_note=False, bg_rgb=(215, 190, 140), track_rgb=(70, 62, 46))
        half_f[:, :220] = (14, 18, 26)  # Left shadow side
        sc_h = DuskwireScanner()
        detect_duskwire(half_f, scanner=sc_h)
        rh = detect_duskwire(half_f, scanner=sc_h)
        self.assertTrue(rh["active"])
        self.assertLessEqual(abs(rh["bar_center"] - 317), 6)
        self.assertLessEqual(abs(rh["fish_x"] - 340), 2)

        # 4. Bright snow + dark bottom hotbar boxes at y=69..117 MUST NOT false trigger
        idle_hb = np.full((118, 786, 3), (235, 240, 248), dtype=np.uint8)
        idle_hb[68:118, :240] = (24, 24, 28)
        idle_hb[74:108, 70:76] = (245, 245, 245)  # slot border highlight
        r_hb = detect_duskwire(idle_hb, scanner=DuskwireScanner())
        self.assertFalse(r_hb["active"])
        self.assertFalse(r_hb["bar_found"])

    def test_multi_resolution_and_false_positive_rejection(self):
        # 720p & 1440p scaled frames
        for rw, rh in ((524, 79), (1048, 157)):
            sc = DuskwireScanner()
            sx = rw / 786.0
            sy = rh / 118.0
            f = _draw_duskwire_scene(
                w=rw,
                h=rh,
                bt=int(round(18 * sy)),
                bb=int(round(58 * sy)),
                bl=int(round(280 * sx)),
                bw=int(round(116 * sx)),
                fish_x=int(round(410 * sx)),
                lit=True,
            )
            detect_duskwire(f, scanner=sc)
            res = detect_duskwire(f, scanner=sc)
            self.assertTrue(res["active"], f"Failed active at {(rw, rh)}")
            self.assertTrue(res["fish_found"], f"Failed fish at {(rw, rh)}")
            self.assertLessEqual(abs(res["fish_x"] - int(round(410 * sx))), 4)

        # Idle dark frame with white vertical pole and NO ♪ or lit bar must NOT trigger
        idle = np.full((118, 786, 3), (8, 12, 18), dtype=np.uint8)
        idle[10:95, 388:394] = (245, 245, 245)
        r_idle = detect_duskwire(idle, scanner=DuskwireScanner())
        self.assertFalse(r_idle["active"])
        self.assertFalse(r_idle["bar_found"])

        # Pure white snow / bright shop UI with no dark track must NOT trigger
        pure_snow = np.full((118, 786, 3), (235, 240, 248), dtype=np.uint8)
        r_snow = detect_duskwire(pure_snow, scanner=DuskwireScanner())
        self.assertFalse(r_snow["active"])
        self.assertFalse(r_snow["bar_found"])

    def test_vision_dispatch_overlay_clearance_and_settings(self):
        gv = GameVision(1920, 1080)
        f = _draw_duskwire_scene(bl=317, bw=116, fish_x=392, lit=True)
        gv.detect_bar_and_fish(f, special_rod="Duskwire")
        res = gv.detect_bar_and_fish(f, special_rod="Duskwire")
        self.assertEqual(res["special_rod"], "Duskwire")
        self.assertTrue(res["active"])

        # Overlay draws strictly below MONITOR_DUSKWIRE capture region
        from PyQt5.QtGui import QImage
        from PyQt5.QtWidgets import QApplication
        from fischflow.ui.overlay import BarOverlay

        _app = QApplication.instance() or QApplication(sys.argv)
        ov = BarOverlay()
        try:
            ov.set_special_rod("Duskwire")
            ov.update_vision(res)
            img = QImage(ov.size(), QImage.Format_ARGB32)
            img.fill(0)
            ov.render(img)
            mon_bot = config.MONITOR_DUSKWIRE["top"] + config.MONITOR_DUSKWIRE["height"]
            hud_top = ov.geometry().top() + getattr(ov, "_hud_bar_y", 0)
            self.assertGreater(hud_top, mon_bot)
        finally:
            ov.close()

        # Settings round-trip for duskwire_stopping_distance_multiplier
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "settings.json")
            config.DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER = 3.1
            save_settings(sp)
            config.DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER = 2.8
            load_settings(sp)
            self.assertAlmostEqual(config.DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER, 3.1, places=2)

    def test_controller_duskwire_crisp_braking(self):
        dummy = DummyController()
        ctrl = ReelController(dummy)
        ctrl.last_time = 100.0
        ctrl.bar_vel = 500.0
        ctrl.fish_vel = 0.0
        ctrl.is_holding = False
        ctrl.update(bar_center=240, fish_x=380, frame_width=786, bar_left=182, bar_right=298, special_rod="Duskwire")
        self.assertFalse(ctrl.is_holding)
        ctrl.reset()

    def test_dark_rock_track_does_not_grow_bar_width(self):
        """Dark cave rock behind empty track + fish overlapping ♪ must keep exact bar width (~117px)."""
        sc = DuskwireScanner()
        # Simulate dark cave rock [28,34,42] + near-black track [10,11,15] + fish overlapping ♪
        f_rock = _draw_duskwire_scene(
            bl=437, bw=117, fish_x=483, lit=True, show_note=True,
            bg_rgb=(28, 34, 42), track_rgb=(10, 11, 15),
        )
        for _ in range(5):
            r = detect_duskwire(f_rock, scanner=sc)
        self.assertTrue(r["active"])
        self.assertTrue(r["bar_found"])
        bw = r["bar_right"] - r["bar_left"] + 1
        self.assertLessEqual(abs(bw - 117), 4, f"Bar width drifted on dark rock: {bw}")
        self.assertLessEqual(abs(r["bar_left"] - 437), 3)
        self.assertLessEqual(abs(r["bar_right"] - 553), 3)

        # Even if a bright artifact briefly appears inside the track across 5 frames, locked width stays stable
        f_spark = f_rock.copy()
        f_spark[25:50, 560:572] = (235, 240, 245)
        for _ in range(5):
            r2 = detect_duskwire(f_spark, scanner=sc)
        bw2 = r2["bar_right"] - r2["bar_left"] + 1
        self.assertLessEqual(abs(bw2 - 117), 4, f"Outlier grew bar width: {bw2}")


if __name__ == "__main__":
    unittest.main()

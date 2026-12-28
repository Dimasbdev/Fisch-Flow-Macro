"""
Tests for Lullaby rod profile, bar/fish/metronome vision detection,
LullabyController actuation, and GameVision/Engine integration.
"""

import math
import unittest

import numpy as np

from fischflow.app import settings as settings_manager
from fischflow.core import config, rods
from fischflow.core.controller import Button, LullabyController
from fischflow.vision import GameVision, LullabyScanner, detect_lullaby


def _make_synthetic_lullaby_frame(
    width: int = 762,
    height: int = 250,
    bar_top: int = 178,
    bar_h: int = 38,
    bar_left: int = 100,
    bar_right: int = 660,
    fish_x: int | None = 220,
    include_center_star: bool = True,
    dimmed_bar: bool = False,
    sectors=((180, 196), (344, 360)),
    pend_deg: float | None = None,
    red_flash: bool = False,
    moonlight_beam_deg: float | None = None,
    with_snow: bool = True,
) -> np.ndarray:
    """Create a realistic cropped MONITOR_LULLABY RGB frame for deterministic tests."""
    frame = np.full((height, width, 3), (38, 44, 62), dtype=np.uint8)

    if with_snow:
        # Cool white snow below track (e.g. y = bar_top + bar_h + 10 .. bottom)
        snow_y = min(height, bar_top + bar_h + 10)
        frame[snow_y:, :] = (232, 238, 245)

    # Dark track box + 2px white borders
    bar_bottom = min(height - 2, bar_top + bar_h)
    frame[bar_top:bar_bottom + 1, 20:width - 20] = (46, 48, 60)
    frame[max(0, bar_top - 2):bar_top, 18:width - 18] = (238, 240, 245)
    frame[bar_bottom + 1:min(height, bar_bottom + 3), 18:width - 18] = (238, 240, 245)

    # Pastel rainbow bar (peach -> cream -> cyan) or dimmed olive bar
    bw = max(1, bar_right - bar_left + 1)
    for x in range(bar_left, bar_right + 1):
        u = (x - bar_left) / bw
        if dimmed_bar:
            col = (
                int(round(122 - 36 * u)),
                int(round(118 - 34 * u)),
                int(round(90 - 28 * u)),
            )
        else:
            if u < 0.5:
                t = u * 2.0
                col = (
                    int(round(255 * (1 - t) + 251 * t)),
                    int(round(212 * (1 - t) + 234 * t)),
                    int(round(200 * (1 - t) + 192 * t)),
                )
            else:
                t = (u - 0.5) * 2.0
                col = (
                    int(round(251 * (1 - t) + 211 * t)),
                    int(round(234 * (1 - t) + 245 * t)),
                    int(round(192 * (1 - t) + 253 * t)),
                )
        frame[bar_top + 1:bar_bottom, x] = col

    # Shorter hollow center star emblem (~50% height around bar_center)
    if include_center_star:
        bc = (bar_left + bar_right) // 2
        mid_y = (bar_top + bar_bottom) // 2
        half_star = max(4, bar_h // 4)
        frame[mid_y - half_star:mid_y + half_star + 1, max(0, bc - 14):min(width, bc + 15)] = (28, 30, 38)
        frame[mid_y - 3:mid_y + 4, max(0, bc - 5):min(width, bc + 6)] = (195, 200, 210)

    # Tall dark vertical fish line protruding past bar_top/bar_bottom
    if fish_x is not None:
        fy0 = max(0, bar_top - 4)
        fy1 = min(height, bar_bottom + 5)
        frame[fy0:fy1, max(0, fish_x - 3):min(width, fish_x + 4)] = (18, 22, 30)

    # Overhead Metronome semicircle arc
    bx = width * 0.5
    by = float(bar_top) - 4.0
    radius = int(round(width * 0.184))
    half_thick = max(6, int(round(width * 0.018)))
    yy, xx = np.ogrid[:height, :width]
    dx = xx.astype(np.float32) - bx
    dy = yy.astype(np.float32) - by
    dist = np.sqrt(dx * dx + dy * dy)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    in_ring = (dy <= 0.0) & (np.abs(dist - radius) <= half_thick)

    if red_flash:
        frame[in_ring] = (205, 72, 74)
    else:
        frame[in_ring] = (4, 5, 7)
        for a0, a1 in sectors:
            in_sec = in_ring & (ang >= float(a0)) & (ang <= float(a1))
            frame[in_sec] = (232, 222, 205)

        if moonlight_beam_deg is not None:
            bx_beam = int(round(bx + radius * math.cos(math.radians(moonlight_beam_deg))))
            frame[max(0, int(by - radius - 25)):bar_top, max(0, bx_beam - 65):min(width, bx_beam + 66)] = (236, 240, 248)

        if pend_deg is not None:
            rad = math.radians(pend_deg)
            for rr in range(int(radius * 0.2), int(radius + half_thick + 2)):
                px = int(round(bx + rr * math.cos(rad)))
                py = int(round(by + rr * math.sin(rad)))
                if 3 <= px < width - 3 and 3 <= py < height - 3:
                    frame[py - 3:py + 4, px - 5:px + 6] = (248, 250, 252)

    return frame


class _FakeMouse:
    def __init__(self):
        self.events = []

    def press(self, btn):
        self.events.append(("press", btn))

    def release(self, btn):
        self.events.append(("release", btn))


class TestLullabySupport(unittest.TestCase):
    def setUp(self):
        self._saved_cfg = settings_manager.snapshot_config()
        config.update_screen_resolution(1920, 1080, 0, 0)

    def tearDown(self):
        settings_manager.apply_settings_dict(self._saved_cfg)
        config.update_screen_resolution(1920, 1080, 0, 0)

    def test_rod_profile_and_monitor_scaling(self):
        for alias in ("Lullaby", "lullaby", "lull"):
            self.assertEqual(rods.resolve_rod_name(alias), "Lullaby")

        prof = rods.get_rod_profile("Lullaby")
        self.assertTrue(prof.is_lullaby)
        self.assertIn("--lullaby", prof.cli_flags)
        self.assertGreater(rods.get_stopping_multiplier("Lullaby"), 1.5)

        mon1080 = dict(config.MONITOR_LULLABY)
        expected_top_max = config.BAR_TOP - int(round(1080 * 0.145))
        self.assertLessEqual(mon1080["top"], expected_top_max)
        self.assertGreaterEqual(mon1080["top"] + mon1080["height"], config.BAR_BOTTOM)

        config.update_screen_resolution(2560, 1440, 10, 20)
        self.assertGreater(config.MONITOR_LULLABY["width"], mon1080["width"])
        self.assertGreater(config.MONITOR_LULLABY["height"], mon1080["height"])

    def test_bar_and_fish_detection_ignores_snow_and_center_star(self):
        gv = GameVision(1920, 1080)
        frame = _make_synthetic_lullaby_frame(bar_left=110, bar_right=650, fish_x=520, with_snow=True)
        res = gv.detect_bar_and_fish(frame, special_rod="Lullaby")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertLessEqual(abs(res["bar_left"] - 110), 6)
        self.assertLessEqual(abs(res["bar_right"] - 650), 6)
        self.assertTrue(res["fish_found"])
        self.assertLessEqual(abs(res["fish_x"] - 520), 6)

        # Dimmed olive bar + fish absent -> must NOT lock onto hollow center star emblem
        gv_star = GameVision(1920, 1080)
        dim_no_fish = _make_synthetic_lullaby_frame(
            bar_left=110, bar_right=650, fish_x=None, dimmed_bar=True, include_center_star=True
        )
        res_dim = gv_star.detect_bar_and_fish(dim_no_fish, special_rod="Lullaby")
        self.assertTrue(res_dim["bar_found"])
        self.assertFalse(res_dim["fish_found"])

        # Pure snowy idle frame (including cool blue-white snow reflections) without bar -> active=False
        gv_snow = GameVision(1920, 1080)
        snow = np.full((250, 762, 3), (225, 232, 240), dtype=np.uint8)
        snow[145:215, 520:762] = (212, 226, 248)
        res_snow = gv_snow.detect_bar_and_fish(snow, special_rod="Lullaby")
        self.assertFalse(res_snow["bar_found"])
        self.assertFalse(res_snow["active"])

    def test_metronome_calibration_hits_and_beam_flash_immunity(self):
        # 1. Realistic 60Hz triangle-wave oscillation across 2.6s (T=0.84s, 1x speed Prismatic)
        period = 0.84
        dt = 1.0 / 60.0
        lead_s = float(getattr(config, "LULLABY_LEAD_S", 0.032))

        def _tri_deg(t_val: float, t_per: float) -> float:
            # Start at 270° moving left (u=0 -> 270, u=0.25 -> 180, u=0.5 -> 270, u=0.75 -> 360)
            u = (t_val / t_per) % 1.0
            if u < 0.25:
                return 270.0 - 360.0 * u
            if u < 0.75:
                return 180.0 + 360.0 * (u - 0.25)
            return 360.0 - 360.0 * (u - 0.75)

        def _run_pll_sim(focus_mode: str, t_per: float, sectors=((180, 196), (344, 360)), duration: float = 2.6, beam_windows=()):
            sc = LullabyScanner(sector_focus=focus_mode)
            hits = []
            t = 0.0
            n_frames = int(round(duration / dt))
            for idx in range(n_frames):
                t = idx * dt
                deg = _tri_deg(t, t_per)
                beam = 270.0 if any(b0 <= t <= b1 for b0, b1 in beam_windows) else None
                fr = _make_synthetic_lullaby_frame(
                    sectors=sectors,
                    pend_deg=deg,
                    moonlight_beam_deg=beam,
                )
                res = detect_lullaby(fr, scanner=sc, now=t)
                if res["lullaby_hit"]:
                    hits.append((t, deg, _tri_deg(t + lead_s, t_per)))
            return sc, hits

        # "left" focus (Prismatic T=0.84s): locks quickly, fires ONLY on Left corner, and hits within <=16° of 180°
        sc_l, hits_l = _run_pll_sim("left", period, duration=2.9, beam_windows=((1.45, 1.53),))
        self.assertEqual(sc_l.sectors, [(180, 196), (344, 360)])
        self.assertIsNotNone(sc_l._pll_period_s)
        self.assertLessEqual(abs(sc_l._pll_period_s - period), 0.03)
        self.assertGreaterEqual(len(hits_l), 3)
        for t_h, _, land_deg in hits_l:
            self.assertLessEqual(land_deg, 196.0, f"left click missed corner at t={t_h:.3f} -> {land_deg:.1f}")

        # "right" focus hits ONLY Right corner [344..360]
        sc_r, hits_r = _run_pll_sim("right", period, duration=2.4)
        self.assertGreaterEqual(len(hits_r), 2)
        for t_h, _, land_deg in hits_r:
            self.assertGreaterEqual(land_deg, 344.0, f"right click missed corner at t={t_h:.3f} -> {land_deg:.1f}")

        # "all" focus hits BOTH corners alternately across cycles
        _, hits_all = _run_pll_sim("all", period, duration=2.0)
        self.assertGreaterEqual(len(hits_all), 4)
        left_landings = [d for _, _, d in hits_all if d <= 200.0]
        right_landings = [d for _, _, d in hits_all if d >= 340.0]
        self.assertGreaterEqual(len(left_landings), 2)
        self.assertGreaterEqual(len(right_landings), 2)

        # 0.5x relative speed mode (T=1.68s, Resistant / Strengthening) locks accurately too
        sc_slow, hits_slow = _run_pll_sim("left", 1.68, duration=4.2)
        self.assertIsNotNone(sc_slow._pll_period_s)
        self.assertLessEqual(abs(sc_slow._pll_period_s - 1.68), 0.06)
        self.assertGreaterEqual(len(hits_slow), 2)
        for _, _, land_deg in hits_slow:
            self.assertLessEqual(land_deg, 196.0)

        # Red miss flash must be flagged and never produce a hit
        flash_fr = _make_synthetic_lullaby_frame(sectors=((180, 196), (344, 360)), red_flash=True)
        res_flash = detect_lullaby(flash_fr, scanner=sc_l, now=2.65)
        self.assertTrue(res_flash["lullaby_flash"])
        self.assertFalse(res_flash["lullaby_hit"])

        # 2. Wide sector modes: Quickening/Fortuitous wide left [180..274] & center [250..290]
        sc_q, q_hits = _run_pll_sim("single", period, sectors=((180, 274),), duration=2.2)
        self.assertEqual(len(sc_q.sectors), 1)
        self.assertEqual(sc_q.sectors[0][0], 180)
        self.assertGreaterEqual(sc_q.sectors[0][1], 270)
        self.assertLessEqual(sc_q.sectors[0][1], 276)
        self.assertGreaterEqual(len(q_hits), 2)
        for _, _, land_deg in q_hits:
            self.assertLessEqual(land_deg, 274.0)

        _, top_hits = _run_pll_sim("left", period, sectors=((250, 290),), duration=1.8)
        self.assertGreaterEqual(len(top_hits), 3)
        for _, _, land_deg in top_hits:
            self.assertGreaterEqual(land_deg, 250.0)
            self.assertLessEqual(land_deg, 290.0)

        # 3. Default "sides" focus on 3-sector Resistant Composition [180..196, 260..280, 344..360]:
        # hits BOTH Left & Right corners cleanly at 0.5x (1.50s) and skips narrow risk-prone Center 270°
        sc_res, res_hits = _run_pll_sim("sides", 1.50, sectors=((180, 196), (260, 280), (344, 360)), duration=4.0)
        self.assertIsNotNone(sc_res._pll_period_s)
        self.assertLessEqual(abs(sc_res._pll_period_s - 1.50), 0.05)
        self.assertGreaterEqual(len(res_hits), 4)
        for _, _, land_deg in res_hits:
            self.assertTrue(
                land_deg <= 198.0 or land_deg >= 342.0,
                f"sides focus hit outside L/R turnaround corners: {land_deg:.1f}",
            )

        # "sides" automatically falls back to Center-only Strengthening Melody [256..284] cleanly
        _, str_hits = _run_pll_sim("sides", 1.56, sectors=((256, 284),), duration=4.2)
        self.assertGreaterEqual(len(str_hits), 3)
        for _, _, land_deg in str_hits:
            self.assertGreaterEqual(land_deg, 254.0)
            self.assertLessEqual(land_deg, 286.0)

    def test_lullaby_controller_metronome_click_and_no_pwm_spam(self):
        mouse = _FakeMouse()
        ctrl = LullabyController(mouse_controller=mouse)

        # 0. Uncalibrated startup frame with non-critical lag must NOT click blindly on black arc
        t = 10.0
        uncal_info = {
            "bar_found": True,
            "bar_left": 100,
            "bar_right": 500,
            "bar_center": 300,
            "fish_found": True,
            "fish_x": 380,
            "target_x": 380,
            "frame_width": 762,
            "lullaby_calibrated": False,
            "lullaby_hit": False,
        }
        ctrl.update(uncal_info, now=t)
        self.assertEqual(len(mouse.events), 0)

        # Urgent lag when a Metronome beat is imminent (<= 90ms) and fish isn't at right edge -> defer
        defer_info = dict(
            uncal_info,
            lullaby_calibrated=True,
            bar_left=50,
            bar_right=350,
            bar_center=200,
            fish_x=330,
            target_x=330,
            lullaby_next_hit_in=0.05,
        )
        ctrl.update(defer_info, now=t + 0.02)
        self.assertEqual(len(mouse.events), 0)

        # Reset velocity state cleanly before testing sustained beat hold & release cadence
        ctrl.reset()
        mouse.events.clear()

        # On a beat -> emits click and holds if want_hold=True, then subsequent frames keep hold WITHOUT PWM!
        t += 0.05
        beat_info = {
            "bar_found": True,
            "bar_left": 100,
            "bar_right": 500,
            "bar_center": 300,
            "fish_found": True,
            "fish_x": 380,
            "target_x": 380,
            "frame_width": 762,
            "lullaby_calibrated": True,
            "lullaby_hit": True,
        }
        fired = ctrl.update(beat_info, now=t)
        self.assertTrue(fired)
        self.assertTrue(ctrl.is_holding)
        press_count_1 = sum(1 for ev, _ in mouse.events if ev == "press")
        self.assertEqual(press_count_1, 1)

        # Holding across 10 non-beat frames on black arc must emit ZERO extra press events
        for step in range(1, 11):
            t += 0.016
            hold_info = dict(beat_info, lullaby_hit=False, bar_center=300 + step * 5)
            ctrl.update(hold_info, now=t)
        press_count_2 = sum(1 for ev, _ in mouse.events if ev == "press")
        self.assertEqual(press_count_2, 1)

        # Next beat while already holding -> clean release + press cycle
        t += 0.15
        fired2 = ctrl.update(dict(beat_info, lullaby_hit=True), now=t)
        self.assertTrue(fired2)
        press_count_3 = sum(1 for ev, _ in mouse.events if ev == "press")
        self.assertEqual(press_count_3, 2)

        # Beat when bar is far right of fish (want_hold=False) -> click then release cleanly
        t += 0.20
        left_info = dict(beat_info, bar_center=420, bar_left=220, bar_right=620, fish_x=250, target_x=250)
        fired3 = ctrl.update(left_info, now=t)
        self.assertTrue(fired3)
        self.assertFalse(ctrl.is_holding)
        self.assertEqual(mouse.events[-1], ("release", Button.left))

    def test_collapsed_hotbar_lower_bar_snow_dim_and_overlay_clearance(self):
        config.update_screen_resolution(1920, 1080, 0, 0)
        mon = config.MONITOR_LULLABY
        self.assertGreaterEqual(mon["top"] + mon["height"], 1020)

        overlay_bar_y = config.BAR_TOP + config.BAR_HEIGHT + config.LULLABY_BAR_BOTTOM_EXTRA + 6
        self.assertGreater(overlay_bar_y, mon["top"] + mon["height"])

        # Collapsed-hotbar bar sits ~50px lower (y=978..1016 -> relative top=246 inside height=294)
        sc = LullabyScanner()
        for step in range(4):
            fr = _make_synthetic_lullaby_frame(
                width=mon["width"],
                height=mon["height"],
                bar_top=246,
                bar_h=38,
                bar_left=79,
                bar_right=682,
                fish_x=380,
                with_snow=True,
            )
            r = detect_lullaby(fr, scanner=sc, now=1.0 + step * 0.03)
        self.assertTrue(r["active"])
        self.assertTrue(r["bar_found"])
        self.assertLessEqual(abs(r["bar_left"] - 79), 6)
        self.assertLessEqual(abs(r["bar_right"] - 682), 6)
        self.assertTrue(r["lullaby_calibrated"])

        # Hotbar reappears mid-catch -> bar shifts up to relative top=175; re-anchors cleanly without dropping lock
        for step in range(3):
            fr_up = _make_synthetic_lullaby_frame(
                width=mon["width"],
                height=mon["height"],
                bar_top=175,
                bar_h=38,
                bar_left=79,
                bar_right=682,
                fish_x=380,
            )
            r_up = detect_lullaby(fr_up, scanner=sc, now=1.2 + step * 0.03)
        self.assertTrue(r_up["active"])
        self.assertTrue(r_up["lullaby_calibrated"])

        # Translucent dimmed bar over bright snow (R=164, G=158, B=140)
        fr_dim_snow = _make_synthetic_lullaby_frame(
            width=mon["width"],
            height=mon["height"],
            bar_top=246,
            bar_h=38,
            bar_left=200,
            bar_right=440,
            fish_x=520,
            with_snow=True,
        )
        fr_dim_snow[247:284, 200:441] = (164, 158, 140)
        r_dim = detect_lullaby(fr_dim_snow, scanner=LullabyScanner(), now=2.0)
        self.assertTrue(r_dim["bar_found"])
        self.assertLessEqual(abs(r_dim["bar_left"] - 200), 6)

        # Actively tracked dimmed bar over cool blue ocean (B > R) or night slate must remain locked
        sc_ocean = LullabyScanner()
        fr_init = _make_synthetic_lullaby_frame(
            width=mon["width"], height=mon["height"], bar_top=175, bar_h=38, bar_left=200, bar_right=440, fish_x=320
        )
        self.assertTrue(detect_lullaby(fr_init, scanner=sc_ocean, now=1.0)["bar_found"])
        fr_ocean = _make_synthetic_lullaby_frame(
            width=mon["width"], height=mon["height"], bar_top=175, bar_h=38, bar_left=200, bar_right=440, fish_x=520, with_snow=False
        )
        fr_ocean[:, :] = (30, 55, 110)
        fr_ocean[173:175, 18:744] = (238, 240, 245)
        fr_ocean[214:216, 18:744] = (238, 240, 245)
        fr_ocean[175:214, 200:441] = (96, 110, 146)
        r_ocean = detect_lullaby(fr_ocean, scanner=sc_ocean, now=1.02)
        self.assertTrue(r_ocean["bar_found"])
        self.assertLessEqual(abs(r_ocean["bar_left"] - 200), 8)

        # Hotbar auto-hide mid-catch AFTER _settled_frames >= 12 shifts bar DOWN (+71px: 175 -> 246):
        # must NOT falsely reject as closing animation and poison detection!
        sc_drop = LullabyScanner()
        t_d = 1.0
        for step in range(16):
            fr_hi = _make_synthetic_lullaby_frame(
                width=mon["width"],
                height=mon["height"],
                bar_top=175,
                bar_h=38,
                bar_left=79,
                bar_right=682,
                fish_x=380,
            )
            detect_lullaby(fr_hi, scanner=sc_drop, now=t_d)
            t_d += 0.03
        self.assertGreaterEqual(sc_drop._settled_frames, 12)
        for step in range(8):
            fr_lo = _make_synthetic_lullaby_frame(
                width=mon["width"],
                height=mon["height"],
                bar_top=246,
                bar_h=38,
                bar_left=79,
                bar_right=682,
                fish_x=380,
            )
            r_lo = detect_lullaby(fr_lo, scanner=sc_drop, now=t_d)
            self.assertTrue(r_lo["bar_found"])
            self.assertTrue(r_lo["active"])
            t_d += 0.03

        # Idle screen with bright white snow + yellow bait text ("Increases Strength...") + top of hotbar:
        # must NOT false-trigger REELING!
        idle_snow_text = np.full((mon["height"], mon["width"], 3), (236, 239, 242), dtype=np.uint8)
        idle_snow_text[228:244, 140:640:6] = (207, 197, 40)
        idle_snow_text[228:244, 141:640:6] = (159, 146, 101)
        idle_snow_text[260:294, 0:72] = (165, 228, 250)  # hotbar slot 1 cyan highlight edge
        sc_idle = LullabyScanner()
        for step in range(4):
            r_idle = detect_lullaby(idle_snow_text, scanner=sc_idle, now=3.0 + step * 0.03)
            self.assertFalse(r_idle["bar_found"])
            self.assertFalse(r_idle["active"])

    def test_zero_black_click_spark_immunity_and_stable_sweep_bounds(self):
        """Verify localized orange sparks never false-flash, sweep bounds stabilize, and 1.0x never clicks black."""
        sc = LullabyScanner(sector_focus="left")
        t = 10.0
        for ang in (280.0, 265.0, 250.0, 235.0, 220.0, 205.0):
            fr = _make_synthetic_lullaby_frame(pend_deg=ang)
            r = detect_lullaby(fr, scanner=sc, now=t)
            t += 0.025
        self.assertTrue(r["lullaby_calibrated"])
        # Sweep bounds stay anchored at symmetric default (185.0, 355.0) until >=1.6s history
        self.assertEqual(sc._sweep_bounds(), (185.0, 355.0))

        # Localized ~18 deg orange spark near left sector (mimics Prismatic progress/hit spark)
        # must NOT false-trigger crimson miss flash (`lullaby_flash == False`)
        fr_spark = _make_synthetic_lullaby_frame(pend_deg=245.0)
        h, w = fr_spark.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        bx = w * 0.5
        by = float(178 - 4)
        rad = float(sc.radius or 136)
        dist = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
        ang_grid = (np.degrees(np.arctan2(yy - by, xx - bx)) + 360.0) % 360.0
        spark_mask = (np.abs(dist - rad) <= 8.0) & (ang_grid >= 197.0) & (ang_grid <= 214.0)
        fr_spark[spark_mask] = (255, 165, 55)
        r_spark = detect_lullaby(fr_spark, scanner=sc, now=t)
        self.assertFalse(r_spark["lullaby_flash"])

        # 1-ring bright aurora clutter at 266 deg must NOT steal pendulum angle from true 220 deg blade
        fr_aurora = _make_synthetic_lullaby_frame(pend_deg=220.0)
        ring1_aurora = (np.abs(dist - rad) <= 1.2) & (ang_grid >= 260.0) & (ang_grid <= 272.0)
        fr_aurora[ring1_aurora] = (240, 245, 250)
        r_aurora = detect_lullaby(fr_aurora, scanner=sc, now=t + 0.015)
        self.assertIsNotNone(r_aurora["lullaby_angle"])
        self.assertLessEqual(abs(float(r_aurora["lullaby_angle"]) - 220.0), 8.0)

        # Whereas crimson inner moon flash (real miss animation) triggers `lullaby_flash == True`
        fr_moon_miss = _make_synthetic_lullaby_frame(pend_deg=250.0)
        moon_mask = (yy <= by) & (dist <= rad * 0.70)
        fr_moon_miss[moon_mask] = (225, 52, 52)
        r_moon = detect_lullaby(fr_moon_miss, scanner=sc, now=t + 0.02)
        self.assertTrue(r_moon["lullaby_flash"])

        # Sweep bounds adapt once >=1.6s spanning turnaround samples [186..354] are recorded
        sc_swp = LullabyScanner(sector_focus="left")
        t_swp = 20.0
        for step in range(95):
            # Clean triangle swing between 187 and 353 (T=0.84s)
            phase = ((step * 0.02) % 0.84) / 0.84
            deg = 187.0 + (353.0 - 187.0) * (phase * 2.0 if phase <= 0.5 else 2.0 * (1.0 - phase))
            sc_swp._record_pll_sample(t_swp + step * 0.02, deg)
        lo_swp, hi_swp = sc_swp._sweep_bounds()
        self.assertGreaterEqual(lo_swp, 185.0)
        self.assertLessEqual(hi_swp, 355.0)

        # Sub-frame consume synchronization prevents duplicate triggering on the same target beat
        sc_sub = LullabyScanner(sector_focus="left")
        sc_sub.sectors = [(180, 196), (344, 360)]
        sc_sub.sector_armed = {0: True, 1: True}
        sc_sub._pll_scheduled_fire_t = 12.34
        sc_sub._pll_scheduled_target_t = 12.40
        sc_sub._pll_scheduled_sector = 0
        sc_sub.mark_hit_consumed(0, 12.40)
        self.assertFalse(sc_sub.sector_armed[0])
        self.assertIsNone(sc_sub._pll_scheduled_fire_t)
        self.assertAlmostEqual(sc_sub._pll_consumed_targets[0], 12.40)
        self.assertEqual(sc_sub.hit_count, 1)

        # Strict Zero-Black-Click policy on 1.0x modes vs rescue allowed on slow >=1.35s modes
        fake_mouse = _FakeMouse()
        ctrl = LullabyController(mouse_controller=fake_mouse)
        ctrl.update(
            {
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 380,
                "target_x": 380,
                "frame_width": 762,
                "lullaby_hit": False,
                "lullaby_period_s": 0.83,
                "lullaby_next_hit_in": 0.65,
            },
            now=1.00,
        )
        ctrl.update(
            {
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 420,
                "target_x": 420,
                "frame_width": 762,
                "lullaby_hit": False,
                "lullaby_period_s": 0.83,
                "lullaby_next_hit_in": 0.63,
            },
            now=1.02,
        )
        self.assertEqual(fake_mouse.events, [], "1.0x modes must never initiate black-arc presses")

        # Slow >=1.35s mode permits emergency escape press when fish sprints right past bar
        ctrl.update(
            {
                "bar_found": True,
                "bar_left": 180,
                "bar_right": 340,
                "bar_center": 260,
                "fish_found": True,
                "fish_x": 445,
                "target_x": 445,
                "frame_width": 762,
                "lullaby_hit": False,
                "lullaby_period_s": 1.68,
                "lullaby_next_hit_in": 0.61,
            },
            now=1.04,
        )
        self.assertGreaterEqual(len(fake_mouse.events), 1)
        self.assertEqual(fake_mouse.events[0][0], "press")

    def test_quickening_fortuitous_glow_ember_immunity_and_pll_plateau_guard(self):
        """
        Verify dark-rim blade tracking over glowing wide bright sectors (Quickening/Fortuitous),
        rejection of fiery orange sparks in sector/flash detection, and immunity to stale PLL plateaus.
        """
        sc = LullabyScanner(sector_focus="sides")
        t = 10.0

        def _make_wide_glow_frame(sectors, true_deg: float, with_ember: bool = False):
            fr = _make_synthetic_lullaby_frame(
                sectors=sectors,
                pend_deg=None,
                with_snow=False,
            )
            h, w = fr.shape[:2]
            bx = w * 0.5
            by = float(178 - 4)
            rad = int(round(w * 0.184))
            half_thick = max(6, int(round(w * 0.018)))
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
            ang = (np.degrees(np.arctan2(yy - by, xx - bx)) + 360.0) % 360.0
            in_ring = (dy_mask := (yy <= by)) & (np.abs(dist - rad) <= half_thick)
            for a0, a1 in sectors:
                in_sec = in_ring & (ang >= float(a0)) & (ang <= float(a1))
                # Simulate Quickening/Fortuitous bright white sector pulse (~250)
                fr[in_sec] = (250, 248, 244)
            in_s = any(a0 <= true_deg <= a1 for a0, a1 in sectors)
            r_rad = math.radians(true_deg)
            for rr in range(int(rad * 0.72), int(rad * 1.07)):
                px = int(round(bx + rr * math.cos(r_rad)))
                py = int(round(by + rr * math.sin(r_rad)))
                if 6 <= px < w - 6 and 6 <= py < h - 6:
                    if in_s:
                        # Hollow white blade framed by dark neutral black outlines over white sector
                        fr[py - 4:py + 5, px - 5:px + 6] = (32, 34, 38)
                        fr[py - 2:py + 3, px - 2:px + 3] = (248, 250, 252)
                    else:
                        fr[py - 3:py + 4, px - 5:px + 6] = (248, 250, 252)
            if with_ember:
                # Localized orange progress spark on right dark track (316..334 deg)
                ember = dy_mask & (dist >= rad * 0.65) & (dist <= rad * 1.08) & (ang >= 316.0) & (ang <= 334.0)
                fr[ember] = (255, 145, 22)
            return fr

        # Quickening: settle first, then sweep cleanly across 0.80s cycle including glowing [180..272]
        for step in range(8):
            fr = _make_wide_glow_frame(((180, 272),), true_deg=345.0 - step * 6.0, with_ember=True)
            detect_lullaby(fr, scanner=sc, now=t)
            t += 0.025
        self.assertEqual(sc.sectors, [(180, 272)])

        # Blade inside glowing white [180..272] at ~218 deg + orange ember at 316..334 deg
        errs = []
        for ang_deg in (290.0, 275.0, 255.0, 236.0, 218.0, 200.0, 190.0, 205.0, 222.0, 240.0):
            fr = _make_wide_glow_frame(((180, 272),), true_deg=ang_deg, with_ember=True)
            res = detect_lullaby(fr, scanner=sc, now=t)
            self.assertFalse(res["lullaby_flash"])
            self.assertEqual(res["lullaby_sectors"], [(180, 272)])
            if res["lullaby_angle"] is not None:
                errs.append(abs(float(res["lullaby_angle"]) - ang_deg))
            t += 0.032
        self.assertGreaterEqual(len(errs), 6)
        self.assertLessEqual(max(errs), 10.0)

        # Fortuitous mirror: glowing right half [268..360] tracks dark-rim blade at ~315 deg
        sc_fort = LullabyScanner(sector_focus="sides")
        tf = 10.0
        for step in range(8):
            detect_lullaby(_make_wide_glow_frame(((268, 360),), true_deg=200.0 + step * 5.0), scanner=sc_fort, now=tf)
            tf += 0.025
        res_f = detect_lullaby(_make_wide_glow_frame(((268, 360),), true_deg=316.0), scanner=sc_fort, now=tf)
        self.assertIsNotNone(res_f["lullaby_angle"])
        self.assertLessEqual(abs(float(res_f["lullaby_angle"]) - 316.0), 10.0)

        # PLL plateau guard: duplicate stuck 198 deg readings over 100ms must not halve omega (~1.6s)
        sc_pll = LullabyScanner(sector_focus="sides")
        tp = 30.0
        for step in range(28):
            # True T = 0.80s sine wave over travel range [196..344]
            phase = 2.0 * math.pi * (step * 0.032) / 0.80
            deg = 270.0 + 82.0 * math.cos(phase)
            if step in (9, 10, 11, 12):
                deg = 198.0
            sc_pll._record_pll_sample(tp + step * 0.032, deg)
        self.assertIsNotNone(sc_pll._pll_period_s)
        self.assertLessEqual(abs(float(sc_pll._pll_period_s) - 0.80), 0.12)

    def test_strengthening_wide_bar_zero_black_click_and_slow_pll_lock(self):
        """
        Verify wide Strengthening bars never bypass Zero-Black-Click with urgent=True while
        the fish is still inside the bar, and 0.5x slow PLL waits >=0.45s before locking cleanly
        even with slight center asymmetry and apex gaps.
        """
        mouse = _FakeMouse()
        ctrl = LullabyController(mouse_controller=mouse)
        info_wide = {
            "bar_found": True,
            "bar_left": 76,
            "bar_right": 697,
            "bar_center": 386,
            "fish_x": 520,
            "frame_width": 762,
            "lullaby_hit": False,
            "lullaby_period_s": 1.57,
            "lullaby_angle": 215.0,
        }
        want_hold, urgent = ctrl._compute_want_hold(info_wide, 10.0)
        self.assertTrue(want_hold)
        self.assertFalse(urgent)
        for i in range(4):
            self.assertFalse(ctrl.update(info_wide, now=10.0 + i * 0.032))
        self.assertEqual(mouse.events, [])

        # Narrow bar genuine escape right past bar_right triggers critical_escape
        ctrl_narrow = LullabyController(mouse_controller=_FakeMouse())
        ctrl_narrow._compute_want_hold(
            {
                "bar_found": True,
                "bar_left": 80,
                "bar_right": 240,
                "bar_center": 160,
                "fish_x": 200,
                "frame_width": 762,
                "lullaby_period_s": 1.57,
            },
            20.0,
        )
        ctrl_narrow.fish_vel = 220.0
        _, urgent_escape = ctrl_narrow._compute_want_hold(
            {
                "bar_found": True,
                "bar_left": 80,
                "bar_right": 240,
                "bar_center": 160,
                "fish_x": 310,
                "frame_width": 762,
                "lullaby_period_s": 1.57,
            },
            20.04,
        )
        self.assertTrue(urgent_escape)

        # Slow 0.5x PLL (T=1.57s with slight center=266deg asymmetry): short 0.25s slice stays unlocked
        sc_slow = LullabyScanner(sector_focus="sides")
        ts = 50.0
        dt = 0.032
        two_pi = 2.0 * math.pi
        for i in range(9):
            t_cur = ts + i * dt
            # Start mid-swing moving rightbound so samples fall in [205..265] over ~0.25s
            deg = 205.0 + i * 7.0
            sc_slow._record_pll_sample(t_cur, deg)
        self.assertIsNone(sc_slow._pll_period_s)

        # Full >=3.5s asymmetric 0.5x triangle waveform (center=266deg) locks within +/-0.05s of T=1.57s
        sc_slow.reset()
        for i in range(115):
            t_cur = ts + i * dt
            u = ((i * dt) % 1.57) / 1.57
            deg = 266.0 + 86.0 * (-1.0 + 4.0 * u if u <= 0.5 else 3.0 - 4.0 * u)
            sc_slow._record_pll_sample(t_cur, deg)
        self.assertIsNotNone(sc_slow._pll_period_s)
        self.assertLessEqual(abs(float(sc_slow._pll_period_s) - 1.57), 0.05)

        # Slow 0.28s prediction window gracefully predicts forward without None after 0.22s apex gap
        last_t = sc_slow._pll_unwrapped[-1][0]
        phi_ahead = sc_slow._predict_phi(last_t + 0.04)
        self.assertIsNotNone(phi_ahead)


if __name__ == "__main__":
    unittest.main()

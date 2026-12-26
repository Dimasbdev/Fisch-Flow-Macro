"""
Tests for Pinion's Aria rod profile, cyan->lavender bar & wing/needle fish detection,
gravity falling-note tracker, Dual-Coverage + Timed Intercept planning, and
GameVision/ReelController integration.
"""

import unittest

import numpy as np

from fischflow.app import settings as settings_manager
from fischflow.core import config, rods
from fischflow.core.controller import Button, ReelController
from fischflow.vision import GameVision, PinionScanner, detect_pinion


def _make_synthetic_pinion_frame(
    width: int = 838,
    height: int = 966,
    bar_top: int = 905,
    bar_h: int = 30,
    bar_left: int = 220,
    bar_right: int = 470,
    fish_x: int | None = 340,
    notes=(),
    with_snow: bool = True,
    with_banner_text: bool = False,
    daytime_sky: bool = False,
    crimson_bar: bool = False,
) -> np.ndarray:
    """Create a realistic cropped MONITOR_PINION RGB frame for deterministic tests."""
    sky_color = (115, 170, 230) if daytime_sky else (20, 24, 38)
    frame = np.full((height, width, 3), sky_color, dtype=np.uint8)

    if with_snow:
        snow_y = int(round(height * 0.65))
        frame[snow_y:, :] = (195, 204, 224)

    # Translucent outer track
    bar_bottom = min(height - 4, bar_top + bar_h)
    frame[bar_top - 2:bar_bottom + 3, 38:width - 38] = (176, 186, 222)

    if crimson_bar:
        frame[bar_top:bar_bottom + 1, max(0, bar_left):min(width, bar_right + 1)] = (198, 69, 81)
    else:
        # Cyan -> lavender-pink bar gradient fill
        bw = max(1, bar_right - bar_left + 1)
        for x in range(max(0, bar_left), min(width, bar_right + 1)):
            u = (x - bar_left) / bw
            col = (
                int(round(162 + 48 * u)),
                int(round(215 - 45 * u)),
                int(round(252 + 3 * u)),
            )
            frame[bar_top + 1:bar_bottom, x] = col
        # Top & bottom glowing border
        frame[bar_top - 1:bar_top + 1, max(0, bar_left):min(width, bar_right + 1)] = (182, 234, 252)
        frame[bar_bottom:bar_bottom + 2, max(0, bar_left):min(width, bar_right + 1)] = (200, 210, 252)

    # Fish cyan vertical needle + wing crest above bar_top
    if fish_x is not None:
        frame[bar_top + 1:bar_bottom, max(0, fish_x - 3):min(width, fish_x + 4)] = (159, 200, 254)
        wy0 = max(0, bar_top - 38)
        wy1 = max(wy0 + 4, bar_top - 6)
        frame[wy0:wy1, max(0, fish_x - 8):min(width, fish_x + 9)] = (204, 212, 250)

    # Optional wide horizontal toast banner ("Harmonized") that must NOT be treated as a note
    if with_banner_text:
        frame[170:215, 220:610] = (195, 200, 235)

    # Compact falling lavender-blue musical notes
    for nx, ny in notes:
        y0 = max(0, int(round(ny)) - 26)
        y1 = min(bar_top - 5, int(round(ny)) + 26)
        x0 = max(0, int(round(nx)) - 18)
        x1 = min(width, int(round(nx)) + 18)
        if y1 > y0 and x1 > x0:
            frame[y0:y1, x0:x1] = (196, 188, 254)

    return frame


class _FakeMouse:
    def __init__(self):
        self.events = []

    def press(self, btn):
        self.events.append(("press", btn))

    def release(self, btn):
        self.events.append(("release", btn))


class TestPinionAriaSupport(unittest.TestCase):
    def setUp(self):
        self._saved_cfg = settings_manager.snapshot_config()
        config.update_screen_resolution(1920, 1080, 0, 0)

    def tearDown(self):
        settings_manager.apply_settings_dict(self._saved_cfg)
        config.update_screen_resolution(1920, 1080, 0, 0)

    def test_rod_profile_and_monitor_scaling(self):
        for alias in ("Pinion's Aria", "pinion aria", "pinion", "aria"):
            self.assertEqual(rods.resolve_rod_name(alias), "Pinion's Aria")

        prof = rods.get_rod_profile("Pinion's Aria")
        self.assertTrue(prof.is_pinion)
        self.assertIn("--pinion-aria", prof.cli_flags)
        self.assertIn("--pinion", prof.cli_flags)
        self.assertGreater(rods.get_stopping_multiplier("Pinion's Aria"), 2.0)

        mon1080 = dict(config.MONITOR_PINION)
        self.assertEqual(mon1080["top"], 0)
        self.assertGreater(mon1080["width"], config.BAR_WIDTH)
        self.assertGreaterEqual(mon1080["height"], config.BAR_BOTTOM)

        config.update_screen_resolution(2560, 1440, 10, 20)
        self.assertEqual(config.MONITOR_PINION["top"], 20)
        self.assertGreater(config.MONITOR_PINION["width"], mon1080["width"])
        self.assertGreater(config.MONITOR_PINION["height"], mon1080["height"])

    def test_bar_fish_and_snow_banner_rejection(self):
        gv = GameVision(1920, 1080)
        # Feed 3 falling frames (ny: 400 -> 430 -> 465) so gravity tracker confirms downward note
        for idx_f, ny_val in enumerate((400, 430, 465)):
            frame = _make_synthetic_pinion_frame(
                bar_left=190,
                bar_right=440,
                fish_x=310,
                notes=((620, ny_val),),
                with_snow=True,
                with_banner_text=True,
            )
            res = detect_pinion(frame, scanner=gv.pinion_scanner, now=1.0 + idx_f * 0.05)
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertLessEqual(abs(res["bar_left"] - 190), 4)
        self.assertLessEqual(abs(res["bar_right"] - 440), 4)
        self.assertTrue(res["fish_found"])
        self.assertLessEqual(abs(res["fish_x"] - 310), 6)
        self.assertEqual(res["notes_active"], 1)
        self.assertLessEqual(abs(res["note_x"] - 620), 6)

        # Pure blue-white snowy idle frame without bar must NOT false-trigger
        gv_idle = GameVision(1920, 1080)
        snow = np.full((966, 838, 3), (200, 212, 238), dtype=np.uint8)
        snow[890:945, :] = (212, 224, 248)
        for _ in range(3):
            res_idle = gv_idle.detect_bar_and_fish(snow, special_rod="Pinion's Aria")
        self.assertFalse(res_idle["bar_found"])
        self.assertFalse(res_idle["active"])

    def test_dual_coverage_and_timed_note_intercept_never_skips(self):
        # 1. Dual coverage: fish=320 and note=380 fit simultaneously inside bar [180..440] -> target stays on fish!
        scanner = PinionScanner()
        t = 0.0
        for step in range(8):
            t += 0.04
            ny = 450.0 + 400.0 * (step * 0.04)
            fr = _make_synthetic_pinion_frame(bar_left=180, bar_right=440, fish_x=320, notes=((380, ny),))
            res = detect_pinion(fr, scanner=scanner, now=t)
        self.assertTrue(res["bar_found"])
        self.assertEqual(res["target_x"], 320)
        self.assertFalse(res["is_note"])

        # 2. Far cross-track note (note=120 while bar=[420..660], fish=580):
        #    Must track fish early while TTI > t_move, then sprint toward dual_tgt before impact,
        #    and cover note=120 cleanly on impact (0 missed notes)!
        scanner2 = PinionScanner()
        y0, v0, a = 40.0, 380.0, 300.0
        dt = 0.033
        intercept_started = False
        stayed_on_fish_early = False
        bar_c = 540.0
        last_tgt = 580

        for step in range(52):
            now = step * dt
            ny = y0 + v0 * now + 0.5 * a * now * now
            # Simulate responsive bar movement toward previous target
            bar_c += np.clip(last_tgt - bar_c, -45.0, 45.0)
            bl = int(round(bar_c - 120.0))
            br = int(round(bar_c + 120.0))
            active_notes = ((120, ny),) if ny < 890 else ()
            fr = _make_synthetic_pinion_frame(
                bar_left=bl,
                bar_right=br,
                fish_x=580,
                notes=active_notes,
            )
            res2 = detect_pinion(fr, scanner=scanner2, now=now)
            last_tgt = res2["target_x"]
            if res2["note_x"] > 0 and now < 0.65 and not res2["is_note"] and res2["target_x"] == 580:
                stayed_on_fish_early = True
            if res2["is_note"]:
                intercept_started = True
                # Never blindly go beyond [note_x .. fish_x]: dual clamping stops at right edge near fish
                self.assertGreaterEqual(res2["target_x"], 120)
                self.assertLessEqual(res2["target_x"], 260)

        self.assertTrue(stayed_on_fish_early)
        self.assertTrue(intercept_started)
        self.assertEqual(scanner2.notes_hit, 1)
        self.assertEqual(scanner2.notes_missed, 0)

    def test_controller_and_gamevision_integration(self):
        gv = GameVision(1920, 1080)
        mouse = _FakeMouse()
        ctrl = ReelController(mouse_controller=mouse)

        fr1 = _make_synthetic_pinion_frame(bar_left=200, bar_right=440, fish_x=640, notes=((650, 760),))
        gv.detect_bar_and_fish(fr1, special_rod="Pinion's Aria")
        fr2 = _make_synthetic_pinion_frame(bar_left=200, bar_right=440, fish_x=640, notes=((650, 785),))
        info = gv.detect_bar_and_fish(fr2, special_rod="Pinion's Aria")
        self.assertEqual(info["special_rod"], "Pinion's Aria")
        self.assertTrue(info["active"])
        ctrl.update(
            info["bar_center"],
            info["target_x"],
            info["frame_width"],
            bar_left=info["bar_left"],
            bar_right=info["bar_right"],
            special_rod="Pinion's Aria",
            is_note=bool(info["is_note"]),
        )
        self.assertTrue(ctrl.is_holding)
        self.assertIn(("press", Button.left), mouse.events)

    def test_controller_suppresses_fake_fish_vel_on_note_target_jump(self):
        mouse = _FakeMouse()
        ctrl = ReelController(mouse_controller=mouse)

        # Warm up while sliding slightly left tracking fish_x=274
        for idx, bc in enumerate((300, 290, 280, 270, 250)):
            ctrl._prev_t = idx * 0.03
            ctrl.prev_bar = bc + 10
            ctrl.prev_fish = 274
            ctrl.fish_vel = -15.0
            ctrl.bar_vel = -280.0
            ctrl.update(bc, 274, 838, bar_left=bc - 124, bar_right=bc + 124, special_rod="Pinion's Aria", is_note=False)

        # Sudden discrete target jump fish_x=274 -> note target=482 while bar_vel is negative:
        # must NOT treat the target step as +3000 px/s fish_vel and release mouse!
        ctrl.update(
            245,
            482,
            838,
            bar_left=121,
            bar_right=369,
            special_rod="Pinion's Aria",
            is_note=True,
        )
        self.assertTrue(ctrl.is_holding)
        self.assertEqual(ctrl.fish_vel, 0.0)

    def test_crimson_miss_flash_and_fast_bar_displacement_continuity(self):
        scanner = PinionScanner()
        # Establish normal pastel bar lock
        for i in range(3):
            fr = _make_synthetic_pinion_frame(bar_left=295, bar_right=542, fish_x=410)
            res = detect_pinion(fr, scanner=scanner, now=1.0 + i * 0.04)
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])

        # Simulate wide fast shift (>220px) + crimson miss-flash bar -> must stay locked with no dropout
        fr_shift = _make_synthetic_pinion_frame(bar_left=71, bar_right=318, fish_x=156)
        res_shift = detect_pinion(fr_shift, scanner=scanner, now=1.16)
        self.assertTrue(res_shift["bar_found"])
        self.assertLessEqual(abs(res_shift["bar_left"] - 71), 4)
        self.assertLessEqual(abs(res_shift["fish_x"] - 156), 6)

        fr_crim = _make_synthetic_pinion_frame(bar_left=310, bar_right=554, fish_x=156, crimson_bar=True)
        res_crim = detect_pinion(fr_crim, scanner=scanner, now=1.20)
        self.assertTrue(res_crim["active"])
        self.assertTrue(res_crim["bar_found"])
        self.assertLessEqual(abs(res_crim["bar_center"] - 432), 18)

    def test_daytime_sky_rapid_note_lock_duplicate_frames_and_commit_latch(self):
        scanner = PinionScanner()
        # Establish bar over daytime sky ([115, 170, 230]) + snow
        for i in range(3):
            fr = _make_synthetic_pinion_frame(bar_left=120, bar_right=365, fish_x=180, daytime_sky=True)
            detect_pinion(fr, scanner=scanner, now=1.0 + i * 0.03)

        # Rapid upper-corridor note lock in just 2 falling frames (y: 22 -> 38)
        f1 = _make_synthetic_pinion_frame(bar_left=120, bar_right=365, fish_x=180, notes=((620, 22),), daytime_sky=True)
        r1 = detect_pinion(f1, scanner=scanner, now=1.10)
        self.assertEqual(r1["notes_active"], 0)

        f2 = _make_synthetic_pinion_frame(bar_left=120, bar_right=365, fish_x=180, notes=((620, 38),), daytime_sky=True)
        r2 = detect_pinion(f2, scanner=scanner, now=1.14)
        self.assertEqual(r2["notes_active"], 1)
        self.assertLessEqual(abs(r2["note_x"] - 620), 6)

        # Feed duplicate frames at mid-drop (y constant -> must not corrupt velocity) and sprint late -> is_note must stay latched
        y_vals = [180, 210, 240, 240, 290, 290, 350, 420, 500, 590, 690, 800]
        was_latched = False
        dropped_mid_sprint = False
        t = 1.45
        for y in y_vals:
            t += 0.033
            fr = _make_synthetic_pinion_frame(bar_left=120, bar_right=365, fish_x=180, notes=((620, y),), daytime_sky=True)
            res = detect_pinion(fr, scanner=scanner, now=t)
            if res["is_note"]:
                was_latched = True
            elif was_latched and res["notes_active"] > 0:
                dropped_mid_sprint = True
        self.assertTrue(was_latched)
        self.assertFalse(dropped_mid_sprint)

    def test_dimmed_bar_and_no_is_note_toggle_near_edge(self):
        # 1. Even 100% stateless, a dimmed grey bar ([155,139,161]) with glowing cyan/lavender top+bot rims
        #    plus an adjacent outside fish needle only 13px away must NOT bridge onto the fish needle!
        frame = np.full((966, 838, 3), (20, 24, 38), dtype=np.uint8)
        frame[899:950, 38:800] = (176, 186, 222)
        bl, br, bt, bb = 275, 512, 901, 947
        frame[bt + 3:bb - 2, bl:br + 1] = (155, 139, 161)
        frame[bt:bt + 3, bl:br + 1] = (182, 234, 252)
        frame[bb - 2:bb + 1, bl:br + 1] = (200, 210, 252)
        # Adjacent outside fish needle only 14px right of br (x=526) plus nearby falling note at x=620
        fx = 528
        frame[bt:bb + 1, fx - 2:fx + 3] = (175, 193, 253)
        frame[bt - 42:bt - 6, fx - 10:fx + 11] = (210, 185, 253)
        frame[bt - 38:bt - 10, 610:630] = (196, 188, 254)

        res = detect_pinion(frame, scanner=None, now=1.0)
        self.assertTrue(res["bar_found"])
        self.assertLessEqual(abs(res["bar_left"] - bl), 5)
        self.assertLessEqual(abs(res["bar_right"] - br), 5)
        self.assertTrue(res["fish_found"])
        self.assertLessEqual(abs(res["fish_x"] - fx), 6)

        # 2. Once committed_note_id latches, fish_x drifting right onto max_c must NOT flip is_note=False
        scanner = PinionScanner()
        t = 1.0
        for step in range(4):
            fr = _make_synthetic_pinion_frame(bar_left=150, bar_right=398, fish_x=220)
            detect_pinion(fr, scanner=scanner, now=t)
            t += 0.03
        was_note = False
        toggled_off = False
        for idx, ny in enumerate((40.0, 70.0, 320.0, 440.0, 560.0, 680.0, 790.0)):
            fx_cur = 520 if idx < 4 else 528  # drifts inside max_c (~530) late in sprint
            fr = _make_synthetic_pinion_frame(bar_left=280, bar_right=528, fish_x=fx_cur, notes=((620, ny),))
            r = detect_pinion(fr, scanner=scanner, now=t + idx * 0.12)
            if r["is_note"]:
                was_note = True
            elif was_note and r["notes_active"] > 0:
                toggled_off = True
        self.assertTrue(was_note)
        self.assertFalse(toggled_off)

    def test_collapsed_hotbar_lower_bar_and_overlay_clear_of_capture(self):
        config.update_screen_resolution(1920, 1080, 0, 0)
        mon = config.MONITOR_PINION
        self.assertGreaterEqual(mon["height"], 1000)

        # Overlay top must sit strictly below MONITOR_PINION capture bottom
        overlay_bar_y = config.BAR_TOP + config.BAR_HEIGHT + config.PINION_BAR_BOTTOM_EXTRA + 6
        self.assertGreater(overlay_bar_y, mon["height"])

        # Collapsed-hotbar minigame bar sits lower (~y=952..997) -> must still lock cleanly
        sc = PinionScanner()
        for step in range(3):
            fr = _make_synthetic_pinion_frame(
                width=mon["width"],
                height=mon["height"],
                bar_top=952,
                bar_h=44,
                bar_left=286,
                bar_right=542,
                fish_x=427,
            )
            res = detect_pinion(fr, scanner=sc, now=1.0 + step * 0.03)
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertLessEqual(abs(res["bar_left"] - 286), 4)
        self.assertLessEqual(abs(res["bar_right"] - 542), 4)
        self.assertTrue(res["fish_found"])
        self.assertLessEqual(abs(res["fish_x"] - 427), 6)


if __name__ == "__main__":
    unittest.main()

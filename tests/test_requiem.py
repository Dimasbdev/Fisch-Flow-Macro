import sys
import unittest
import numpy as np

sys.path.insert(0, ".")

from fischflow.core import config
from fischflow.app.settings import _SETTING_SCHEMA, DEFAULT_CONFIG_SNAPSHOT
from fischflow.core.rods import get_rod_profile, list_rod_profiles, resolve_rod_name, get_stopping_multiplier
from fischflow.core.controller import ReelController
from fischflow.vision import GameVision, detect_requiem_bar


def _make_requiem_frame(
    bar_l=205,
    bar_r=552,
    fish_x=380,
    bg_rgb=(68, 76, 72),
    draw_cap=True,
    draw_icon=True,
    draw_progress_flare=False,
    y0=52,
    y1=96,
    h=126,
    w=762,
):
    frame = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    # Dark charcoal track band behind bar
    frame[y0:y1 + 1, :] = (21, 24, 24)

    # Dark-centered emerald gradient bar (bright emerald outer ends, dark middle, bright top/bot rim)
    bw = max(1, bar_r - bar_l)
    for x in range(bar_l, bar_r + 1):
        u = abs((x - bar_l) / float(bw) - 0.5) * 2.0  # 1 at caps, 0 at center
        for yy in range(y0 + 4, y1 - 3):
            v = max(0.0, (yy - (y0 + 4)) / float(max(1, (y1 - 3) - (y0 + 4))))
            intensity = 0.35 + 0.55 * v + 0.25 * u
            col = (
                int(min(255, 22 + 34 * intensity)),
                int(min(255, 62 + 95 * intensity)),
                int(min(255, 50 + 76 * intensity)),
            )
            frame[yy, x] = col
    frame[y0:y0 + 4, bar_l:bar_r + 1] = (74, 196, 159)
    frame[y1 - 3:y1 + 1, bar_l:bar_r + 1] = (68, 178, 144)

    # Internal black <- and -> arrow zones (middle rows only, never piercing top rim)
    for ax in (bar_l + 34, bar_r - 34):
        if bar_l + 10 < ax < bar_r - 10:
            frame[y0 + 12:y1 - 11, ax - 8:ax + 9] = (14, 22, 18)

    # Vertical pill needle at fish_x
    if 0 <= fish_x < w:
        nl = max(0, fish_x - 5)
        nr = min(w, fish_x + 6)
        frame[y0:y1 + 1, nl:nr] = (18, 36, 30)
        # Emerald outline borders on needle
        if nl < w:
            frame[y0:y1 + 1, nl] = (62, 158, 128)
        if nr - 1 >= 0:
            frame[y0:y1 + 1, nr - 1] = (62, 158, 128)
        if draw_cap and y0 >= 10:
            frame[y0 - 9:y0 - 1, nl:min(w, nl + 2)] = (77, 165, 137)
            frame[y0 - 9:y0 - 1, max(0, nr - 2):nr] = (77, 165, 137)
            frame[y0 - 9:y0 - 7, nl:nr] = (77, 165, 137)
        if draw_icon and y0 >= 32:
            frame[y0 - 32:y0 - 12, max(0, fish_x - 10):min(w, fish_x + 6)] = (66, 135, 112)

    if draw_progress_flare and y1 + 20 < h:
        frame[y1 + 16:min(h, y1 + 22), bar_l:bar_l + 240] = (52, 188, 138)
    return frame


class _MockMouse:
    def __init__(self):
        self.held = False
        self.events = []

    def press(self, btn):
        self.held = True
        self.events.append("press")

    def release(self, btn):
        self.held = False
        self.events.append("release")


class _FakeClock:
    def __init__(self, t0=100.0):
        self.t = t0

    def __call__(self):
        return self.t


class TestRequiemProfile(unittest.TestCase):
    def test_profile_cli_aliases_and_settings(self):
        names = [p.name for p in list_rod_profiles()]
        self.assertIn("Requiem", names)
        for alias in ("Requiem", "requiem", "REQUIEM"):
            self.assertEqual(resolve_rod_name(alias), "Requiem")
        prof = get_rod_profile("Requiem")
        self.assertTrue(prof.is_requiem)
        self.assertEqual(prof.has_tuning_panel, "requiem")
        self.assertIn("--requiem", prof.cli_flags)
        self.assertIn("--req", prof.cli_flags)
        self.assertAlmostEqual(get_stopping_multiplier("Requiem"), config.REQUIEM_STOPPING_DISTANCE_MULTIPLIER)
        for k in ("requiem_rhythm_tap", "requiem_action_delay_ms", "requiem_stopping_distance_multiplier"):
            self.assertIn(k, _SETTING_SCHEMA)
            self.assertIn(k, DEFAULT_CONFIG_SNAPSHOT)


class TestRequiemVision(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision(1920, 1080)
        self.gv.reset()

    def test_detects_emerald_bar_and_centered_needle_ignoring_arrows(self):
        f = _make_requiem_frame(bar_l=205, bar_r=552, fish_x=380, draw_progress_flare=True)
        res = self.gv.detect_bar_and_fish(f, special_rod="Requiem")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 205, delta=4)
        self.assertAlmostEqual(res["bar_right"], 552, delta=4)
        self.assertAlmostEqual(res["fish_x"], 380, delta=4)

    def test_detects_needle_outside_bar_and_overhead_icon_fallback(self):
        # 1. Needle far left on dark charcoal track outside emerald bar
        f_out = _make_requiem_frame(bar_l=320, bar_r=668, fish_x=140, draw_cap=True, draw_icon=True)
        res = self.gv.detect_bar_and_fish(f_out, special_rod="Requiem")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["fish_x"], 140, delta=5)

        # 2. Top needle cap occluded -> falls back cleanly to overhead teal fish icon
        self.gv.reset()
        f_icon = _make_requiem_frame(bar_l=205, bar_r=552, fish_x=420, draw_cap=False, draw_icon=True)
        res2 = self.gv.detect_bar_and_fish(f_icon, special_rod="Requiem")
        self.assertTrue(res2["bar_found"])
        self.assertTrue(res2["fish_found"])
        self.assertAlmostEqual(res2["fish_x"], 420, delta=8)

    def test_rejects_idle_and_cyan_buff_text(self):
        idle = np.full((106, 762, 3), (68, 76, 72), dtype=np.uint8)
        # Simulated bait buff text strip below center
        idle[80:92, 220:540] = (40, 175, 190)
        res = self.gv.detect_bar_and_fish(idle, special_rod="Requiem")
        self.assertFalse(res["active"])
        self.assertFalse(res["bar_found"])
        self.assertIsNone(detect_requiem_bar(idle))


class TestRequiemAntiSnapController(unittest.TestCase):
    def _run_sim(self, error_seq_fn, delay_ms=180, rhythm=True, steps=600, dt=0.004):
        import fischflow.core.controller as ctrl_mod
        orig_pc = ctrl_mod.time.perf_counter
        orig_delay = config.REQUIEM_ACTION_DELAY_MS
        orig_rhythm = config.REQUIEM_RHYTHM_TAP
        clock = _FakeClock(1000.0)
        ctrl_mod.time.perf_counter = clock
        config.REQUIEM_ACTION_DELAY_MS = delay_ms
        config.REQUIEM_RHYTHM_TAP = rhythm
        try:
            mouse = _MockMouse()
            rc = ReelController(mouse_controller=mouse)
            rc.reset()
            toggle_times = []
            prev_held = mouse.held
            hold_steps = 0
            for i in range(steps):
                clock.t += dt
                bar_c, fx = error_seq_fn(i, clock.t - 1000.0)
                rc.update(bar_c, fx, 762, bar_left=bar_c - 174, bar_right=bar_c + 174, special_rod="Requiem")
                if mouse.held != prev_held:
                    toggle_times.append((clock.t, "press" if mouse.held else "release"))
                    prev_held = mouse.held
                if mouse.held:
                    hold_steps += 1
            rc.release(force=True)
            gaps_ms = [
                (toggle_times[k][0] - toggle_times[k - 1][0]) * 1000.0
                for k in range(1, len(toggle_times))
            ]
            return toggle_times, gaps_ms, hold_steps / float(steps)
        finally:
            ctrl_mod.time.perf_counter = orig_pc
            config.REQUIEM_ACTION_DELAY_MS = orig_delay
            config.REQUIEM_RHYTHM_TAP = orig_rhythm

    def test_anti_snap_enforces_minimum_delay_on_rapid_reversals(self):
        # Violently oscillate fish +/-200px every 20ms; Requiem must NEVER toggle faster than delay_ms
        def jitter(_i, t):
            fx = 580 if int(t / 0.02) % 2 == 0 else 180
            return 380, fx

        for rhythm in (True, False):
            _, gaps, _ = self._run_sim(jitter, delay_ms=180, rhythm=rhythm, steps=500, dt=0.004)
            self.assertGreaterEqual(len(gaps), 6)
            self.assertGreaterEqual(min(gaps), 179.9)

    def test_rhythm_boost_pulses_safely_and_steers_proportionally(self):
        # Centered calm fish: Rhythm Boost must keep toggling (earning +5%/edge) while respecting >= 180ms
        times_ctr, gaps_ctr, duty_ctr = self._run_sim(lambda _i, _t: (380, 380), delay_ms=180, rhythm=True, steps=600)
        self.assertGreaterEqual(len(times_ctr), 10)
        self.assertGreaterEqual(min(gaps_ctr), 179.9)
        self.assertAlmostEqual(duty_ctr, 0.46, delta=0.14)

        # Fish slightly right inside rhythm zone -> higher hold duty while preserving >= 180ms gaps
        _, gaps_r, duty_r = self._run_sim(lambda _i, _t: (345, 380), delay_ms=180, rhythm=True, steps=600)
        self.assertGreaterEqual(min(gaps_r), 179.9)
        self.assertGreater(duty_r, duty_ctr + 0.10)

        # Fish slightly left inside rhythm zone -> lower hold duty while preserving >= 180ms gaps
        _, gaps_l, duty_l = self._run_sim(lambda _i, _t: (415, 380), delay_ms=180, rhythm=True, steps=600)
        self.assertGreaterEqual(min(gaps_l), 179.9)
        self.assertLess(duty_l, duty_ctr - 0.10)


if __name__ == "__main__":
    unittest.main()

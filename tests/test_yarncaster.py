import sys
import unittest
import numpy as np

sys.path.insert(0, ".")

from fischflow.core import config
from fischflow.core.rods import resolve_rod_name, get_rod_profile, get_stopping_multiplier
from fischflow.vision import GameVision, _yarncaster_bar_mask, detect_yarncaster_bar


def _make_yarncaster_frame(
    bar_l=215,
    bar_r=549,
    fish_x=380,
    head_rgb=(248, 82, 58),
    bg_rgb=(192, 195, 213),
    draw_head=True,
    draw_needle=True,
    y0=68,
    y1=116,
    h=156,
    w=762,
):
    frame = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    # Semi-transparent pastel track blended over background
    for x in range(w):
        t = x / float(max(1, w - 1))
        tint = np.array([228 * (1 - t) + 215 * t, 200 * (1 - t) + 190 * t, 212 * (1 - t) + 206 * t])
        bg_arr = np.array(bg_rgb, dtype=np.float32)
        frame[y0:y1 + 1, x] = np.clip(0.35 * tint + 0.65 * bg_arr, 0, 255).astype(np.uint8)
    # Pastel rainbow bar gradient (pink -> lavender -> baby blue -> peach -> gold)
    bw = max(1, bar_r - bar_l)
    for x in range(bar_l, bar_r + 1):
        u = (x - bar_l) / float(bw)
        if u < 0.5:
            k = u / 0.5
            col = (int(248 * (1 - k) + 174 * k), int(146 * (1 - k) + 213 * k), int(169 * (1 - k) + 238 * k))
        else:
            k = (u - 0.5) / 0.5
            col = (int(174 * (1 - k) + 250 * k), int(213 * (1 - k) + 208 * k), int(238 * (1 - k) + 154 * k))
        frame[y0 + 5:y1 - 4, x] = col
    # Bright pastel borders on top & bottom
    frame[y0:y0 + 4, bar_l:bar_r + 1] = (232, 238, 248)
    frame[y1 - 3:y1 + 1, bar_l:bar_r + 1] = (250, 232, 208)

    if draw_needle and 0 <= fish_x < w:
        frame[y0 + 4:y1 - 3, max(0, fish_x - 3):min(w, fish_x + 4)] = (244, 180, 192)
    if draw_head and 0 <= fish_x < w:
        frame[max(0, y0 - 52):max(1, y0 - 14), max(0, fish_x - 20):min(w, fish_x + 21)] = head_rgb
    return frame


class TestYarncasterProfile(unittest.TestCase):
    def test_profile_and_cli_aliases(self):
        for alias in ("Nico's Yarncaster", "yarncaster", "yarn", "nico"):
            self.assertEqual(resolve_rod_name(alias), "Nico's Yarncaster")
        prof = get_rod_profile("Nico's Yarncaster")
        for flag in ("--yarncaster", "--nicos-yarncaster", "--nico"):
            self.assertIn(flag, prof.cli_flags)
        self.assertIsNotNone(prof.gradient_stops)
        self.assertAlmostEqual(get_stopping_multiplier("Nico's Yarncaster"), config.YARNCASTER_STOPPING_DISTANCE_MULTIPLIER)


class TestYarncasterVision(unittest.TestCase):
    def setUp(self):
        self.gv = GameVision(1920, 1080)
        self.gv.reset()

    def test_detects_bar_and_cat_head_over_bright_snow_and_dark_water(self):
        for bg in ((205, 212, 226), (25, 34, 52)):
            for head_col in ((248, 82, 58), (246, 119, 130)):
                self.gv.reset()
                f = _make_yarncaster_frame(bar_l=215, bar_r=549, fish_x=380, head_rgb=head_col, bg_rgb=bg)
                res = self.gv.detect_bar_and_fish(f, special_rod="Nico's Yarncaster")
                self.assertTrue(res["active"])
                self.assertTrue(res["bar_found"])
                self.assertTrue(res["fish_found"])
                self.assertAlmostEqual(res["bar_left"], 215, delta=12)
                self.assertAlmostEqual(res["bar_right"], 549, delta=12)
                self.assertAlmostEqual(res["fish_x"], 380, delta=4)

    def test_detects_bar_at_left_edge_and_needle_fallback(self):
        f = _make_yarncaster_frame(bar_l=0, bar_r=330, fish_x=150, draw_head=False, draw_needle=True)
        res = self.gv.detect_bar_and_fish(f, special_rod="Nico's Yarncaster")
        self.assertTrue(res["bar_found"])
        self.assertTrue(res["fish_found"])
        self.assertAlmostEqual(res["bar_left"], 0, delta=6)
        self.assertAlmostEqual(res["bar_right"], 330, delta=12)
        self.assertAlmostEqual(res["fish_x"], 150, delta=6)

    def test_rejects_idle_snow_and_dark_water(self):
        for bg in ((205, 212, 226), (25, 34, 52)):
            self.gv.reset()
            idle = np.full((156, 762, 3), bg, dtype=np.uint8)
            res = self.gv.detect_bar_and_fish(idle, special_rod="Nico's Yarncaster")
            self.assertFalse(res["active"])
            self.assertFalse(res["bar_found"])
            self.assertFalse(res["fish_found"])

    def test_rejects_pink_text_and_ignores_outer_pink_glow(self):
        # Wide pink fish label / glowing mushrooms without blue->gold gradient must stay inactive
        wood = np.full((156, 762, 3), (95, 75, 82), dtype=np.uint8)
        wood[68:116, 120:420] = (232, 130, 175)
        res_fp = self.gv.detect_bar_and_fish(wood, special_rod="Nico's Yarncaster")
        self.assertFalse(res_fp["active"])

        # Real bar flanked by soft pink glow (x=145..210) & blue glow (x=551..585) must snap tightly
        self.gv.reset()
        f = _make_yarncaster_frame(bar_l=215, bar_r=549, fish_x=380, bg_rgb=(95, 75, 82))
        f[68:116, 145:215] = (218, 180, 176)
        f[68:116, 550:585] = (172, 195, 214)
        res = self.gv.detect_bar_and_fish(f, special_rod="Nico's Yarncaster")
        self.assertTrue(res["active"])
        self.assertAlmostEqual(res["bar_left"], 215, delta=8)
        self.assertAlmostEqual(res["bar_right"], 549, delta=8)

    def test_rejects_mushroom_needle_bridge_and_translucent_fish_overlap(self):
        # Regression from live bridge captures:
        # 1) Bar shifted right with red rock/mushroom at x=735..761 and detached needle at x=214..221
        #    must neither inflate width to 761 nor drop the frame via tricolor distortion.
        self.gv.reset()
        f = _make_yarncaster_frame(bar_l=334, bar_r=668, fish_x=217, draw_head=True, draw_needle=True, bg_rgb=(82, 65, 78))
        f[60:130, 735:762] = (232, 158, 172)
        res = self.gv.detect_bar_and_fish(f, special_rod="Nico's Yarncaster")
        self.assertTrue(res["active"])
        self.assertTrue(res["bar_found"])
        self.assertAlmostEqual(res["bar_left"], 334, delta=6)
        self.assertAlmostEqual(res["bar_right"], 668, delta=6)
        self.assertAlmostEqual(res["fish_x"], 217, delta=5)

        # 2) Semi-transparent glowing fish swimming behind track touching bar_left + wide red mushroom overhead
        self.gv.reset()
        f2 = _make_yarncaster_frame(bar_l=280, bar_r=616, fish_x=445, draw_head=True, draw_needle=True, bg_rgb=(75, 62, 72))
        # Vertically non-uniform translucent fish touching bar_left at x=160..280
        f2[68:84, 160:280] = (218, 178, 182)
        f2[84:102, 160:280] = (242, 206, 204)
        f2[102:117, 160:280] = (216, 176, 180)
        # Wide 61px overhead red prop on far right
        f2[14:64, 700:761] = (240, 120, 130)
        res2 = self.gv.detect_bar_and_fish(f2, special_rod="Nico's Yarncaster")
        self.assertTrue(res2["active"])
        self.assertAlmostEqual(res2["bar_left"], 280, delta=6)
        self.assertAlmostEqual(res2["bar_right"], 616, delta=6)
        self.assertAlmostEqual(res2["fish_x"], 445, delta=5)

        # 3) Wide 72px central gap where white paw + bite slash overlap inside intact pill borders
        self.gv.reset()
        f3 = _make_yarncaster_frame(bar_l=211, bar_r=546, fish_x=382, draw_head=True, draw_needle=True, bg_rgb=(75, 62, 72))
        for ry in range(74, 111):
            x_sl = 346 + int((ry - 74) * 1.9)
            f3[ry, max(346, x_sl - 4):min(418, x_sl + 5)] = (252, 248, 250)
        res3 = self.gv.detect_bar_and_fish(f3, special_rod="Nico's Yarncaster")
        self.assertTrue(res3["active"])
        self.assertTrue(res3["bar_found"])
        self.assertAlmostEqual(res3["bar_left"], 211, delta=6)
        self.assertAlmostEqual(res3["bar_right"], 546, delta=6)


if __name__ == "__main__":
    unittest.main()

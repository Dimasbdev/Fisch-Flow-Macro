"""
FischFlow Computer Vision Facade & GameVision Orchestrator.
Re-exports all modular rod detectors from `vision_modules/` and provides `GameVision`
for unified frame capture, multi-rod detection dispatch, pause menu & hotbar inspection.
"""

import threading
import time
import cv2
import numpy as np
import mss
from fischflow.core import config
from fischflow.core.rods import resolve_rod_name

from .common import (
    parse_color_list,
    rod_cap,
    find_row_runs,
    merge_runs,
    _select_best_fish_run,
    _neutral_white_mask,
    create_multi_color_mask,
)
from .standard import (
    _detect_standard_bar,
    _detect_standard_fish,
)
from .themed_rods import (
    _ruinous_bar_mask,
    _detect_ruinous_bar,
    _sanguine_bar_mask,
    _rainbow_bar_mask,
    _toxinburst_bar_mask,
    _fabulous_bar_mask,
    _evil_pitchfork_bar_mask,
    _toxic_spire_bar_mask,
    _onirifalx_bar_mask,
    _verdant_oath_bar_mask,
    _blade_glorp_bar_mask,
    _halibut_harpoon_bar_mask,
    _wishkeeper_bar_mask,
    _igneous_bar_mask,
    _igneous_translucent_mask,
    _detect_masked_bar_run,
    _detect_sanguine_fish,
    _detect_rainbow_fish,
    _detect_toxinburst_fish,
    _detect_fabulous_fish,
    _detect_evil_pitchfork_fish,
    _detect_toxic_spire_fish,
    _detect_onirifalx_fish,
    _detect_verdant_oath_fish,
    _detect_blade_glorp_fish,
    _detect_halibut_harpoon_fish,
    _detect_halibut_exclamation,
    _detect_wishkeeper_fish,
    _detect_yarncaster_fish,
    detect_yarncaster_bar,
    _requiem_bar_mask,
    _detect_requiem_fish,
    detect_requiem_bar,
    WishkeeperGiftTracker,
)
from .tryhard import (
    try_track_px,
    try_track_at,
    try_gap_bright,
    try_fish_line_at,
    tryhard_scan,
)
from .astraeus import detect_astraeus
from .bellona import detect_bellona, BellonaScanner
from .dreambreaker import DreambreakerTracker
from .black_fairy import (
    FairyScanner,
    fairy_cross_at,
    fairy_lw_push,
    fairy_lw_get,
    fairy_lw_clear,
    fairy_lines,
    detect_black_fairy,
)
from .stellarwave import StellarwaveState, detect_stellarwave
from .lullaby import LullabyScanner, detect_lullaby
from .pinion_aria import PinionScanner, detect_pinion
from .duskwire import DuskwireScanner, detect_duskwire

# Declarative table of themed bar+fish detectors handled by GameVision._detect_themed_bar_rod
_THEMED_ROD_SPECS = {
    "Sanguine Spire": (_sanguine_bar_mask, _detect_sanguine_fish, 16),
    "Rainbow Cluster": (_rainbow_bar_mask, _detect_rainbow_fish, 16),
    "Toxinburst": (_toxinburst_bar_mask, _detect_toxinburst_fish, 16),
    "Fabulous Rod": (_fabulous_bar_mask, _detect_fabulous_fish, 16),
    "Evil Pitchfork": (_evil_pitchfork_bar_mask, _detect_evil_pitchfork_fish, 24),
    "Toxic Spire": (_toxic_spire_bar_mask, _detect_toxic_spire_fish, 24),
    "Onirifalx": (_onirifalx_bar_mask, _detect_onirifalx_fish, 24),
    "Verdant Oath": (_verdant_oath_bar_mask, _detect_verdant_oath_fish, 24),
    "Blade of Glorp": (_blade_glorp_bar_mask, _detect_blade_glorp_fish, 24),
    "Halibut Harpoon": (_halibut_harpoon_bar_mask, _detect_halibut_harpoon_fish, 24),
    "Santa's Wishkeeper": (_wishkeeper_bar_mask, _detect_wishkeeper_fish, 24),
}


_UNSET = object()


class GameVision:
    def __init__(self, screen_width=None, screen_height=None):
        if screen_width is not None and screen_height is not None:
            config.update_screen_resolution(screen_width, screen_height)
        self._sct_lock = threading.Lock()
        self._sct_local = threading.local()
        self._sct_gen = 0
        self._sct_instances = []
        self._sct_override = _UNSET
        self.monitor = config.MONITOR_BAR
        self.monitor_ruinous = getattr(config, "MONITOR_BAR_RUINOUS", config.MONITOR_BAR)
        self.monitor_dreambreaker = getattr(config, "MONITOR_BAR_DREAMBREAKER", config.MONITOR_BAR)
        self.monitor_bellona = getattr(config, "MONITOR_BAR_BELLONA", config.MONITOR_BAR)
        self.monitor_stellarwave = getattr(config, "MONITOR_STELLARWAVE", config.MONITOR_BAR)
        self.monitor_lullaby = getattr(config, "MONITOR_LULLABY", config.MONITOR_BAR)
        self.monitor_pinion = getattr(config, "MONITOR_PINION", config.MONITOR_BAR)
        self.monitor_duskwire = getattr(config, "MONITOR_DUSKWIRE", config.MONITOR_BAR)
        self.monitor_halibut = getattr(config, "MONITOR_HALIBUT", config.MONITOR_BAR)
        self.monitor_wishkeeper = getattr(config, "MONITOR_WISHKEEPER", getattr(config, "MONITOR_BAR_STANDARD", config.MONITOR_BAR))
        self.monitor_yarncaster = getattr(config, "MONITOR_YARNCASTER", getattr(config, "MONITOR_BAR_STANDARD", config.MONITOR_BAR))
        self.monitor_requiem = getattr(config, "MONITOR_REQUIEM", getattr(config, "MONITOR_BAR_STANDARD", config.MONITOR_BAR))
        self.monitor_fairy = getattr(config, "MONITOR_FAIRY_REGION", None)
        self.monitor_fairy_combined = getattr(config, "MONITOR_FAIRY_COMBINED", None)
        self.last_fish_x = -1
        self.fairy_fish_age = 0
        self.astraeus_bar_widths = []
        self.last_astraeus_bar_width = -1
        self.tryhard_bar_widths = []
        self.standard_bar_widths = []
        self.dreambreaker_tracker = DreambreakerTracker()
        self.bellona_scanner = BellonaScanner()
        self.stellarwave_state = StellarwaveState()
        self.lullaby_scanner = LullabyScanner()
        self.pinion_scanner = PinionScanner()
        self.duskwire_scanner = DuskwireScanner()
        self.wishkeeper_gift_tracker = WishkeeperGiftTracker()
        self.fairy_scanner = FairyScanner(
            getattr(config, "SCREEN_WIDTH", 1920),
            getattr(config, "SCREEN_HEIGHT", 1080),
            getattr(config, "FAIRY_KEY_MS", 0),
            check_maroon=getattr(config, "FAIRY_CHECK_MAROON", False),
        )
        self.last_fairy_bar_l = None
        self.last_fairy_bar_w = None
        self.last_fairy_bar_age = 0
        self.last_tryhard_bar_l = None
        self.last_tryhard_bar_r = None
        self.last_tryhard_age = 0
        self.tryhard_fish_age = 0
        self.last_std_bar_l = None
        self.last_std_bar_r = None
        self.last_std_bar_age = 0
        self.std_fish_age = 0
        self.astraeus_fish_age = 0
        self.last_astraeus_bar_l = None
        self.last_astraeus_bar_r = None
        self.last_astraeus_bar_age = 0
        self.last_ruinous_bar_l = None
        self.last_ruinous_bar_r = None
        self.last_ruinous_bar_age = 0
        self.ruinous_fish_age = 0
        self.ruinous_active = False
        self._std_band = None
        self._ruinous_band = None
        self._themed_state = {}

    def update_resolution(self, width, height, window_x=0, window_y=0):
        """Update target screen/window resolution and synchronize all monitor regions."""
        res = config.update_screen_resolution(width, height, window_x, window_y)
        self.monitor = config.MONITOR_BAR
        self.monitor_ruinous = getattr(config, "MONITOR_BAR_RUINOUS", config.MONITOR_BAR)
        self.monitor_dreambreaker = getattr(config, "MONITOR_BAR_DREAMBREAKER", config.MONITOR_BAR)
        self.monitor_bellona = getattr(config, "MONITOR_BAR_BELLONA", config.MONITOR_BAR)
        self.monitor_stellarwave = getattr(config, "MONITOR_STELLARWAVE", config.MONITOR_BAR)
        self.monitor_lullaby = getattr(config, "MONITOR_LULLABY", config.MONITOR_BAR)
        self.monitor_pinion = getattr(config, "MONITOR_PINION", config.MONITOR_BAR)
        self.monitor_duskwire = getattr(config, "MONITOR_DUSKWIRE", config.MONITOR_BAR)
        self.monitor_halibut = getattr(config, "MONITOR_HALIBUT", config.MONITOR_BAR)
        self.monitor_wishkeeper = getattr(config, "MONITOR_WISHKEEPER", getattr(config, "MONITOR_BAR_STANDARD", config.MONITOR_BAR))
        self.monitor_yarncaster = getattr(config, "MONITOR_YARNCASTER", getattr(config, "MONITOR_BAR_STANDARD", config.MONITOR_BAR))
        self.monitor_requiem = getattr(config, "MONITOR_REQUIEM", getattr(config, "MONITOR_BAR_STANDARD", config.MONITOR_BAR))
        self.monitor_fairy = getattr(config, "MONITOR_FAIRY_REGION", None)
        self.monitor_fairy_combined = getattr(config, "MONITOR_FAIRY_COMBINED", None)
        if hasattr(self, "wishkeeper_gift_tracker") and self.wishkeeper_gift_tracker:
            self.wishkeeper_gift_tracker.reset()
        if hasattr(self, "fairy_scanner") and self.fairy_scanner:
            self.fairy_scanner.screen_width = width
            self.fairy_scanner.screen_height = height
            self.fairy_scanner.reset()
        if hasattr(self, "stellarwave_state") and self.stellarwave_state:
            self.stellarwave_state.reset()
        if hasattr(self, "lullaby_scanner") and self.lullaby_scanner:
            self.lullaby_scanner.sector_focus = str(getattr(config, "LULLABY_SECTOR_FOCUS", "sides")).strip().lower()
        self.lullaby_scanner.reset()
        if hasattr(self, "pinion_scanner") and self.pinion_scanner:
            self.pinion_scanner.reset()
        if hasattr(self, "duskwire_scanner") and self.duskwire_scanner:
            self.duskwire_scanner.reset()
        return res

    def auto_detect_resolution(self):
        """Detect game window automatically and adjust all capture regions."""
        win = config.auto_detect_resolution(update_config=True)
        if win:
            self.update_resolution(win["width"], win["height"], win.get("x", 0), win.get("y", 0))
        return win

    def reset(self):
        """Reset all per-minigame vision state and width buffers."""
        self.last_fish_x = -1
        self.fairy_fish_age = 0
        self.astraeus_bar_widths.clear()
        self.last_astraeus_bar_width = -1
        self.tryhard_bar_widths.clear()
        self.standard_bar_widths.clear()
        self.dreambreaker_tracker.reset()
        self.bellona_scanner.reset()
        self.fairy_scanner.reset()
        self.stellarwave_state.reset()
        self.lullaby_scanner.sector_focus = str(getattr(config, "LULLABY_SECTOR_FOCUS", "sides")).strip().lower()
        self.lullaby_scanner.reset()
        self.pinion_scanner.reset()
        self.duskwire_scanner.reset()
        self.wishkeeper_gift_tracker.reset()
        fairy_lw_clear()
        self.monitor_ruinous = getattr(config, "MONITOR_BAR_RUINOUS", config.MONITOR_BAR)
        self.monitor_stellarwave = getattr(config, "MONITOR_STELLARWAVE", config.MONITOR_BAR)
        self.monitor_lullaby = getattr(config, "MONITOR_LULLABY", config.MONITOR_BAR)
        self.monitor_pinion = getattr(config, "MONITOR_PINION", config.MONITOR_BAR)
        self.monitor_duskwire = getattr(config, "MONITOR_DUSKWIRE", config.MONITOR_BAR)
        self.monitor_halibut = getattr(config, "MONITOR_HALIBUT", config.MONITOR_BAR)
        self.monitor_dreambreaker = getattr(config, "MONITOR_BAR_DREAMBREAKER", config.MONITOR_BAR)
        self.monitor_bellona = getattr(config, "MONITOR_BAR_BELLONA", config.MONITOR_BAR)
        self.monitor_fairy = getattr(config, "MONITOR_FAIRY_REGION", None)
        self.monitor_fairy_combined = getattr(config, "MONITOR_FAIRY_COMBINED", None)
        self.last_fairy_bar_l = None
        self.last_fairy_bar_w = None
        self.last_fairy_bar_age = 0
        self.last_tryhard_bar_l = None
        self.last_tryhard_bar_r = None
        self.last_tryhard_age = 0
        self.tryhard_fish_age = 0
        self.last_std_bar_l = None
        self.last_std_bar_r = None
        self.last_std_bar_age = 0
        self.std_fish_age = 0
        self.astraeus_fish_age = 0
        self.last_astraeus_bar_l = None
        self.last_astraeus_bar_r = None
        self.last_astraeus_bar_age = 0
        self.last_ruinous_bar_l = None
        self.last_ruinous_bar_r = None
        self.last_ruinous_bar_age = 0
        self.ruinous_fish_age = 0
        self.ruinous_active = False
        self._std_band = None
        self._ruinous_band = None
        self._themed_state.clear()

    @property
    def sct(self):
        override = self._sct_override
        if override is not _UNSET:
            return override
        local = self._sct_local
        gen = self._sct_gen
        inst = getattr(local, "instance", None)
        if inst is not None and getattr(local, "gen", -1) == gen:
            return inst
        inst = getattr(mss, "MSS", mss.mss)()
        with self._sct_lock:
            if self._sct_override is not _UNSET:
                if hasattr(inst, "close"):
                    try:
                        inst.close()
                    except Exception:
                        pass
                return self._sct_override
            local.instance = inst
            local.gen = self._sct_gen
            self._sct_instances.append(inst)
            return inst

    @sct.setter
    def sct(self, value):
        with self._sct_lock:
            self._sct_override = value

    @sct.deleter
    def sct(self):
        with self._sct_lock:
            self._sct_override = _UNSET

    def close(self):
        """Release MSS screen-capture resources cleanly."""
        with self._sct_lock:
            self._sct_gen += 1
            instances = list(self._sct_instances)
            self._sct_instances.clear()
            override = self._sct_override
            self._sct_override = _UNSET
            if hasattr(self._sct_local, "instance"):
                self._sct_local.instance = None
            if hasattr(self._sct_local, "gen"):
                self._sct_local.gen = -1

        if override is not _UNSET and override is not None and override not in instances:
            instances.append(override)

        for inst in instances:
            if inst is not None and hasattr(inst, "close"):
                try:
                    inst.close()
                except Exception:
                    pass

    def _raw_to_rgb(self, raw):
        arr = np.asarray(raw, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return arr.copy()
        return arr

    def grab_frame(self, special_rod=None):
        """Capture the minigame bar strip via MSS."""
        if special_rod is None:
            special_rod = getattr(config, "SPECIAL_ROD", "None")
        canonical = resolve_rod_name(special_rod)
        if canonical == "Bellona's Waraxe":
            mon = getattr(self, "monitor_bellona", getattr(config, "MONITOR_BAR_BELLONA", self.monitor))
        elif canonical == "Ruinous Oath":
            mon = getattr(self, "monitor_ruinous", getattr(config, "MONITOR_BAR_RUINOUS", self.monitor))
        elif canonical == "Dreambreaker":
            mon = self.monitor_dreambreaker
        elif canonical == "Stellarwave Melody":
            mon = getattr(self, "monitor_stellarwave", getattr(config, "MONITOR_STELLARWAVE", self.monitor))
        elif canonical == "Lullaby":
            mon = getattr(self, "monitor_lullaby", getattr(config, "MONITOR_LULLABY", self.monitor))
        elif canonical == "Pinion's Aria":
            mon = getattr(self, "monitor_pinion", getattr(config, "MONITOR_PINION", self.monitor))
        elif canonical == "Duskwire":
            mon = getattr(self, "monitor_duskwire", getattr(config, "MONITOR_DUSKWIRE", self.monitor))
        elif canonical == "Halibut Harpoon":
            mon = getattr(self, "monitor_halibut", getattr(config, "MONITOR_HALIBUT", self.monitor))
        elif canonical == "Santa's Wishkeeper":
            mon = getattr(self, "monitor_wishkeeper", getattr(config, "MONITOR_WISHKEEPER", getattr(config, "MONITOR_BAR_STANDARD", self.monitor)))
        elif canonical == "Nico's Yarncaster":
            mon = getattr(self, "monitor_yarncaster", getattr(config, "MONITOR_YARNCASTER", getattr(config, "MONITOR_BAR_STANDARD", self.monitor)))
        elif canonical == "Requiem":
            mon = getattr(self, "monitor_requiem", getattr(config, "MONITOR_REQUIEM", getattr(config, "MONITOR_BAR_STANDARD", self.monitor)))
        elif canonical != "Black Fairy":
            mon = getattr(config, "MONITOR_BAR_STANDARD", self.monitor)
        else:
            mon = self.monitor
        try:
            raw = self.sct.grab(mon)
        except Exception:
            return None
        return self._raw_to_rgb(raw)

    def grab_fairy_frame(self):
        """Capture Black Fairy overhead knife-needle region."""
        mon = getattr(config, "MONITOR_FAIRY_REGION", self.monitor_fairy)
        if mon is None:
            mon = getattr(config, "get_fairy_monitor", lambda: None)()
        if mon is None:
            return None
        try:
            raw = self.sct.grab(mon)
        except Exception:
            return None
        return self._raw_to_rgb(raw)

    def grab_fairy_combined(self):
        """
        Capture a single combined frame for Black Fairy (needle + bar) and return
        zero-copy slices `(bar_frame, note_frame)`.
        """
        mon_comb = getattr(config, "MONITOR_FAIRY_COMBINED", getattr(self, "monitor_fairy_combined", None))
        mon_fairy = getattr(config, "MONITOR_FAIRY_REGION", self.monitor_fairy)
        mon_bar = self.monitor
        if mon_comb is None or mon_fairy is None:
            return self.grab_frame(special_rod="Black Fairy"), self.grab_fairy_frame()

        try:
            raw = self.sct.grab(mon_comb)
        except Exception:
            return None, None
        comb_rgb = self._raw_to_rgb(raw)
        comb_top = mon_comb["top"]
        comb_h = comb_rgb.shape[0]

        nf_start = max(0, mon_fairy["top"] - comb_top)
        nf_end = min(comb_h, nf_start + mon_fairy["height"])
        bf_start = max(0, mon_bar["top"] - comb_top)
        bf_end = min(comb_h, bf_start + mon_bar["height"])

        note_frame = comb_rgb[nf_start:nf_end]
        bar_frame = comb_rgb[bf_start:bf_end]
        return bar_frame, note_frame

    def detect_black_fairy(self, frame_rgb, note_frame_rgb=None):
        """Detect Black Fairy bar, fish, knife needle, center star, and ability timing."""
        res = detect_black_fairy(
            frame_rgb,
            note_frame_rgb=note_frame_rgb,
            fairy_scanner=self.fairy_scanner,
            key_ms=getattr(config, "FAIRY_KEY_MS", 0),
            prev_fish_x=self.last_fish_x if self.last_fish_x >= 0 else None,
            prev_bar_l=self.last_fairy_bar_l,
            prev_bar_w=self.last_fairy_bar_w,
            prev_bar_age=self.last_fairy_bar_age,
        )

        if res.get("bar_found") and res.get("bar_left", -1) >= 0:
            bw = res.get("bar_right", -1) - res["bar_left"]
            if bw >= 80:
                self.last_fairy_bar_l = res["bar_left"]
                self.last_fairy_bar_w = bw
            if res.get("has_cross", True):
                self.last_fairy_bar_age = 0
            else:
                self.last_fairy_bar_age += 1
                if self.last_fairy_bar_age > 12:
                    self.last_fairy_bar_l = None
                    self.last_fairy_bar_w = None
        else:
            self.last_fairy_bar_age += 1
            if self.last_fairy_bar_age > 12:
                self.last_fairy_bar_l = None
                self.last_fairy_bar_w = None
            elif self.last_fairy_bar_l is not None and (res.get("fairy_active") or self.last_fairy_bar_age <= 5):
                res["active"] = True
                res["bar_found"] = True
                res["bar_left"] = self.last_fairy_bar_l
                bw = self.last_fairy_bar_w if (self.last_fairy_bar_w and self.last_fairy_bar_w >= 80) else int(round(372.0 * (res.get("frame_width", 762) / 762.0)))
                res["bar_right"] = min(res.get("frame_width", 762) - 1, self.last_fairy_bar_l + bw)
                res["bar_center"] = (res["bar_left"] + res["bar_right"]) // 2

        if res.get("active") and res.get("fish_found") and res.get("fish_x", -1) >= 0:
            self.last_fish_x = res["fish_x"]
            self.fairy_fish_age = 0
        elif res.get("active"):
            self.fairy_fish_age += 1
            if self.fairy_fish_age <= 12 and self.last_fish_x >= 0:
                res["fish_found"] = True
                res["fish_x"] = self.last_fish_x
                res["target_x"] = self.last_fish_x
            elif self.fairy_fish_age > 12:
                self.last_fish_x = -1
        else:
            self.last_fish_x = -1
            self.fairy_fish_age = 0

        return res

    def detect_tryhard(self, frame_rgb):
        """Detect Tryhard Rod precision red bar and overhead fish marker."""
        h, w, _ = frame_rgb.shape
        bar_top_extra = getattr(config, "BAR_TOP_EXTRA", 18)
        config_bar_h = getattr(config, "BAR_HEIGHT", 28)

        if h >= config_bar_h + bar_top_extra - 2:
            bar_offset_y = bar_top_extra
            bar_height = config_bar_h if h > config_bar_h + bar_top_extra + 6 else (h - bar_top_extra)
        else:
            bar_offset_y = 0
            bar_height = h

        extra_bar = parse_color_list(getattr(config, "TRYHARD_BAR_COLORS", ""))
        extra_bar_tol = getattr(config, "TRYHARD_BAR_TOLERANCE", 20)
        extra_fish = parse_color_list(getattr(config, "TRYHARD_FISH_COLORS", ""))
        extra_fish_tol = getattr(config, "TRYHARD_FISH_TOLERANCE", 14)
        extra_track = parse_color_list(getattr(config, "TRYHARD_TRACK_COLORS", ""))
        extra_track_tol = getattr(config, "TRYHARD_TRACK_TOLERANCE", 20)
        win_h = getattr(config, "SCREEN_HEIGHT", 1080)

        found, bar_l, bar_r, bar_c, fish_x = tryhard_scan(
            frame_rgb,
            last_fish_x=self.last_fish_x,
            bar_offset_y=bar_offset_y,
            bar_height=bar_height,
            window_height=win_h,
            extra_bar_colors=extra_bar,
            extra_bar_tol=extra_bar_tol,
            extra_fish_colors=extra_fish,
            extra_fish_tol=extra_fish_tol,
            extra_track_colors=extra_track,
            extra_track_tol=extra_track_tol,
        )

        used_cand_y = False
        if not found and h > config_bar_h + bar_top_extra + 6:
            min_tall_rows = max(12, config_bar_h // 2)
            for cand_y in (bar_top_extra + 14, bar_top_extra + 26, bar_top_extra + 38):
                cand_h = min(config_bar_h, h - cand_y)
                if cand_h < 14:
                    continue
                band = frame_rgb[cand_y:cand_y + cand_h]
                tall_red = int(np.sum(
                    np.max((band[:, :, 0].astype(np.int16) >= 85) & (band[:, :, 1].astype(np.int16) <= 45), axis=1)
                ))
                if tall_red < min_tall_rows:
                    continue
                f2, l2, r2, c2, fx2 = tryhard_scan(
                    frame_rgb,
                    last_fish_x=self.last_fish_x,
                    bar_offset_y=cand_y,
                    bar_height=cand_h,
                    window_height=win_h,
                    extra_bar_colors=extra_bar,
                    extra_bar_tol=extra_bar_tol,
                    extra_fish_colors=extra_fish,
                    extra_fish_tol=extra_fish_tol,
                    extra_track_colors=extra_track,
                    extra_track_tol=extra_track_tol,
                )
                if f2:
                    found, bar_l, bar_r, bar_c, fish_x = f2, l2, r2, c2, fx2
                    used_cand_y = True
                    break

        if found and bar_l >= 0 and bar_r > bar_l:
            raw_w = bar_r - bar_l + 1
            min_seed_w = 38 if used_cand_y else 10
            if self.tryhard_bar_widths:
                med_w = int(round(float(np.median(self.tryhard_bar_widths))))
                if raw_w < med_w * 0.85:
                    c = (bar_l + bar_r) // 2
                    bar_l = max(0, c - med_w // 2)
                    bar_r = min(w - 1, bar_l + med_w)
                    bar_c = (bar_l + bar_r) // 2
                else:
                    self.tryhard_bar_widths.append(raw_w)
                    if len(self.tryhard_bar_widths) > 10:
                        self.tryhard_bar_widths.pop(0)
            else:
                if raw_w >= min_seed_w:
                    self.tryhard_bar_widths.append(raw_w)

            self.last_tryhard_bar_l = bar_l
            self.last_tryhard_bar_r = bar_r
            self.last_tryhard_age = 0
        else:
            self.last_tryhard_age += 1
            if self.last_tryhard_bar_l is not None and self.last_tryhard_age <= 5:
                bar_l = self.last_tryhard_bar_l
                bar_r = self.last_tryhard_bar_r
                bar_c = (bar_l + bar_r) // 2
                found = True
            else:
                self.last_tryhard_bar_l = None
                self.last_tryhard_bar_r = None
                self.last_tryhard_age = 0

        if found:
            if fish_x >= 0:
                self.last_fish_x = fish_x
                self.tryhard_fish_age = 0
            else:
                self.tryhard_fish_age += 1
                if self.tryhard_fish_age <= 5 and self.last_fish_x >= 0:
                    fish_x = self.last_fish_x
                else:
                    self.last_fish_x = -1
        else:
            self.last_fish_x = -1
            self.tryhard_fish_age = 0
            fish_x = -1

        return {
            "active": bool(found),
            "bar_found": bool(found),
            "bar_center": bar_c,
            "bar_left": bar_l,
            "bar_right": bar_r,
            "fish_found": bool(fish_x >= 0),
            "fish_x": fish_x,
            "frame_width": w,
            "special_rod": "Tryhard Rod",
        }

    def detect_astraeus(self, frame_rgb):
        """Detect Astraeus Serenade gold-purple gradient bar and sepia/star fish."""
        res = detect_astraeus(
            frame_rgb,
            bar_offset_y=getattr(config, "BAR_TOP_EXTRA", 18),
            bar_height=getattr(config, "BAR_HEIGHT", 28),
            left_colors=parse_color_list(getattr(config, "ASTRAEUS_BAR_LEFT_COLORS", "0xD8C55B, 0xCCC19A")),
            right_colors=parse_color_list(getattr(config, "ASTRAEUS_BAR_RIGHT_COLORS", "0x9E59FF, 0x845AC0")),
            bar_tol=getattr(config, "ASTRAEUS_BAR_TOLERANCE", 10),
            fish_colors=parse_color_list(getattr(config, "ASTRAEUS_FISH_COLORS", "0x98816E, 0x8C7A7E, 0x434B5B")),
            fish_tol=getattr(config, "ASTRAEUS_FISH_TOLERANCE", 20),
            arrow_colors=[getattr(config, "ASTRAEUS_ARROW_COLOR", (132, 133, 135))],
            arrow_tol=getattr(config, "ASTRAEUS_ARROW_TOLERANCE", 15),
            last_fish_x=self.last_fish_x,
            bar_width_history=self.astraeus_bar_widths,
        )

        if not res["active"]:
            self.last_fish_x = -1
            self.astraeus_fish_age = 0
            self.last_astraeus_bar_l = None
            self.last_astraeus_bar_r = None
            self.last_astraeus_bar_age = 0
            return res

        fw = res.get("frame_width", 762)
        if res["bar_found"] and res["bar_left"] >= 0 and res["bar_right"] > res["bar_left"]:
            bw = res["bar_right"] - res["bar_left"]
            if self.astraeus_bar_widths:
                med_w = int(round(float(np.median(self.astraeus_bar_widths))))
                if bw < med_w * 0.85:
                    c_x = (res["bar_left"] + res["bar_right"]) // 2
                    res["bar_left"] = max(0, c_x - med_w // 2)
                    res["bar_right"] = min(max(0, fw - 1), res["bar_left"] + med_w)
                    res["bar_center"] = (res["bar_left"] + res["bar_right"]) // 2
                else:
                    self.last_astraeus_bar_width = bw
                    self.astraeus_bar_widths.append(bw)
                    if len(self.astraeus_bar_widths) > 5:
                        self.astraeus_bar_widths.pop(0)
            else:
                self.last_astraeus_bar_width = bw
                self.astraeus_bar_widths.append(bw)

            self.last_astraeus_bar_l = res["bar_left"]
            self.last_astraeus_bar_r = res["bar_right"]
            self.last_astraeus_bar_age = 0
        else:
            self.last_astraeus_bar_age += 1
            if self.last_astraeus_bar_l is not None and self.last_astraeus_bar_age <= 5:
                res["bar_found"] = True
                res["bar_left"] = self.last_astraeus_bar_l
                res["bar_right"] = self.last_astraeus_bar_r
                res["bar_center"] = (res["bar_left"] + res["bar_right"]) // 2
            else:
                self.last_astraeus_bar_l = None
                self.last_astraeus_bar_r = None

        if res["fish_found"] and res["fish_x"] >= 0:
            self.last_fish_x = res["fish_x"]
            self.astraeus_fish_age = 0
        else:
            self.astraeus_fish_age += 1
            if self.astraeus_fish_age <= 5 and self.last_fish_x >= 0:
                res["fish_found"] = True
                res["fish_x"] = self.last_fish_x
            elif self.astraeus_fish_age > 5:
                self.last_fish_x = -1

        return res

    def detect_bellona(self, frame_rgb):
        """Detect Bellona's Waraxe dual-bar and dual-fish positions."""
        return self.bellona_scanner.scan(frame_rgb)

    def detect_ruinous(self, frame_rgb):
        """Detect Ruinous Oath shrinking white/pink/crimson bar and fish line."""
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
            return {
                "bar_center": -1, "bar_found": False, "fish_x": -1, "fish_found": False,
                "active": False, "frame_width": 0, "bar_left": -1, "bar_right": -1,
                "ruinous_active": False, "special_rod": "Ruinous Oath",
            }

        h, w = frame_rgb.shape[:2]
        bar_top_extra = getattr(config, "BAR_TOP_EXTRA", 18)
        config_bar_h = getattr(config, "BAR_HEIGHT", 28)

        def _has_ruinous_track(bf_sub):
            if bf_sub is None or bf_sub.size == 0:
                return False
            sr = bf_sub[:, :, 0].astype(np.int16)
            sg = bf_sub[:, :, 1].astype(np.int16)
            sb = bf_sub[:, :, 2].astype(np.int16)
            # Require neutral/cool dark track so warm brown cave mud [65,51,49] / [74,59,54] never passes
            dk = (sr < 64) & (sg < 64) & (sb < 72) & ((sr - sb) <= 8)
            dark_w = np.sum(dk, axis=1)
            mask_s, _, _ = _ruinous_bar_mask(bf_sub)
            mask_w = np.sum(mask_s, axis=1)
            min_dark_px = max(80, int(w * 0.14))
            wide_bar_px = max(180, int(w * 0.45))
            min_edge_dark = max(40, int(w * 0.08))
            good_rows = (dark_w >= min_dark_px) | ((mask_w >= wide_bar_px) & (dark_w >= min_edge_dark))
            min_dark_rows = max(4, min(8, bf_sub.shape[0] // 4))
            return int(np.sum(good_rows)) >= min_dark_rows

        if h > config_bar_h + bar_top_extra + 10:
            scan_limit = min((h - bar_top_extra), config_bar_h + max(14, int(round(config_bar_h * 0.6))))
            sub_std = frame_rgb[bar_top_extra:bar_top_extra + scan_limit]
            if self._ruinous_band is not None and self.last_ruinous_bar_l is not None:
                b_s, b_e = self._ruinous_band
                bar_frame = sub_std[b_s:min(sub_std.shape[0], b_e + 1)]
            else:
                mask_all, _, _ = _ruinous_bar_mask(sub_std)
                sr_s = sub_std[:, :, 0].astype(np.int16)
                sg_s = sub_std[:, :, 1].astype(np.int16)
                sb_s = sub_std[:, :, 2].astype(np.int16)
                dark_s = np.sum((sr_s < 64) & (sg_s < 64) & (sb_s < 72) & ((sr_s - sb_s) <= 8), axis=1)
                row_w = np.sum(mask_all, axis=1)
                min_dark_px = max(80, int(w * 0.14))
                wide_bar_px = max(180, int(w * 0.45))
                min_edge_dark = max(40, int(w * 0.08))
                row_ok = (row_w >= 4) & (
                    (dark_s >= min_dark_px) | ((row_w >= wide_bar_px) & (dark_s >= min_edge_dark))
                )
                row_runs = find_row_runs(row_ok, gap=2)
                if row_runs:
                    best_band = max(row_runs, key=lambda r: int(np.sum(row_w[r[0]:r[1] + 1])))
                    b_s, b_e = best_band
                    if (b_e - b_s + 1) < 12:
                        b_s = max(0, b_s - 2)
                        b_e = min(sub_std.shape[0] - 1, b_s + config_bar_h - 1)
                    self._ruinous_band = (b_s, b_e)
                    bar_frame = sub_std[b_s:b_e + 1]
                else:
                    self._ruinous_band = None
                    bar_frame = sub_std[:config_bar_h]
        elif h >= config_bar_h + bar_top_extra - 2:
            bar_frame = frame_rgb[bar_top_extra:bar_top_extra + config_bar_h]
        else:
            bar_frame = frame_rgb

        min_bw = getattr(config, "RUINOUS_MIN_BAR_WIDTH", 8)
        if _has_ruinous_track(bar_frame):
            best_run, passive_red = _detect_ruinous_bar(
                bar_frame, w, last_bar_l=self.last_ruinous_bar_l, last_bar_r=self.last_ruinous_bar_r, min_bar_w=min_bw
            )
        else:
            best_run, passive_red = None, False

        bar_found, bar_left, bar_right, bar_center = False, -1, -1, -1
        if best_run is not None:
            bar_left, bar_right = best_run
            bar_center = (bar_left + bar_right) // 2
            bar_found = True
            self.last_ruinous_bar_l = bar_left
            self.last_ruinous_bar_r = bar_right
            self.last_ruinous_bar_age = 0
            self.ruinous_active = bool(passive_red)
        else:
            self.last_ruinous_bar_age += 1
            if self.last_ruinous_bar_l is not None and self.last_ruinous_bar_age <= 5:
                bar_left = self.last_ruinous_bar_l
                bar_right = self.last_ruinous_bar_r
                bar_center = (bar_left + bar_right) // 2
                bar_found = True
            else:
                self.last_ruinous_bar_l = None
                self.last_ruinous_bar_r = None
                self.last_ruinous_bar_age = 0
                self.ruinous_active = False
                self._ruinous_band = None

        fish_found, fish_x = False, -1
        if bar_found:
            max_fish_jump = max(120, int(round(w * 0.16)))
            fish_found, fish_x = _detect_standard_fish(
                bar_frame, w, last_fish_x=self.last_fish_x, allow_arrow_fallback=False
            )
            if not fish_found or (self.last_fish_x >= 0 and abs(fish_x - self.last_fish_x) > max_fish_jump):
                scan_ruin = frame_rgb[:min(h, bar_top_extra + config_bar_h + 12)] if h > config_bar_h + bar_top_extra + 14 else frame_rgb
                full_ff, full_fx = _detect_standard_fish(
                    scan_ruin, w, last_fish_x=self.last_fish_x, allow_arrow_fallback=False, require_contrast=True
                )
                if full_ff and (self.last_fish_x < 0 or abs(full_fx - self.last_fish_x) <= max_fish_jump):
                    fish_found, fish_x = full_ff, full_fx

            if fish_found and self.last_fish_x >= 0 and abs(fish_x - self.last_fish_x) > max_fish_jump and self.ruinous_fish_age < 12:
                fish_found, fish_x = False, -1

            if fish_found and fish_x >= 0:
                self.last_fish_x = fish_x
                self.ruinous_fish_age = 0
            else:
                self.ruinous_fish_age += 1
                if self.ruinous_fish_age <= 12 and self.last_fish_x >= 0:
                    fish_x = self.last_fish_x
                    fish_found = True
                elif self.ruinous_fish_age > 12:
                    self.last_fish_x = -1
        else:
            self.last_fish_x = -1
            self.ruinous_fish_age = 0

        return {
            "active": bar_found,
            "bar_found": bar_found,
            "bar_center": bar_center,
            "bar_left": bar_left,
            "bar_right": bar_right,
            "fish_found": fish_found,
            "fish_x": fish_x,
            "frame_width": w,
            "ruinous_active": self.ruinous_active if bar_found else False,
            "special_rod": "Ruinous Oath",
        }

    def _detect_themed_bar_rod(self, frame_rgb, special_rod, mask_fn, fish_fn, min_bar_w=16):
        """Unified detection pipeline for themed special rods."""
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
            return {
                "bar_center": -1, "bar_found": False, "fish_x": -1, "fish_found": False,
                "active": False, "frame_width": 0, "bar_left": -1, "bar_right": -1,
                "special_rod": special_rod,
            }

        st = self._themed_state.setdefault(special_rod, {
            "widths": [], "bar_l": None, "bar_r": None, "bar_age": 0,
            "fish_x": -1, "fish_age": 0, "band": None,
            "excl_x": -1, "excl_age": 0, "excl_t": 0.0,
        })
        h, w = frame_rgb.shape[:2]
        bar_top_extra = getattr(config, "BAR_TOP_EXTRA", 18)
        config_bar_h = getattr(config, "BAR_HEIGHT", 28)
        is_ext_crop = h > config_bar_h + bar_top_extra + 10
        sub_y0 = bar_top_extra if is_ext_crop else 0
        sub_src = frame_rgb[sub_y0:]
        used_cached = False
        band_top_abs = bar_top_extra

        rod_l = str(special_rod or "").lower()
        is_fab = "fabulous" in rod_l
        is_evil = "pitchfork" in rod_l or "evil" in rod_l
        is_oni = "oniri" in rod_l
        is_verdant = "verdant" in rod_l
        is_glorp = "glorp" in rod_l or "blade" in rod_l
        is_halibut = "halibut" in rod_l or "harpoon" in rod_l
        is_wishkeeper = "wishkeeper" in rod_l or "santa" in rod_l
        is_rainbow = "rainbow" in rod_l or "cluster" in rod_l
        scene_bright = is_ext_crop and bool(np.percentile(sub_src[::4, ::8], 80) >= 115) if (is_fab or is_oni or is_rainbow) and sub_src.size > 0 else False
        min_dark = (
            max(90, int(w * 0.12)) if is_oni
            else (max(120, int(w * 0.16)) if (is_rainbow and scene_bright) else max(180, int(w * 0.28)))
        ) if is_ext_crop else 0
        max_bar_frac = 0.88

        def _track_mask(bf_sub):
            sr = bf_sub[:, :, 0].astype(np.int16)
            sg = bf_sub[:, :, 1].astype(np.int16)
            sb = bf_sub[:, :, 2].astype(np.int16)
            dk = (sr < 65) & (sg < 65) & (sb < 75)
            if is_fab:
                dk = (
                    dk
                    | ((sr < 78) & (sg < 78) & (sb < 80))
                    | ((sr < 138) & (sg < 120) & (sb < 138) & (sb >= sr - 12) & ((sr - sg) >= 8) & ((sb - sg) >= 5))
                    | ((sr < 115) & (sg < 96) & (sb < 112) & (sb >= sr - 20) & ((sr - sg) >= 8))
                )
                if scene_bright:
                    mx_f = np.maximum(np.maximum(sr, sg), sb)
                    mn_f = np.minimum(np.minimum(sr, sg), sb)
                    dk = dk | ((sr < 96) & (sg < 92) & (sb < 96) & (sg <= sr + 4) & ((mx_f - mn_f) <= 20)) | (
                        (sr < 158) & (sg < 142) & (sb < 158) & (sb >= sr - 12) & ((sr - sg) >= 8) & ((sb - sg) >= 5)
                    )
            elif is_evil:
                dk = dk | ((sr >= 45) & (sr <= 112) & (sg <= 68) & (sb <= 74) & ((sr - sg) >= 18) & (np.abs(sg - sb) <= 15))
            elif is_oni:
                dk = dk | ((sr < 84) & (sg < 84) & (sb < 88))
                if scene_bright:
                    mx_o = np.maximum(np.maximum(sr, sg), sb)
                    mn_o = np.minimum(np.minimum(sr, sg), sb)
                    dk = dk | ((sr < 118) & (sg < 118) & (sb < 126) & ((mx_o - mn_o) <= 28))
            elif is_verdant:
                dk = dk | ((sr <= 88) & (sg <= 94) & (sb <= 56)) | ((sr <= 148) & (sg <= 96) & (sb <= 68) & ((sr - sb) >= 40))
            elif is_glorp:
                dk = dk | ((sr < 76) & (sg < 76) & (sb < 78))
            elif is_rainbow:
                dk = dk | ((sr < 76) & (sg < 76) & (sb < 80))
                if scene_bright:
                    mx_r = np.maximum(np.maximum(sr, sg), sb)
                    mn_r = np.minimum(np.minimum(sr, sg), sb)
                    dk = dk | ((sr < 92) & (sg < 92) & (sb < 96) & ((mx_r - mn_r) <= 18))
            elif is_halibut:
                dk = dk | (
                    (sr >= 18) & (sr <= 120) & (sg >= 16) & (sg <= 112) & (sb >= 82) & (sb <= 215)
                    & ((sb - sr) >= 38) & ((sb - sg) >= 42)
                )
            return dk

        def _scan_band():
            m_src = mask_fn(sub_src)
            row_w = np.sum(m_src, axis=1)
            dark_w = np.sum(_track_mask(sub_src), axis=1)
            min_row_w = max(24, int(w * 0.055)) if is_ext_crop else max(10, int(w * 0.04))
            row_cond = (row_w >= min_row_w) & (dark_w >= min_dark)
            rr = find_row_runs(row_cond, gap=1)
            if rr:
                min_band_h = (max(19, int(round(config_bar_h * 0.68))) if is_fab else max(14, config_bar_h // 2)) if is_ext_crop else max(4, min(7, sub_src.shape[0] // 5))
                filtered = [
                    r for r in rr
                    if (r[1] - r[0] + 1) >= min_band_h and not ((r[1] - r[0] + 1) <= 7 and r[0] >= sub_src.shape[0] - 10)
                ]
                if filtered:
                    rr = filtered
                elif is_ext_crop:
                    rr = []
            if rr:
                row_score = row_w + dark_w * 0.5
                bs, be = max(rr, key=lambda r: float(np.sum(row_score[r[0]:r[1] + 1])))
                max_bh = config_bar_h + 8
                if (be - bs + 1) > max_bh:
                    win_h = config_bar_h + 4
                    best_ws = max(range(bs, be - win_h + 2), key=lambda ws: float(np.sum(row_score[ws:ws + win_h])))
                    bs, be = best_ws, min(sub_src.shape[0] - 1, best_ws + win_h - 1)
                st["band"] = (bs, be)
                return sub_src[bs:be + 1], sub_y0 + bs
            st["band"] = None
            fb_end = min(sub_src.shape[0], config_bar_h) if is_ext_crop else sub_src.shape[0]
            return sub_src[:fb_end], sub_y0

        if st["band"] is not None and st["bar_l"] is not None and (is_ext_crop or h < bar_top_extra + config_bar_h - 2):
            bs, be = st["band"]
            bar_frame = sub_src[bs:min(sub_src.shape[0], be + 1)]
            band_top_abs = sub_y0 + bs
            used_cached = True
        elif is_ext_crop or h < bar_top_extra + config_bar_h - 2:
            bar_frame, band_top_abs = _scan_band()
        else:
            bar_frame = frame_rgb[bar_top_extra:bar_top_extra + config_bar_h]
            band_top_abs = bar_top_extra

        med_w = int(round(float(np.median(st["widths"])))) if st["widths"] else 0

        def _eval(bf):
            if bf is None or bf.shape[0] == 0:
                return None, False
            if is_ext_crop:
                dark_px = _track_mask(bf)
                track_rows = np.sum(dark_px, axis=1) >= min_dark
                n_tr = int(np.sum(track_rows))
                min_tr = max(10, min(14, bf.shape[0] // 2)) if is_fab else max(6, min(10, bf.shape[0] // 2))
                if n_tr < min_tr:
                    return None, True
                bf_use = bf[track_rows]
                mdr = max(4, bf_use.shape[0] // 2)
                has_dt = int(np.sum(np.sum(dark_px[track_rows], axis=0) >= mdr)) >= min_dark
                if not has_dt:
                    return None, True
                drifted = n_tr < max(8, int(bf.shape[0] * 0.75))
            else:
                bf_use = bf
                drifted = False
            # For Santa's Wishkeeper, scan lower ~60% of the bar band so the wide white sack mouth
            # stretching over the top edge during gift launch never corrupts red bar edge detection.
            bf_bar = bf_use[int(bf_use.shape[0] * 0.42):] if (is_wishkeeper and bf_use.shape[0] >= 14) else bf_use
            run, _ = _detect_masked_bar_run(bf_bar, w, mask_fn, med_w=med_w, last_bar_l=st["bar_l"], last_bar_r=st["bar_r"], min_bar_w=min_bar_w, max_bar_frac=max_bar_frac)
            return run, drifted

        best_run, band_drifted = _eval(bar_frame)
        if used_cached and (best_run is None or band_drifted) and (is_ext_crop or h < bar_top_extra + config_bar_h - 2):
            new_bf, new_top = _scan_band()
            new_run, _ = _eval(new_bf)
            if new_run is not None:
                bar_frame, band_top_abs, best_run = new_bf, new_top, new_run

        bar_found, bar_left, bar_right, bar_center = False, -1, -1, -1
        if best_run is not None:
            raw_w = best_run[1] - best_run[0] + 1
            cold_frag = is_ext_crop and st["bar_l"] is None and raw_w < max(85, int(w * 0.11))
            min_occl_w = max(16, int(med_w * 0.25)) if (is_ext_crop and med_w >= min_bar_w) else 8
            occl_ratio = 0.88 if is_halibut else 0.72
            if (not is_glorp) and (not is_wishkeeper) and (not cold_frag) and med_w >= min_bar_w and raw_w < med_w * occl_ratio and raw_w >= min_occl_w:
                if is_halibut and st["bar_l"] is not None and st["bar_r"] is not None:
                    dl = abs(best_run[0] - st["bar_l"])
                    dr = abs(best_run[1] - st["bar_r"])
                    if best_run[0] <= 4 or dl < dr:
                        bar_left = best_run[0]
                        bar_right = min(w - 1, bar_left + med_w - 1)
                    elif best_run[1] >= w - 5 or dr < dl:
                        bar_right = best_run[1]
                        bar_left = max(0, bar_right - med_w + 1)
                    else:
                        cx = (best_run[0] + best_run[1]) // 2
                        bar_left = max(0, cx - med_w // 2)
                        bar_right = min(w - 1, bar_left + med_w - 1)
                else:
                    cx = (best_run[0] + best_run[1]) // 2
                    bar_left = max(0, cx - med_w // 2)
                    bar_right = min(w - 1, bar_left + med_w - 1)
                bar_center = (bar_left + bar_right) // 2
                bar_found = True
            elif not cold_frag and raw_w >= min_bar_w:
                # For Santa's Wishkeeper, ignore sudden 1-2 frame >28% width drops caused by
                # a diagonal white slash bisecting the red bar, while still tracking gradual squeezing.
                prev_wk_w = (st["bar_r"] - st["bar_l"] + 1) if (is_wishkeeper and st["bar_l"] is not None and st["bar_r"] is not None) else 0
                if is_wishkeeper and prev_wk_w >= 80 and raw_w < prev_wk_w * 0.72 and st.get("wk_slash_hold", 0) < 2:
                    st["wk_slash_hold"] = st.get("wk_slash_hold", 0) + 1
                    bar_left, bar_right = st["bar_l"], st["bar_r"]
                    bar_center = (bar_left + bar_right) // 2
                    bar_found = True
                else:
                    if is_wishkeeper:
                        st["wk_slash_hold"] = 0
                    bar_left, bar_right = best_run[0], best_run[1]
                    if not (len(st["widths"]) >= 4 and med_w >= min_bar_w and raw_w > med_w * 1.25):
                        st["widths"].append(raw_w)
                        if len(st["widths"]) > 10:
                            st["widths"].pop(0)
                    bar_center = (bar_left + bar_right) // 2
                    bar_found = True

        if bar_found:
            st["bar_l"], st["bar_r"], st["bar_age"] = bar_left, bar_right, 0
        else:
            st["bar_age"] += 1
            if st["bar_l"] is not None and st["bar_age"] <= 5:
                bar_left, bar_right = st["bar_l"], st["bar_r"]
                bar_center = (bar_left + bar_right) // 2
                bar_found = True
            else:
                st["bar_l"], st["bar_r"], st["bar_age"], st["band"] = None, None, 0, None

        fish_found, fish_x = False, -1
        if bar_found:
            max_fish_jump = max(120, int(round(w * 0.16)))
            fish_bf = bar_frame[:max(config_bar_h, bar_frame.shape[0] - 4)] if bar_frame.shape[0] >= config_bar_h + 4 else bar_frame
            fish_found, fish_x = fish_fn(fish_bf, frame_rgb, w, bar_left, bar_right, st["fish_x"], band_top_abs)
            if fish_found and st["fish_x"] >= 0 and abs(fish_x - st["fish_x"]) > max_fish_jump and st["fish_age"] < 5:
                fish_found, fish_x = False, -1
            if fish_found and fish_x >= 0:
                st["fish_x"], st["fish_age"] = fish_x, 0
            else:
                st["fish_age"] += 1
                if st["fish_age"] <= 5 and st["fish_x"] >= 0:
                    fish_found, fish_x = True, st["fish_x"]
                elif st["fish_age"] > 5:
                    st["fish_x"] = -1
        else:
            st["fish_x"], st["fish_age"] = -1, 0

        extra_fields = {}
        if is_halibut and bar_found and fish_found and fish_x >= 0:
            now_t = time.monotonic()
            excl_x = _detect_halibut_exclamation(
                frame_rgb, band_top_abs, w, h, fish_x=fish_x, last_excl_x=st.get("excl_x", -1)
            )
            if excl_x >= 0:
                st["excl_x"] = excl_x
                st["excl_age"] = 0
                st["excl_t"] = now_t
            else:
                st["excl_age"] = st.get("excl_age", 0) + 1
                if st.get("excl_x", -1) >= 0 and st["excl_age"] <= 14 and (now_t - st.get("excl_t", 0.0)) <= 0.12:
                    excl_x = st["excl_x"]
                else:
                    st["excl_x"] = -1

            if excl_x >= 0:
                bw_eff = med_w if med_w >= min_bar_w else max(24, bar_right - bar_left + 1)
                span = abs(excl_x - fish_x)
                max_span = int(round(float(bw_eff) * 0.88))
                deadband_x = max(12, int(round(float(bw_eff) * 0.045)))
                if span <= max_span:
                    # Center midpoint between fish & '!' when span fits, else clamp shift to keep fish inside bar
                    max_shift = 0.38 * float(bw_eff)
                    offset = max(-max_shift, min(max_shift, 0.5 * float(excl_x - fish_x)))
                    target_x = int(round(max(0.0, min(float(w - 1), float(fish_x) + offset))))
                    is_note_active = span > deadband_x
                else:
                    # Physically unreachable within bar width: keep fish centered safely rather than hugging edge
                    target_x = int(fish_x)
                    is_note_active = False
                extra_fields = {
                    "note_x": int(excl_x),
                    "target_x": target_x,
                    "is_note": bool(is_note_active),
                }
        elif is_halibut:
            st["excl_x"] = -1
            st["excl_age"] = 0

        res = {
            "active": bar_found, "bar_found": bar_found,
            "bar_center": bar_center, "bar_left": bar_left, "bar_right": bar_right,
            "fish_found": fish_found, "fish_x": fish_x, "frame_width": w,
            "special_rod": special_rod,
        }
        if extra_fields:
            res.update(extra_fields)
        return res

    def detect_sanguine(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Sanguine Spire", *_THEMED_ROD_SPECS["Sanguine Spire"])

    def detect_rainbow(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Rainbow Cluster", *_THEMED_ROD_SPECS["Rainbow Cluster"])

    def detect_toxinburst(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Toxinburst", *_THEMED_ROD_SPECS["Toxinburst"])

    def detect_fabulous(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Fabulous Rod", *_THEMED_ROD_SPECS["Fabulous Rod"])

    def detect_evil_pitchfork(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Evil Pitchfork", *_THEMED_ROD_SPECS["Evil Pitchfork"])

    def detect_toxic_spire(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Toxic Spire", *_THEMED_ROD_SPECS["Toxic Spire"])

    def detect_onirifalx(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Onirifalx", *_THEMED_ROD_SPECS["Onirifalx"])

    def detect_verdant_oath(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Verdant Oath", *_THEMED_ROD_SPECS["Verdant Oath"])

    def detect_blade_glorp(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Blade of Glorp", *_THEMED_ROD_SPECS["Blade of Glorp"])

    def detect_halibut_harpoon(self, frame_rgb):
        return self._detect_themed_bar_rod(frame_rgb, "Halibut Harpoon", *_THEMED_ROD_SPECS["Halibut Harpoon"])

    def detect_wishkeeper(self, frame_rgb, now=None):
        """
        Detect Santa's Wishkeeper red bar & slate fish needle from the lower bar region,
        plus real airborne/falling presents from the upper sky region (when tall MONITOR_WISHKEEPER
        capture is supplied).
        """
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
            return self._detect_themed_bar_rod(frame_rgb, "Santa's Wishkeeper", *_THEMED_ROD_SPECS["Santa's Wishkeeper"])

        h, w = frame_rgb.shape[:2]
        bar_top_extra = getattr(config, "BAR_TOP_EXTRA", 18)
        std_h = getattr(config, "MONITOR_BAR_STANDARD", {}).get(
            "height", getattr(config, "BAR_HEIGHT", 28) + bar_top_extra + getattr(config, "STANDARD_BAR_BOTTOM_EXTRA", 44)
        )
        # Tall MONITOR_WISHKEEPER capture: split upper sky (strictly above resting sack/gifts) & lower bar strip
        if h > std_h + 60:
            bar_y0 = max(0, h - std_h)
            bar_crop = frame_rgb[bar_y0:]
            scale = max(0.5, float(w) / 762.0)
            sky_gap = int(round(56.0 * scale))  # Exclude resting gifts sitting right above Santa's sack
            sky_y1 = max(24, bar_y0 + bar_top_extra - sky_gap)
            sky_crop = frame_rgb[:sky_y1]
            gift_info = self.wishkeeper_gift_tracker.update(sky_crop, now=now, full_w=w)
        else:
            bar_crop = frame_rgb
            gift_info = {"gifts_up": [], "gifts_down": [], "gift_airborne": False, "gift_drop_x": -1}

        res = self._detect_themed_bar_rod(bar_crop, "Santa's Wishkeeper", *_THEMED_ROD_SPECS["Santa's Wishkeeper"])
        res.update(gift_info)
        return res

    def _detect_band_bar_rod(self, frame_rgb, special_rod, bar_fn, fish_fn):
        """Shared detector for standalone full-band themed rods with 5-frame bar/fish coasting."""
        st = self._themed_state.setdefault(special_rod, {
            "bar_l": None, "bar_r": None, "bar_age": 0,
            "fish_x": -1, "fish_age": 0, "widths": [], "band": None,
        })
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
            return {
                "active": False, "bar_found": False,
                "bar_center": -1, "bar_left": -1, "bar_right": -1,
                "fish_found": False, "fish_x": -1, "frame_width": 762,
                "special_rod": special_rod,
            }
        h, w = frame_rgb.shape[:2]
        med_w = int(round(float(np.median(st["widths"])))) if st["widths"] else 0
        det = bar_fn(
            frame_rgb,
            min_bar_w=max(60, int(round(w * 0.14))),
            med_w=med_w,
            last_bar_l=st["bar_l"],
            last_bar_r=st["bar_r"],
        )
        bar_found, bar_left, bar_right, bar_center, band_top = False, -1, -1, -1, 0
        bar_frame = None
        if det is not None:
            y0, y1, bar_left, bar_right = det
            raw_w = bar_right - bar_left + 1
            if not (len(st["widths"]) >= 4 and med_w >= 60 and raw_w > int(round(med_w * 1.15))):
                st["widths"].append(raw_w)
                if len(st["widths"]) > 10:
                    st["widths"].pop(0)
            bar_center = (bar_left + bar_right) // 2
            bar_found = True
            band_top = y0
            st["bar_l"], st["bar_r"], st["bar_age"], st["band"] = bar_left, bar_right, 0, (y0, y1)
            bar_frame = frame_rgb[y0:y1 + 1]
        else:
            st["bar_age"] += 1
            if st["bar_l"] is not None and st["bar_age"] <= 5 and st["band"] is not None:
                y0, y1 = st["band"]
                bar_left, bar_right = st["bar_l"], st["bar_r"]
                bar_center = (bar_left + bar_right) // 2
                band_top = y0
                bar_found = True
                bar_frame = frame_rgb[y0:min(h, y1 + 1)]
            else:
                st["bar_l"], st["bar_r"], st["bar_age"], st["band"] = None, None, 0, None

        fish_found, fish_x = False, -1
        if bar_found:
            max_fish_jump = max(120, int(round(w * 0.16)))
            fish_found, fish_x = fish_fn(
                bar_frame, frame_rgb, w, bar_left, bar_right, st["fish_x"], band_top
            )
            if fish_found and st["fish_x"] >= 0 and abs(fish_x - st["fish_x"]) > max_fish_jump and st["fish_age"] < 5:
                fish_found, fish_x = False, -1
            if fish_found and fish_x >= 0:
                st["fish_x"], st["fish_age"] = fish_x, 0
            else:
                st["fish_age"] += 1
                if st["fish_age"] <= 5 and st["fish_x"] >= 0:
                    fish_found, fish_x = True, st["fish_x"]
                elif st["fish_age"] > 5:
                    st["fish_x"] = -1
        else:
            st["fish_x"], st["fish_age"] = -1, 0

        return {
            "active": bar_found, "bar_found": bar_found,
            "bar_center": bar_center, "bar_left": bar_left, "bar_right": bar_right,
            "fish_found": fish_found, "fish_x": fish_x, "frame_width": w,
            "special_rod": special_rod,
        }

    def detect_yarncaster(self, frame_rgb):
        """Detect Nico's Yarncaster pastel rainbow bar + overhead pink/red cat-face fish needle."""
        return self._detect_band_bar_rod(frame_rgb, "Nico's Yarncaster", detect_yarncaster_bar, _detect_yarncaster_fish)

    def detect_requiem(self, frame_rgb):
        """Detect Requiem emerald-bordered dark-centered bar + needle stem & overhead fish icon."""
        return self._detect_band_bar_rod(frame_rgb, "Requiem", detect_requiem_bar, _detect_requiem_fish)

    def _detect_standard(self, frame_rgb, special_rod, bar_mask_fn=None, translucent_mask_fn=None):
        """Standard (and standard-layout themed) rod bar and fish detection."""
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
            return {
                "bar_center": -1, "bar_found": False, "fish_x": -1, "fish_found": False,
                "active": False, "frame_width": 0, "bar_left": -1, "bar_right": -1,
            }

        h, w = frame_rgb.shape[:2]
        bar_top_extra = getattr(config, "BAR_TOP_EXTRA", 18)
        config_bar_h = getattr(config, "BAR_HEIGHT", 28)

        reacquired_dark_band = None
        is_ext_crop = h > config_bar_h + bar_top_extra + 10
        sub_std = frame_rgb[bar_top_extra:] if is_ext_crop else None
        used_cached_band = False

        def _scan_sub_std_band():
            if bar_mask_fn is not None:
                m_neut = bar_mask_fn(sub_std)
            else:
                lb = np.clip(np.array(config.COLOR_BAR) - config.COLOR_BAR_TOLERANCE, 0, 255)
                ub = np.clip(np.array(config.COLOR_BAR) + config.COLOR_BAR_TOLERANCE, 0, 255)
                m_bar = cv2.inRange(sub_std, lb, ub)
                m_neut = _neutral_white_mask(sub_std, m_bar, 22)
            row_w = np.sum(m_neut > 0, axis=1)
            s_r, s_g, s_b = sub_std[:, :, 0], sub_std[:, :, 1], sub_std[:, :, 2]
            dark_w = np.sum((s_r < 65) & (s_g < 65) & (s_b < 75), axis=1)
            min_dark_row = max(55, int(w * 0.08))
            row_runs = find_row_runs((row_w >= 55) & (dark_w >= min_dark_row), gap=2)
            if row_runs and sub_std.shape[0] > config_bar_h + 8:
                row_runs = [
                    r for r in row_runs
                    if (r[1] - r[0] + 1) >= 8 and not ((r[1] - r[0] + 1) <= 7 and r[0] >= sub_std.shape[0] - 10)
                ]
            if row_runs:
                best_band = max(row_runs, key=lambda r: int(np.sum(row_w[r[0]:r[1] + 1])))
                b_s, b_e = best_band
                max_band_h = config_bar_h + 8
                if (b_e - b_s + 1) > max_band_h:
                    win_h = config_bar_h + 6
                    best_ws = b_s
                    best_wsum = -1
                    for ws in range(b_s, b_e - win_h + 2):
                        wsum = int(np.sum(row_w[ws:ws + win_h]))
                        if wsum > best_wsum:
                            best_wsum = wsum
                            best_ws = ws
                    b_s = best_ws
                    b_e = min(sub_std.shape[0] - 1, best_ws + win_h - 1)
                elif (b_e - b_s + 1) < 12:
                    b_s = max(0, b_s - 2)
                    b_e = min(sub_std.shape[0] - 1, b_s + config_bar_h - 1)
                self._std_band = (b_s, b_e)
                return sub_std[b_s:b_e + 1], None
            self._std_band = None
            dark_track_min = max(60, int(w * 0.12))
            dark_runs = [
                r for r in find_row_runs(dark_w >= dark_track_min, gap=2)
                if 16 <= (r[1] - r[0] + 1) <= config_bar_h + 18
            ]
            if dark_runs and self.standard_bar_widths:
                db = max(dark_runs, key=lambda r: int(np.sum(dark_w[r[0]:r[1] + 1])))
                reacq = (db[0], min(db[1], db[0] + config_bar_h + 5))
                return sub_std[reacq[0]:reacq[1] + 1], reacq
            return sub_std[:config_bar_h], None

        if is_ext_crop:
            if self._std_band is not None and self.last_std_bar_l is not None:
                b_s, b_e = self._std_band
                bar_frame = sub_std[b_s:min(sub_std.shape[0], b_e + 1)]
                used_cached_band = True
            else:
                bar_frame, reacquired_dark_band = _scan_sub_std_band()
        elif h >= config_bar_h + bar_top_extra - 2:
            bar_frame = frame_rgb[bar_top_extra:bar_top_extra + config_bar_h]
        else:
            bar_frame = frame_rgb

        med_w = int(round(float(np.median(self.standard_bar_widths)))) if self.standard_bar_widths else 0

        def _eval_std_bar(bf):
            br, bg, bb = bf[:, :, 0], bf[:, :, 1], bf[:, :, 2]
            mdr = max(4, bf.shape[0] // 3)
            dtc = int(np.sum(np.sum((br < 75) & (bg < 75) & (bb < 85), axis=0) >= mdr))
            has_dt = dtc >= max(45, int(w * 0.06))
            msr = max(4, bf.shape[0] // 2)
            sdc = int(np.sum(np.sum((br < 65) & (bg < 65) & (bb < 75), axis=0) >= msr))
            has_sdt = sdc >= max(60, int(w * 0.12))
            run, _ = _detect_standard_bar(
                bf, w, med_w=med_w, last_bar_l=self.last_std_bar_l, last_bar_r=self.last_std_bar_r,
                min_bar_w=20, bar_mask_fn=bar_mask_fn,
            )
            if run is not None and is_ext_crop and not has_dt:
                run = None
            return run, has_dt, has_sdt

        best_run, has_dark_track, has_strict_dark_track = _eval_std_bar(bar_frame)

        if used_cached_band and best_run is None and sub_std is not None:
            new_bf, new_reacq = _scan_sub_std_band()
            new_run, new_dt, new_sdt = _eval_std_bar(new_bf)
            if new_run is not None or new_reacq is not None:
                bar_frame = new_bf
                reacquired_dark_band = new_reacq
                best_run, has_dark_track, has_strict_dark_track = new_run, new_dt, new_sdt

        need_translucent_fb = (
            has_strict_dark_track
            and (self.last_std_bar_l is not None or (reacquired_dark_band is not None and med_w >= 20))
            and (
                best_run is None
                or (med_w >= 20 and (best_run[1] - best_run[0] + 1) < med_w * 0.50)
            )
        )
        if need_translucent_fb:
            alt_run = None
            if translucent_mask_fn is not None:
                alt_run, _ = _detect_standard_bar(
                    bar_frame, w, med_w=med_w, last_bar_l=self.last_std_bar_l, last_bar_r=self.last_std_bar_r,
                    min_bar_w=20, bar_mask_fn=translucent_mask_fn,
                )
            if alt_run is None:
                alt_run, _ = _detect_ruinous_bar(
                    bar_frame, w, last_bar_l=self.last_std_bar_l, last_bar_r=self.last_std_bar_r, min_bar_w=20, include_white=False
                )
            if alt_run is None and bar_mask_fn is None:
                def _dim_white_mask(bf):
                    lb_d = np.clip(np.array(config.COLOR_BAR) - 58, 0, 255)
                    ub_d = np.clip(np.array(config.COLOR_BAR) + 25, 0, 255)
                    return _neutral_white_mask(bf, cv2.inRange(bf, lb_d, ub_d), 22)
                alt_run, _ = _detect_standard_bar(
                    bar_frame, w, med_w=med_w, last_bar_l=self.last_std_bar_l, last_bar_r=self.last_std_bar_r,
                    min_bar_w=20, bar_mask_fn=_dim_white_mask,
                )
            if alt_run is not None:
                alt_w = alt_run[1] - alt_run[0] + 1
                w_ok = (med_w < 20) or (abs(alt_w - med_w) <= max(40, int(med_w * 0.28)))
                # Reject multi-line colored post-catch bait tooltip text over dark water
                patch = bar_frame[:, alt_run[0]:alt_run[1] + 1]
                solid_ok = False
                if patch.size > 0 and patch.shape[0] >= 6:
                    p_bright = np.max(patch, axis=2) > 40
                    v_solid = float(np.mean(np.sum(p_bright, axis=0) >= patch.shape[0] * 0.60))
                    dark_gap_rows = float(np.mean(np.mean(p_bright, axis=1) < 0.25))
                    solid_ok = (v_solid >= 0.72) and (dark_gap_rows <= 0.15)
                if w_ok and solid_ok and (best_run is None or (med_w >= 20 and alt_w >= med_w * 0.65)):
                    best_run = alt_run
                    if self._std_band is None and reacquired_dark_band is not None:
                        self._std_band = reacquired_dark_band

        bar_found, bar_left, bar_right, bar_center = False, -1, -1, -1
        if best_run is not None:
            raw_w = best_run[1] - best_run[0] + 1
            min_cold_w = max(55, int(w * 0.07))
            cold_fragment = is_ext_crop and self.last_std_bar_l is None and (
                raw_w < min_cold_w or (med_w >= 20 and raw_w < med_w * 0.55)
            )
            if not cold_fragment and med_w >= 20 and raw_w < med_w * 0.85 and raw_w >= 8:
                c_x = (best_run[0] + best_run[1]) // 2
                bar_left = max(0, c_x - med_w // 2)
                bar_right = min(w - 1, bar_left + med_w)
                bar_center = (bar_left + bar_right) // 2
                bar_found = True
                self.last_std_bar_l = bar_left
                self.last_std_bar_r = bar_right
                self.last_std_bar_age = 0
            elif not cold_fragment and raw_w >= 20:
                bar_left = best_run[0]
                bar_right = best_run[1]
                if not (len(self.standard_bar_widths) >= 4 and med_w >= 20 and raw_w > med_w * 1.25):
                    self.standard_bar_widths.append(raw_w)
                    if len(self.standard_bar_widths) > 10:
                        self.standard_bar_widths.pop(0)
                bar_center = (bar_left + bar_right) // 2
                bar_found = True
                self.last_std_bar_l = bar_left
                self.last_std_bar_r = bar_right
                self.last_std_bar_age = 0

        if not bar_found:
            self.last_std_bar_age += 1
            if self.last_std_bar_l is not None and self.last_std_bar_age <= 5:
                bar_left = self.last_std_bar_l
                bar_right = self.last_std_bar_r
                bar_center = (bar_left + bar_right) // 2
                bar_found = True
            else:
                self.last_std_bar_l = None
                self.last_std_bar_r = None
                self.last_std_bar_age = 0
                self._std_band = None

        fish_found, fish_x = False, -1
        if bar_found:
            max_fish_jump = max(120, int(round(w * 0.16)))
            fish_bar_frame = (
                bar_frame[:max(config_bar_h, bar_frame.shape[0] - 5)]
                if bar_frame.shape[0] >= config_bar_h + 4
                else bar_frame
            )
            fish_found, fish_x = _detect_standard_fish(
                fish_bar_frame, w, last_fish_x=self.last_fish_x, allow_arrow_fallback=False, require_contrast=True
            )
            if not fish_found or (self.last_fish_x >= 0 and abs(fish_x - self.last_fish_x) > max_fish_jump):
                band_y0 = (bar_top_extra + self._std_band[0]) if (is_ext_crop and self._std_band is not None) else (bar_top_extra if h >= config_bar_h + bar_top_extra - 2 else 0)
                scan_top = max(0, band_y0 - 18)
                scan_bot = min(h, band_y0 + fish_bar_frame.shape[0] + 4) if is_ext_crop else h
                scan_full = frame_rgb[scan_top:scan_bot] if scan_bot - scan_top >= 8 else frame_rgb
                full_ff, full_fx = _detect_standard_fish(
                    scan_full, w, last_fish_x=self.last_fish_x, allow_arrow_fallback=False, require_contrast=True
                )
                if full_ff and (self.last_fish_x < 0 or abs(full_fx - self.last_fish_x) <= max_fish_jump):
                    fish_found, fish_x = full_ff, full_fx

            if fish_found and self.last_fish_x >= 0 and abs(fish_x - self.last_fish_x) > max_fish_jump and self.std_fish_age < 5:
                fish_found, fish_x = False, -1

            if fish_found and fish_x >= 0:
                self.last_fish_x = fish_x
                self.std_fish_age = 0
            else:
                self.std_fish_age += 1
                if self.std_fish_age <= 5 and self.last_fish_x >= 0:
                    fish_x = self.last_fish_x
                    fish_found = True
                elif self.std_fish_age > 5:
                    self.last_fish_x = -1
        else:
            self.last_fish_x = -1
            self.std_fish_age = 0

        return {
            "active": bar_found,
            "bar_found": bar_found,
            "bar_center": bar_center,
            "bar_left": bar_left,
            "bar_right": bar_right,
            "fish_found": fish_found,
            "fish_x": fish_x,
            "frame_width": w,
            "special_rod": special_rod,
        }

    def detect_igneous(self, frame_rgb):
        """Detect Igneous Rupturer bar (white, molten spire orange-peach flash, & warm translucent) and fish."""
        res = self._detect_standard(
            frame_rgb,
            "Igneous Rupturer",
            bar_mask_fn=_igneous_bar_mask,
            translucent_mask_fn=_igneous_translucent_mask,
        )
        res["special_rod"] = "Igneous Rupturer"
        return res

    def detect_dreambreaker(self, frame_rgb):
        """
        Detect Dreambreaker bar, fish, progress %, and whether control input is inverted (>=40% progress).
        Uses the expanded vertical capture crop (`MONITOR_BAR_DREAMBREAKER`) covering both the
        reeling bar and the progress bar below it.
        """
        res = self._detect_standard(frame_rgb, "Dreambreaker")
        prog, inverted = self.dreambreaker_tracker.update(
            frame_rgb,
            bar_found=bool(res.get("bar_found", False)),
            bar_offset_y=getattr(config, "BAR_TOP_EXTRA", 18),
            window_height=getattr(config, "SCREEN_HEIGHT", 1080),
        )
        res["progress"] = prog
        res["inverted"] = bool(inverted)
        res["special_rod"] = "Dreambreaker"
        return res

    def detect_stellarwave(self, frame_rgb):
        """Detect Stellarwave Melody catching bar, needle/note fish, and Zodiac Wheel slots."""
        return detect_stellarwave(frame_rgb, state=self.stellarwave_state)

    def detect_lullaby(self, frame_rgb):
        """Detect Lullaby catching bar, dark fish needle, and Metronome crossings."""
        self.lullaby_scanner.sector_focus = str(getattr(config, "LULLABY_SECTOR_FOCUS", "sides")).strip().lower()
        return detect_lullaby(frame_rgb, scanner=self.lullaby_scanner)

    def detect_pinion(self, frame_rgb):
        """Detect Pinion's Aria bar, wing/needle fish, falling notes, and intercept target."""
        return detect_pinion(frame_rgb, scanner=self.pinion_scanner)

    def detect_duskwire(self, frame_rgb):
        """Detect Duskwire bar, ♪ emblem, and tall vertical fish needle."""
        return detect_duskwire(frame_rgb, scanner=self.duskwire_scanner)

    def detect_bar_and_fish(self, frame_rgb, special_rod=None, note_frame_rgb=None):
        """
        Dispatch minigame bar & fish detection based on the active rod profile.
        """
        if special_rod is None:
            special_rod = getattr(config, "SPECIAL_ROD", "None")
        canonical = resolve_rod_name(special_rod)

        if canonical in _THEMED_ROD_SPECS:
            if canonical == "Santa's Wishkeeper":
                return self.detect_wishkeeper(frame_rgb)
            mask_fn, fish_fn, min_bw = _THEMED_ROD_SPECS[canonical]
            return self._detect_themed_bar_rod(frame_rgb, canonical, mask_fn, fish_fn, min_bar_w=min_bw)

        if canonical == "Dreambreaker":
            return self.detect_dreambreaker(frame_rgb)
        if canonical == "Nico's Yarncaster":
            return self.detect_yarncaster(frame_rgb)
        if canonical == "Requiem":
            return self.detect_requiem(frame_rgb)
        if canonical == "Igneous Rupturer":
            return self.detect_igneous(frame_rgb)
        if canonical == "Ruinous Oath":
            return self.detect_ruinous(frame_rgb)
        if canonical == "Bellona's Waraxe":
            return self.detect_bellona(frame_rgb)
        if canonical == "Tryhard Rod":
            return self.detect_tryhard(frame_rgb)
        if canonical == "Astraeus Serenade":
            return self.detect_astraeus(frame_rgb)
        if canonical == "Black Fairy":
            return self.detect_black_fairy(frame_rgb, note_frame_rgb=note_frame_rgb)
        if canonical == "Stellarwave Melody":
            return self.detect_stellarwave(frame_rgb)
        if canonical == "Lullaby":
            return self.detect_lullaby(frame_rgb)
        if canonical == "Pinion's Aria":
            return self.detect_pinion(frame_rgb)
        if canonical == "Duskwire":
            return self.detect_duskwire(frame_rgb)

        return self._detect_standard(frame_rgb, special_rod)

    def _grab_full_window_rgb(self):
        """Capture full game window/screen RGB frame."""
        try:
            wx = int(getattr(config, "WINDOW_X", 0))
            wy = int(getattr(config, "WINDOW_Y", 0))
            ww = int(getattr(config, "SCREEN_WIDTH", 1920))
            wh = int(getattr(config, "SCREEN_HEIGHT", 1080))
            mon = {"left": wx, "top": wy, "width": max(1, ww), "height": max(1, wh)}
            img = np.asarray(self.sct.grab(mon), dtype=np.uint8)
            return img[:, :, 2::-1]
        except Exception:
            return None

    def is_pause_menu_open(self, frame_rgb=None):
        """Detect whether Roblox's Escape pause menu is currently open across legacy & modern layouts."""
        if frame_rgb is None:
            frame_rgb = self._grab_full_window_rgb()
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim < 3:
            return False
        h, w = frame_rgb.shape[:2]
        if w < 300 or h < 300:
            return False

        panel = frame_rgb[int(h * 0.52):int(h * 0.78), int(w * 0.32):int(w * 0.68)]
        if panel.size == 0:
            return False
        panel_dark = float(np.mean((panel[:, :, 0] < 65) & (panel[:, :, 1] < 65) & (panel[:, :, 2] < 65)))
        if panel_dark < 0.78:
            return False

        def _has_blue_btn(btn_band, top_band):
            if btn_band.size == 0 or top_band.size == 0:
                return False
            blue_px = int(
                np.sum(
                    (btn_band[:, :, 2].astype(np.int16) - btn_band[:, :, 0].astype(np.int16) >= 45)
                    & (btn_band[:, :, 2] >= 100)
                )
            )
            min_blue = max(250, int(btn_band.shape[0] * btn_band.shape[1] * 0.12))
            top_w = int(np.sum((top_band[:, :, 0] > 200) & (top_band[:, :, 1] > 200) & (top_band[:, :, 2] > 200)))
            min_top_w = max(80, int(top_band.shape[1] * 0.35))
            return blue_px >= min_blue and top_w >= min_top_w

        # Legacy bottom-right blue Resume button (0.938..0.980)
        if _has_blue_btn(
            frame_rgb[int(h * 0.938):int(h * 0.980), int(w * 0.58):int(w * 0.70)],
            frame_rgb[int(h * 0.930):int(h * 0.936), int(w * 0.575):int(w * 0.705)],
        ):
            return True

        # Modern Roblox Escape menu blue Resume button (0.780..0.850)
        if _has_blue_btn(
            frame_rgb[int(h * 0.780):int(h * 0.850), int(w * 0.56):int(w * 0.72)],
            frame_rgb[int(h * 0.768):int(h * 0.798), int(w * 0.56):int(w * 0.72)],
        ):
            return True

        # Modern Escape menu active tab white underline bar (works even at 720p when bottom row is clipped)
        if panel_dark >= 0.85:
            ty0, ty1 = int(h * 0.16), int(h * 0.54)
            tx0, tx1 = int(w * 0.22), int(w * 0.44)
            tab_band = frame_rgb[ty0:ty1, tx0:tx1]
            if tab_band.size > 0:
                tr = tab_band[:, :, 0].astype(np.int16)
                tg = tab_band[:, :, 1].astype(np.int16)
                tb = tab_band[:, :, 2].astype(np.int16)
                t_sp = np.maximum(np.maximum(tr, tg), tb) - np.minimum(np.minimum(tr, tg), tb)
                wt = (tr > 220) & (tg > 220) & (tb > 220) & (t_sp <= 25)
                row_counts = np.sum(wt, axis=1)
                min_tab_w = max(55, int(w * 0.052))
                max_tab_w = max(min_tab_w + 20, int(w * 0.14))
                cand_rows = np.where((row_counts >= min_tab_w) & (row_counts <= max_tab_w))[0]
                for ry in cand_rows:
                    xs = np.where(wt[ry])[0]
                    if xs.size >= min_tab_w and (int(xs[-1]) - int(xs[0]) + 1) <= int(xs.size * 1.18):
                        abs_y = ty0 + int(ry)
                        sx0, sx1 = tx0 + int(xs[0]), tx0 + int(xs[-1]) + 1
                        above = frame_rgb[max(0, abs_y - 18):max(1, abs_y - 4), sx0:sx1]
                        below = frame_rgb[min(h - 1, abs_y + 6):min(h, abs_y + 22), sx0:sx1]
                        if above.size > 0 and below.size > 0:
                            above_dark = float(np.mean((above[:, :, 0] < 65) & (above[:, :, 1] < 65) & (above[:, :, 2] < 65)))
                            below_dark = float(np.mean((below[:, :, 0] < 65) & (below[:, :, 1] < 65) & (below[:, :, 2] < 65)))
                            if above_dark >= 0.65 and below_dark >= 0.80:
                                return True

        return False

    @staticmethod
    def _hotbar_slot_x_bounds(w, idx, fixed_scale=None, unpadded=False):
        if fixed_scale is not None:
            sc = float(fixed_scale)
            pitch = 68.8 * sc
            slot_w = int(round(66.0 * sc))
            x0 = max(0, int(round(w / 2.0 - 309.0 * sc + (idx - 1) * pitch)))
            x1 = min(w, x0 + slot_w)
        else:
            x0 = int(w * (0.338 + (idx - 1) * 0.036))
            x1 = int(w * (0.338 + (idx - 1) * 0.036 + (0.037 if idx == 1 else 0.034)))
        if unpadded:
            return x0, x1
        pad_x = max(2, int((x1 - x0) * 0.08))
        xi0 = min(x1 - 1, x0 + pad_x)
        xi1 = max(xi0 + 1, x1 - pad_x)
        return xi0, xi1

    @staticmethod
    def _has_dark_below_row(frame_rgb, row_y, xi0, xi1, h, min_dark=0.35):
        y0 = min(h, row_y + 2)
        y1 = min(h, row_y + 18)
        if y1 <= y0 or xi1 <= xi0:
            return False
        band = frame_rgb[y0:y1, xi0:xi1]
        dark_ratio = float(
            np.mean((band[:, :, 0] < 95) & (band[:, :, 1] < 95) & (band[:, :, 2] < 95))
        )
        return dark_ratio >= min_dark

    def _score_hotbar_slot_bounds(self, frame_rgb, xi0, xi1):
        """
        Score how strongly a single slot column slice `[xi0:xi1]` exhibits Roblox's
        active selection border across 100%/125%/150% UI scales without false-triggering
        on snow or HUD prompts above the bar.
        """
        if xi1 <= xi0:
            return 0.0
        h = frame_rgb.shape[0]

        y_top0_rel = int(round(h * 0.9350))
        y_top1_rel = max(y_top0_rel + 1, int(round(h * 0.9410)))
        # Windowed clients (h - 70) and DPI-scaled UIs (125% ~ h - 88, 150% ~ h - 105)
        # anchor the hotbar from the bottom edge rather than strictly by 0.935*h.
        y_top0_pair = max(0, min(y_top0_rel, h - max(116, int(round(h * 0.110)))))
        y_top1_pair = min(h, max(y_top1_rel, h - 42))
        top_band_pair = frame_rgb[y_top0_pair:y_top1_pair, xi0:xi1]
        top_band = frame_rgb[y_top0_rel:y_top1_rel, xi0:xi1]
        if top_band_pair.size == 0:
            return 0.0

        def _best_neutral_row(band, min_ch=225, min_mean=225, max_spread=24):
            if band.size == 0:
                return 0.0, -1
            r = band[:, :, 0].astype(np.int16)
            g = band[:, :, 1].astype(np.int16)
            b = band[:, :, 2].astype(np.int16)
            spread = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
            mean_v = (r + g + b) // 3
            is_white = (r >= min_ch) & (g >= min_ch) & (b >= min_ch) & (mean_v >= min_mean) & (spread <= max_spread)
            fracs = np.mean(is_white, axis=1)
            best_i = int(np.argmax(fracs))
            return float(fracs[best_i]), best_i

        top_frac, top_idx_pair = _best_neutral_row(top_band_pair)
        y_bot0 = max(0, min(int(h * 0.9920), h - 12))
        y_bot1 = max(y_bot0 + 1, h - 2)
        bot_band = frame_rgb[y_bot0:y_bot1, xi0:xi1]
        bot_frac, _ = _best_neutral_row(bot_band)

        inner_y0 = max(int(h * 0.9425), h - 62)
        inner_y1 = max(int(h * 0.9650), h - 38)
        inner_band = frame_rgb[inner_y0:inner_y1, xi0:xi1]
        dark_inner = (
            float(
                np.mean(
                    (inner_band[:, :, 0] < 95)
                    & (inner_band[:, :, 1] < 95)
                    & (inner_band[:, :, 2] < 95)
                )
            )
            if inner_band.size > 0
            else 0.0
        )

        if top_frac >= 0.70 and bot_frac >= 0.55 and dark_inner >= 0.30:
            top_y = y_top0_pair + top_idx_pair
            if self._has_dark_below_row(frame_rgb, top_y, xi0, xi1, h, min_dark=0.30):
                return top_frac + bot_frac, top_y

        # Favorited (★) items/rods render a gold outline over the top edge while keeping
        # a bright white bottom selection border when equipped.
        if bot_frac >= 0.75 and dark_inner >= 0.35:
            tr = top_band_pair[:, :, 0].astype(np.int16)
            tg = top_band_pair[:, :, 1].astype(np.int16)
            tb_ch = top_band_pair[:, :, 2].astype(np.int16)
            is_fav = (tr >= 165) & (tg >= 165) & (tb_ch >= 85) & ((np.minimum(tr, tg) - tb_ch) >= 25)
            fav_fracs = np.mean(is_fav, axis=1)
            fav_idx = int(np.argmax(fav_fracs))
            fav_top = float(fav_fracs[fav_idx])
            if fav_top >= 0.55 and self._has_dark_below_row(frame_rgb, y_top0_pair + fav_idx, xi0, xi1, h, min_dark=0.30):
                _, bot_idx = _best_neutral_row(bot_band)
                return bot_frac + 0.75 * fav_top, y_bot0 + bot_idx

        # Paired soft-white border fallback for 1px semi-transparent/DPI-scaled borders over colored water/snow
        if dark_inner >= 0.45 and inner_band.size > 0:
            soft_top, top_row_rel = _best_neutral_row(top_band_pair, min_ch=135, min_mean=150, max_spread=34)
            soft_bot, bot_row_rel = _best_neutral_row(bot_band, min_ch=135, min_mean=150, max_spread=34)
            if soft_top >= 0.72 and soft_bot >= 0.65 and top_row_rel >= 0 and bot_row_rel >= 0:
                top_y = y_top0_pair + top_row_rel
                bot_y = y_bot0 + bot_row_rel
                if self._has_dark_below_row(frame_rgb, top_y, xi0, xi1, h, min_dark=0.35):
                    inner_mean = float(np.mean(inner_band))
                    top_mean = float(np.mean(frame_rgb[top_y, xi0:xi1]))
                    bot_mean = float(np.mean(frame_rgb[bot_y, xi0:xi1]))
                    ref_above_y = max(0, top_y - 3)
                    above_mean = float(np.mean(frame_rgb[ref_above_y, xi0:xi1]))
                    if (top_mean - inner_mean >= 55.0) and (bot_mean - inner_mean >= 55.0) and (top_mean - above_mean >= 30.0):
                        return 0.5 * (soft_top + soft_bot), top_y

        rel_top_frac, rel_idx = _best_neutral_row(top_band)
        if rel_top_frac < 0.70:
            return 0.0, -1

        # Support headless/cropped synthetic frames where only the top border + dark slot box are drawn
        above_band = frame_rgb[max(0, int(h * 0.9280)):int(h * 0.9333), xi0:xi1]
        above_frac, _ = _best_neutral_row(above_band)
        if inner_band.size > 0 and above_frac < 0.55 and dark_inner >= 0.45:
            return rel_top_frac, y_top0_rel + rel_idx

        return 0.0, -1

    @staticmethod
    def _measure_border_span_x(frame_rgb, row_y, xi0, xi1):
        """Expand an initial border hit `[xi0:xi1]` on `row_y` to its true contiguous neutral span."""
        if row_y < 0 or row_y >= frame_rgb.shape[0]:
            return xi0, xi1
        w = frame_rgb.shape[1]
        row = frame_rgb[row_y].astype(np.int16)
        r, g, b = row[:, 0], row[:, 1], row[:, 2]
        sp = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        is_bright = (r >= 135) & (g >= 135) & (b >= 135) & (((r + g + b) // 3) >= 150) & (sp <= 34)
        mid = max(0, min(w - 1, (xi0 + xi1) // 2))
        if not is_bright[mid]:
            return xi0, xi1
        wl, wr = mid, mid
        for x in range(mid, max(0, xi0 - 60) - 1, -1):
            if is_bright[x]:
                wl = x
            else:
                break
        for x in range(mid, min(w, xi1 + 60)):
            if is_bright[x]:
                wr = x + 1
            else:
                break
        return wl, wr

    def _candidate_hotbar_scales(self, w):
        scales = [None]
        if w >= 760:
            for sc in (1.0, 1.25, 1.5, 1.75):
                if 620.0 * sc <= w * 0.92:
                    scales.append(sc)
        return scales

    def _hotbar_slot_border_score(self, frame_rgb, slot_idx, fixed_scale=-1):
        """
        Score how strongly hotbar slot `slot_idx` (1..9) exhibits Roblox's white
        active selection border across proportional and fixed DPI-scaled centered layouts.
        Returns a float score > 0 when equipped, else 0.0.
        """
        try:
            idx = int(slot_idx)
        except (TypeError, ValueError):
            return 0.0
        if idx < 1 or idx > 9:
            return 0.0
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim < 3:
            return 0.0
        h, w = frame_rgb.shape[:2]
        if w < 300 or h < 300:
            return 0.0

        if fixed_scale != -1:
            xi0, xi1 = self._hotbar_slot_x_bounds(w, idx, fixed_scale=fixed_scale)
            sc_val, _ = self._score_hotbar_slot_bounds(frame_rgb, xi0, xi1)
            return sc_val

        best = 0.0
        for sc in self._candidate_hotbar_scales(w):
            xi0, xi1 = self._hotbar_slot_x_bounds(w, idx, fixed_scale=sc)
            sc_val, _ = self._score_hotbar_slot_bounds(frame_rgb, xi0, xi1)
            if sc_val > best:
                best = sc_val
        return best

    def is_hotbar_slot_equipped(self, slot_idx=1, frame_rgb=None):
        """Check whether a hotbar slot (1..9) has the bright active selection border."""
        try:
            idx = int(slot_idx)
        except (TypeError, ValueError):
            return False
        if idx < 1 or idx > 9:
            return False
        if frame_rgb is None:
            frame_rgb = self._grab_full_window_rgb()
        hb = self.detect_hotbar_state(frame_rgb)
        return bool(hb.get("any_equipped") and hb.get("equipped_slot") == idx)

    def _fit_hotbar_slots_from_dark_strip(self, frame_rgb):
        """
        Auto-fit hotbar slot boundaries from the contiguous centered dark hotbar strip
        when fixed 1.0x..1.75x or proportional bounds do not cover an arbitrary DPI scale.
        """
        h, w = frame_rgb.shape[:2]
        yb0 = max(0, min(int(h * 0.90), h - 115))
        yb1 = max(yb0 + 1, h - 10)
        strip = frame_rgb[yb0:yb1, :]
        if strip.size == 0:
            return None, 0.0

        # Require columns to be dark across most of the lower hotbar middle band
        mid_strip = frame_rgb[max(0, h - 60):max(1, h - 16), :]
        if mid_strip.size == 0:
            return None, 0.0
        dark_col = np.mean(
            (mid_strip[:, :, 0] < 95) & (mid_strip[:, :, 1] < 95) & (mid_strip[:, :, 2] < 95),
            axis=0,
        ) >= 0.55
        cx = w // 2
        # Walk left & right from screen center allowing <=6px gap for slot dividers
        l, r = cx, cx
        gap = 0
        for x in range(cx, max(0, int(w * 0.08)) - 1, -1):
            if dark_col[x]:
                l = x
                gap = 0
            else:
                gap += 1
                if gap > 6:
                    break
        gap = 0
        for x in range(cx, min(w, int(w * 0.92))):
            if dark_col[x]:
                r = x
                gap = 0
            else:
                gap += 1
                if gap > 6:
                    break

        span_w = r - l + 1
        if span_w < max(300, int(w * 0.24)) or span_w > int(w * 0.88):
            return None, 0.0

        pitch = span_w / 9.0
        best_slot, best_score = None, 0.0
        for slot in range(1, 10):
            x0 = int(round(l + (slot - 1) * pitch))
            x1 = int(round(l + slot * pitch))
            pad_x = max(2, int((x1 - x0) * 0.10))
            xi0, xi1 = x0 + pad_x, max(x0 + pad_x + 1, x1 - pad_x)
            sc, hit_y = self._score_hotbar_slot_bounds(frame_rgb, xi0, xi1)
            if sc > 0.0:
                wl, wr = self._measure_border_span_x(frame_rgb, hit_y, xi0, xi1)
                inter = max(0, min(wr, x1) - max(wl, x0))
                union = max(1, max(wr, x1) - min(wl, x0))
                iou = inter / float(union)
                sc_fit = sc * (0.35 + 0.65 * iou)
                if sc_fit > best_score:
                    best_score = sc_fit
                    best_slot = slot
        return best_slot, best_score

    def detect_hotbar_state(self, frame_rgb=None):
        """
        Inspect the Roblox bottom hotbar to determine if the hotbar is visible and
        whether a selection border is visible. A missed border does not prove
        an empty hand, and a selected slot does not identify its contents.
        Include the winning border score or dark pixel ratio for diagnostics.
        Returns {"hotbar_visible": bool, "any_equipped": bool, "equipped_slot": int | None}.
        """
        if frame_rgb is None:
            frame_rgb = self._grab_full_window_rgb()
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim < 3:
            return {"hotbar_visible": False, "any_equipped": False, "equipped_slot": None}
        h, w = frame_rgb.shape[:2]
        if w < 300 or h < 300:
            return {"hotbar_visible": False, "any_equipped": False, "equipped_slot": None}

        if self.is_pause_menu_open(frame_rgb):
            return {"hotbar_visible": False, "any_equipped": False, "equipped_slot": None}

        observed_spans = set()

        def _scan_layout(sc_val):
            best_s = None
            best_sc = 0.0
            for slot in range(1, 10):
                x0, x1 = self._hotbar_slot_x_bounds(w, slot, fixed_scale=sc_val, unpadded=True)
                xi0, xi1 = self._hotbar_slot_x_bounds(w, slot, fixed_scale=sc_val)
                raw_sc, hit_y = self._score_hotbar_slot_bounds(frame_rgb, xi0, xi1)
                if raw_sc > 0.0:
                    wl, wr = self._measure_border_span_x(frame_rgb, hit_y, xi0, xi1)
                    span_w = wr - wl
                    if 40 <= span_w <= 180:
                        observed_spans.add(span_w)
                    inter = max(0, min(wr, x1) - max(wl, x0))
                    union = max(1, max(wr, x1) - min(wl, x0))
                    iou = inter / float(union)
                    sc_fit = raw_sc * (0.35 + 0.65 * iou)
                    if sc_fit > best_sc:
                        best_sc = sc_fit
                        best_s = slot
            return best_s, best_sc

        best_slot = None
        best_score = 0.0
        tested_scales = list(self._candidate_hotbar_scales(w))
        for sc_val in tested_scales:
            cand_slot, cand_score = _scan_layout(sc_val)
            if cand_slot is not None and cand_score > best_score + 0.02:
                best_score = cand_score
                best_slot = cand_slot

        # If a white border's true width did not closely match 1.0x/1.25x/1.5x/1.75x (e.g. 133% DPI),
        # evaluate its measured scale and centered dark-strip Auto-Fit as well.
        if best_score < 1.85 and observed_spans and w >= 760:
            for sw_px in sorted(observed_spans):
                est_sc = round(sw_px / 66.0, 3)
                if 0.75 <= est_sc <= 2.10 and est_sc not in tested_scales and 620.0 * est_sc <= w * 0.92:
                    cand_slot, cand_score = _scan_layout(est_sc)
                    if cand_slot is not None and cand_score > best_score + 0.02:
                        best_score = cand_score
                        best_slot = cand_slot

        if best_score < 1.85:
            auto_slot, auto_score = self._fit_hotbar_slots_from_dark_strip(frame_rgb)
            if auto_slot is not None and auto_score > best_score + 0.02:
                best_score = auto_score
                best_slot = auto_slot

        if best_slot is not None:
            return {
                "hotbar_visible": True, "any_equipped": True, "equipped_slot": best_slot,
                "border_score": round(best_score, 3),
            }

        # Dark boxes can indicate a visible hotbar even when we missed the highlight.
        y_bands = [(int(h * 0.945), int(h * 0.980))]
        if h >= 650:
            y_bands.append((max(0, h - 65), max(1, h - 14)))
        x_spans = [(int(w * 0.340), int(w * 0.660))]
        if w >= 760:
            x_spans.append((max(0, w // 2 - 309), min(w, w // 2 + 309)))
        for yb0, yb1 in y_bands:
            if yb1 <= yb0:
                continue
            for x_a, x_b in x_spans:
                hb_region = frame_rgb[yb0:yb1, x_a:x_b]
                if hb_region.size > 0:
                    hr = hb_region[:, :, 0].astype(np.int16)
                    hg = hb_region[:, :, 1].astype(np.int16)
                    hb = hb_region[:, :, 2].astype(np.int16)
                    h_spread = np.maximum(np.maximum(hr, hg), hb) - np.minimum(np.minimum(hr, hg), hb)
                    dark_ratio = float(np.mean((hr < 102) & (hg < 102) & (hb < 102) & (h_spread < 35)))
                    if dark_ratio >= 0.45:
                        return {
                            "hotbar_visible": True, "any_equipped": False, "equipped_slot": None,
                            "dark_ratio": round(dark_ratio, 3),
                        }

        return {"hotbar_visible": False, "any_equipped": False, "equipped_slot": None}

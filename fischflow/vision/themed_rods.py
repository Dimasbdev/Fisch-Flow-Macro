"""Masks and bar/fish detectors for Ruinous Oath and themed special rods."""

import cv2
import numpy as np
from fischflow.core import config
from .common import find_row_runs, _select_best_fish_run, _neutral_white_mask
from .standard import _detect_standard_fish

def _ruinous_bar_mask(frame_rgb):
    """
    Multi-state mask for Ruinous Oath:
    1. Initial / reset white: R>=224, G>=224, B>=224, strict achromatic (chroma <= 16)
       to avoid snow/bright gray floor false hits (~200-220, chroma > 16).
    2. Transition pink / salmon: R>=185, R-G>=12, |G-B|<=40, G<=215.
    3. Deep red / red-tinted translucent brown bar over the dark track:
       R>=70, R-G>=14, R-B>=18, G<=135, B<=130
       (covers live bar [84, 61, 53] on dark track [48, 49, 53] as well as solid red [252, 0, 0]).
    """
    r, g, b = frame_rgb[:, :, 0], frame_rgb[:, :, 1], frame_rgb[:, :, 2]
    mx = cv2.max(cv2.max(r, g), b)
    mn = cv2.min(cv2.min(r, g), b)
    chroma = cv2.subtract(mx, mn)

    r_i = r.astype(np.int16)
    g_i = g.astype(np.int16)
    b_i = b.astype(np.int16)

    white_m = (r >= 224) & (g >= 224) & (b >= 224) & (chroma <= 16)
    pink_m = (r >= 185) & ((r_i - g_i) >= 10) & ((r_i - b_i) >= 10) & (np.abs(g_i - b_i) <= 45) & (g <= 232)
    crimson_m = (r >= 70) & ((r_i - g_i) >= 14) & ((r_i - b_i) >= 18) & (g <= 135) & (b <= 130)
    # Live translucent neutral/taupe/olive bar over dark blue-gray track [31..48, 38..49, 45..55]
    warm_neutral_m = (
        (r >= 68) & (r <= 155) & (g >= 40) & (g <= 155) & (b <= 105)
        & (((r_i - b_i) >= 7) | ((g_i - b_i) >= 12)) & ((g_i - b_i) >= -4)
    )
    return (white_m | pink_m | crimson_m | warm_neutral_m), crimson_m, pink_m


def _detect_ruinous_bar(bar_frame, w, last_bar_l=None, last_bar_r=None, min_bar_w=8, include_white=True):
    """
    Detect actual Ruinous Oath bar position and width in real time without anti-shrink clamping,
    since bar shrinking on Perfect Catch is Ruinous Oath's native physical mechanic.
    Bridges gaps caused by the fish line, small inner gray arrows, and slash effects.
    """
    mask_all, crimson_m, pink_m = _ruinous_bar_mask(bar_frame)
    if not include_white:
        r, g, b = bar_frame[:, :, 0], bar_frame[:, :, 1], bar_frame[:, :, 2]
        chroma = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
        mask_all = mask_all & ~((r >= 200) & (g >= 200) & (b >= 200) & (chroma <= 24))
    col_bar = np.sum(mask_all, axis=0)

    bar_h = bar_frame.shape[0]
    min_col_h = max(2, min(4, bar_h // 7))
    raw_runs = find_row_runs(col_bar >= min_col_h, gap=2)
    if not raw_runs and bar_h < 12:
        raw_runs = find_row_runs(col_bar >= 2, gap=2)
    if not raw_runs:
        return None, False

    # Drop 1px islands so they do not interrupt fish/slash gap bridging
    wide_runs = [r for r in raw_runs if (r[1] - r[0] + 1) >= 2]
    if wide_runs:
        raw_runs = wide_runs

    max_bridge_gap = max(14, int(round(w * 0.05)))
    max_bar_w = max(100, int(w * 0.72))

    bridged = [list(raw_runs[0])]
    for s, e in raw_runs[1:]:
        prev_s, prev_e = bridged[-1]
        gap_len = s - prev_e - 1
        span = e - prev_s + 1
        prev_w = prev_e - prev_s + 1
        cur_w = e - s + 1
        if gap_len <= max_bridge_gap and span <= max_bar_w and prev_w >= 2 and cur_w >= 2:
            bridged[-1][1] = e
        else:
            bridged.append([s, e])

    candidates = []
    for s, e in bridged:
        rw = e - s + 1
        if rw < min_bar_w or rw > max_bar_w:
            continue
        mass = int(np.sum(col_bar[s:e + 1]))
        if bar_h > 4 and mass < max(3, int(rw * bar_h * 0.12)):
            continue
        candidates.append((s, e, rw, mass))

    if not candidates:
        return None, False

    prev_c = ((last_bar_l + last_bar_r) / 2.0) if (last_bar_l is not None and last_bar_r is not None) else None

    def _score_ruinous(item):
        s, e, rw, mass = item
        score = float(mass)
        if prev_c is not None:
            c = (s + e) / 2.0
            score -= abs(c - prev_c) * 3.0
        return score

    best = max(candidates, key=_score_ruinous)
    bl, br = best[0], best[1]

    # Check whether the Perfect Catch passive (bar turns red/pink) is active on the chosen segment
    crimson_mass = int(np.sum(crimson_m[:, bl:br + 1]))
    pink_mass = int(np.sum(pink_m[:, bl:br + 1]))
    total_bar_mass = max(1, best[3])
    is_passive_red = (crimson_mass + pink_mass) >= total_bar_mass * 0.35
    return (bl, br), is_passive_red


def _sanguine_bar_mask(frame_rgb):
    """Crimson / deep red mask for Sanguine Spire bar (rejects brown rocks and dark track)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx_gb = np.maximum(g, b)
    return (r >= 26) & ((r - g) >= 18) & ((r - b) >= 16) & (r * 10 >= mx_gb * 16)


def _rainbow_bar_mask(frame_rgb):
    """Pastel rainbow gradient & bright outline mask for Rainbow Cluster bar."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    return (mx >= 145) & (mn >= 120) & ((r + g + b) >= 405)


def _toxinburst_bar_mask(frame_rgb):
    """Multi-state mask for Toxinburst bar (normal white, neon purple burst, & tinted/brown translucent)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    mx_gb = np.maximum(g, b)
    is_fish_slate = (b > g) & (g >= r) & (b <= 115) & (r <= 85) & ((b - r) >= 12)
    m_white = (r >= 190) & (g >= 190) & (b >= 190) & ((mx - mn) <= 38)
    # Neon toxic purple burst requires R>=118 & B>=140 so purple water streaks [58..106, 59..82, 105..180] are rejected
    m_purple = (r >= 118) & (b >= 140) & ((b - g) >= 30) & ((r - g) >= 12) & (b >= r - 5)
    m_brown = (r >= 70) & ((r - g) >= 12) & ((r - b) >= 16) & (r * 10 >= mx_gb * 12)
    # Warm/green/pastel translucent bar: reject dark blue-purple water dominated by B > max(R,G)+8 unless bright pastel (R>=180)
    m_tint = (mx >= 72) & ((r + g + b) >= 175) & ((mx - mn) >= 15) & (~is_fish_slate) & ((b <= np.maximum(r, g) + 8) | (r >= 180))
    return m_white | m_purple | m_brown | m_tint


def _fabulous_bar_mask(frame_rgb):
    """Mask for Fabulous Rod bar (pastel white-pink, +0.2 control lilac burst, & outside translucent)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    mx_gb = np.maximum(g, b)
    m_pink_slider = (r >= 190) & (g >= 155) & (g <= 215) & (b <= 232) & ((r - g) >= 26) & ((r - b) >= 10)
    m_white_pastel = (r >= 190) & (g >= 175) & (b >= 190) & ((mx - mn) <= 55)
    m_lilac_burst = (r >= 135) & (g >= 110) & (b >= 160) & ((b - g) >= 18) & ((r - g) >= 14)
    m_brown_out = (r >= 70) & (r <= 165) & ((r - g) >= 14) & ((r - b) >= 22) & ((g - b) >= 4) & (r * 10 >= mx_gb * 13)
    # Keep muted olive translucent bar over dark track while rejecting cool teal/green cave stone & water
    m_olive_out = (g >= 84) & (g <= 120) & (r >= 74) & (r <= 112) & (b <= r + 2) & ((g - r) >= 6) & ((g - b) >= 12)
    return (~m_pink_slider) & (m_white_pastel | m_lilac_burst | m_brown_out | m_olive_out)


def _evil_pitchfork_bar_mask(frame_rgb):
    """Mask for Evil Pitchfork bar (bright white, translucent khaki/brown over dark red track, & green claw FX)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    max_gb = np.maximum(g, b)
    m_crimson_line = (r >= 70) & (g <= 35) & (b <= 35) & ((r - max_gb) >= 40)
    m_white = (r >= 190) & (g >= 190) & (b >= 190) & ((mx - mn) <= 35)
    m_trans = (
        (r >= 78) & (r <= 148) & (g >= 42) & (g <= 142) & (b >= 42) & (b <= 138)
        & ((r - g) <= 56) & (g >= b) & ((b - r) <= 18) & ((g - b) <= 28)
    )
    m_claws = (g >= 105) & ((g - r) >= 18) & ((g - b) >= 22)
    return (~m_crimson_line) & (m_white | m_trans | m_claws)


def _toxic_spire_bar_mask(frame_rgb):
    """Mask for Toxic Spire bar (bright white, brown->maroon translucent fade over time, neutral arrows, & green claw FX)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m_fish_line = (b >= 115) & ((b - g) >= 16) & (r <= 165) & (((b - r) >= 12) | ((b - g) >= 48))
    m_white = (r >= 185) & (g >= 185) & (b >= 185) & ((mx - mn) <= 35)
    m_trans = (r >= 70) & (r <= 155) & (g >= 28) & (g <= 140) & (b >= 28) & (b <= 135) & ((r - g) >= 10) & ((r - b) >= 16)
    m_olive = (g >= 74) & (g <= 155) & (r >= 64) & (r <= 145) & (b >= 52) & (b <= 125) & ((g - r) >= 4) & ((g - b) >= 14)
    m_arrow = (r >= 95) & (r <= 170) & (g >= 95) & (g <= 170) & (b >= 95) & (b <= 170) & ((mx - mn) <= 22)
    m_claws = (g >= 105) & ((g - r) >= 18) & ((g - b) >= 22)
    return (~m_fish_line) & (m_white | m_trans | m_olive | m_arrow | m_claws)


def _onirifalx_bar_mask(frame_rgb):
    """Sky-blue pastel gradient mask for Onirifalx bar, excluding dark lines/symbols."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m_black = (r <= 38) & (g <= 38) & (b <= 42)
    m_sky = (r >= 82) & (r <= 228) & (g >= 118) & (g <= 250) & (b >= 158) & ((b - r) >= 16) & ((b - g) >= 4)
    m_white = (r >= 200) & (g >= 210) & (b >= 220) & ((mx - mn) <= 35)
    return (~m_black) & (m_sky | m_white)


def _verdant_oath_bar_mask(frame_rgb):
    """Mask for Verdant Oath bar (emerald green center zone, brown/red-flash wood wings, & green glow borders)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    m_fish = (b >= 70) & (b <= 135) & ((b - r) >= 14) & ((b - g) >= 8) & (r < 95)
    m_green = (g >= 32) & (b <= 22) & ((g - r) >= 14) & ((g - b) >= 24)
    m_wing = (r >= 86) & (r <= 145) & (b >= 12) & (b <= 52) & ((r - g) >= 15) & ((r - b) >= 42)
    m_edge = (g >= 140) & (r >= 100) & (b <= 140) & ((g - b) >= 25)
    return (~m_fish) & (m_green | m_wing | m_edge)


def _blade_glorp_bar_mask(frame_rgb):
    """Mask for Blade of Glorp bar (normal bright lime, dark bronze/olive when outside/shrinking, & white laser core)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m_fish_in = (r >= 60) & (r <= 102) & (g >= 74) & (g <= 120) & (b >= 42) & (b <= 70) & ((g - b) >= 20) & ((g - r) <= 30)
    m_lime = (g >= 115) & ((g - b) >= 24) & (g >= r - 10)
    m_olive = (r >= 56) & (g >= 62) & (b >= 22) & (b <= 62) & ((g - b) >= 22) & ((r - b) >= 16)
    m_bronze = (r >= 58) & (r <= 115) & (g >= 42) & (g <= 82) & (b >= 18) & (b <= 52) & ((r - b) >= 22) & ((g - b) >= 14)
    m_laser = (r >= 205) & (g >= 210) & (b >= 180) & ((mx - mn) <= 65)
    return (~m_fish_in) & (m_lime | m_olive | m_bronze | m_laser)


def _halibut_harpoon_bar_mask(frame_rgb):
    """Indigo-purple bar mask for Halibut Harpoon, distinguishing it from the navy-blue track & black harpoon line."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    m_black = (r <= 38) & (g <= 38) & (b <= 42)
    m_bar = (
        (r >= 58) & (r <= 150) & (g >= 42) & (g <= 126) & (b >= 112) & (b <= 200)
        & ((r - g) >= 8) & ((b - r) >= 40) & ((b - g) >= 50)
    )
    return (~m_black) & m_bar


def _wishkeeper_bar_mask(frame_rgb):
    """Bright red pill mask for Santa's Wishkeeper, rejecting dark charcoal track, snow, and slate fish needle."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mx_gb = np.maximum(g, b)
    m_red = (r >= 135) & ((r - g) >= 65) & ((r - b) >= 55) & (r * 10 >= mx_gb * 14)
    m_dark_red = (r >= 85) & (g <= 55) & (b <= 60) & ((r - g) >= 48) & ((r - b) >= 42)
    return m_red | m_dark_red


def _yarncaster_bar_mask(frame_rgb):
    """Pastel rainbow bar mask for Nico's Yarncaster (pink left, baby blue center, peach/gold right)."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    m_pink = (r >= 200) & ((r - g) >= 50) & ((r - b) >= 40)
    m_blue = (b >= 210) & ((b - r) >= 35)
    m_gold = (r >= 205) & ((r - b) >= 50) & (g >= 180)
    return m_pink | m_blue | m_gold


def _detect_masked_bar_run(bar_frame, w, mask_fn, med_w=0, last_bar_l=None, last_bar_r=None, min_bar_w=16, max_bar_frac=0.72):
    """Generic bar run detector using color mask + gap-bridging + width/continuity scoring."""
    mask_bar = mask_fn(bar_frame)
    col_bar = np.sum(mask_bar, axis=0)
    bar_h = bar_frame.shape[0]
    min_col_h = max(2, min(5, bar_h // 4)) if bar_h >= 8 else 2
    raw_runs = find_row_runs(col_bar >= min_col_h, gap=2)
    if not raw_runs:
        return None, col_bar

    wide_runs = [r for r in raw_runs if (r[1] - r[0] + 1) >= 2]
    if wide_runs:
        raw_runs = wide_runs

    max_bridge_gap = max(10, int(round(w * 0.05)))
    wide_bridge_gap = max(46, int(round(w * 0.075)))
    max_bar_w = max(100, int(round(w * max_bar_frac)))
    bridged = [list(raw_runs[0])]
    for s, e in raw_runs[1:]:
        prev_s, prev_e = bridged[-1]
        gap_len = s - prev_e - 1
        span = e - prev_s + 1
        allow_gap = max_bridge_gap
        if med_w >= min_bar_w and span <= med_w * 1.12:
            allow_gap = wide_bridge_gap
        if gap_len <= allow_gap and span <= max_bar_w and (prev_e - prev_s + 1) >= 4 and (e - s + 1) >= 4:
            bridged[-1][1] = e
        else:
            bridged.append([s, e])

    candidates = []
    min_half_h = max(3, bar_h // 2)
    for s, e in bridged:
        rw = e - s + 1
        if rw > max_bar_w:
            continue
        mass = int(np.sum(col_bar[s:e + 1]))
        if bar_h > 4 and mass < max(4, int(rw * bar_h * 0.36)):
            continue
        if bar_h >= 8 and rw >= 12:
            solid_cols = int(np.sum(col_bar[s:e + 1] >= min_half_h))
            if solid_cols < max(4, int(rw * 0.38)):
                continue
        if (med_w >= min_bar_w and rw >= 8) or rw >= min_bar_w:
            candidates.append((s, e, rw, mass))

    if not candidates:
        return None, col_bar

    prev_c = ((last_bar_l + last_bar_r) / 2.0) if (last_bar_l is not None and last_bar_r is not None) else None

    def _score_cand(item):
        s, e, rw, mass = item
        score = float(mass)
        if med_w >= min_bar_w:
            w_diff = abs(rw - med_w)
            score -= w_diff * (20.0 if rw > med_w * 1.25 else 4.0)
        if prev_c is not None:
            score -= abs((s + e) / 2.0 - prev_c) * 3.0
        return score

    best = max(candidates, key=_score_cand)
    return (best[0], best[1]), col_bar


def _detect_sanguine_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Sanguine Spire fish slider (bright outline inside red bar, fallback COLOR_FISH / top chevron / outer slider)."""
    scan_frame = bar_frame[2:-2] if bar_frame.shape[0] >= 12 else bar_frame
    scan_h = scan_frame.shape[0]
    min_col_h = max(2, min(6, int(round(scan_h * 0.25))))
    max_fish_w = max(24, int(round(w * 0.045)))

    sr = scan_frame[:, :, 0].astype(np.int16)
    sg = scan_frame[:, :, 1].astype(np.int16)
    sb = scan_frame[:, :, 2].astype(np.int16)
    rim_m = (sr >= 45) & (sg >= 20) & (sb >= 20) & (np.abs(sg - sb) <= 22)
    fx = _select_best_fish_run(np.sum(rim_m, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_col_h, gap=2, max_run_w=max_fish_w)
    if fx >= 0:
        return True, fx

    ff, std_fx = _detect_standard_fish(bar_frame, w, last_fish_x=last_fish_x, allow_arrow_fallback=False)
    if ff:
        return True, std_fx

    if bar_left >= 0 and bar_right >= bar_left:
        out_red = _sanguine_bar_mask(scan_frame).copy()
        out_red[:, max(0, bar_left - 3):min(w, bar_right + 4)] = False
        fx_out = _select_best_fish_run(np.sum(out_red, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_col_h, gap=2, max_run_w=max_fish_w)
        if fx_out >= 0:
            return True, fx_out

    if band_top_abs >= 4:
        top_slice = frame_rgb[:max(2, band_top_abs - 1)]
        top_red = _sanguine_bar_mask(top_slice)
        fx_top = _select_best_fish_run(np.sum(top_red, axis=0), w, last_fish_x=last_fish_x, min_col_h=2, gap=2, max_run_w=max_fish_w)
        if fx_top >= 0:
            return True, fx_top

    return False, -1


def _detect_rainbow_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Rainbow Cluster fish (vertical white slider inside bar & floating rainbow fish icon above bar)."""
    scan_frame = bar_frame[2:-2] if bar_frame.shape[0] >= 12 else bar_frame
    scan_h = scan_frame.shape[0]
    min_col_h = max(2, min(6, int(round(scan_h * 0.25))))
    max_fish_w = max(24, int(round(w * 0.045)))

    sr = scan_frame[:, :, 0].astype(np.int16)
    sg = scan_frame[:, :, 1].astype(np.int16)
    sb = scan_frame[:, :, 2].astype(np.int16)
    smx = np.maximum(np.maximum(sr, sg), sb)
    smn = np.minimum(np.minimum(sr, sg), sb)
    white_slider = (smn >= 170) & ((smx - smn) <= 32)
    fx_w = _select_best_fish_run(np.sum(white_slider, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_col_h, gap=2, max_run_w=max_fish_w)
    if fx_w >= 0:
        return True, fx_w

    if band_top_abs >= 4:
        top_slice = frame_rgb[:max(2, band_top_abs - 1)]
        top_bright = np.max(top_slice, axis=2) >= 165
        min_top_h = max(2, top_slice.shape[0] // 5)
        fx_top = _select_best_fish_run(np.sum(top_bright, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_top_h, gap=2, max_run_w=max(28, int(round(w * 0.05))))
        if fx_top >= 0:
            return True, fx_top

    return _detect_standard_fish(bar_frame, w, last_fish_x=last_fish_x, allow_arrow_fallback=False)


def _detect_toxinburst_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Toxinburst fish slider (COLOR_FISH in bar/track + bounded upper scan when obscured by slash effects)."""
    ff, fx = _detect_standard_fish(bar_frame, w, last_fish_x=last_fish_x, allow_arrow_fallback=False)
    if not ff:
        h_f = frame_rgb.shape[0]
        if band_top_abs > 0 and h_f > 56:
            y0 = max(0, band_top_abs - 18)
            y1 = min(h_f, band_top_abs + bar_frame.shape[0] + 4)
            scan = frame_rgb[y0:y1] if (y1 - y0) >= 8 else frame_rgb[:max(28, h_f - 12)]
        else:
            scan = frame_rgb[:max(28, h_f - 12)] if h_f > 56 else frame_rgb
        ff, fx = _detect_standard_fish(scan, w, last_fish_x=last_fish_x, allow_arrow_fallback=False, require_contrast=True)
    return ff, fx


def _detect_fabulous_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Fabulous Rod pastel pink fish slider inside/outside bar & floating fish icon above the track."""
    scan = bar_frame[2:-2] if bar_frame.shape[0] >= 12 else bar_frame
    min_h = max(2, min(6, int(round(scan.shape[0] * 0.25))))
    max_w = max(24, int(round(w * 0.045)))
    r = scan[:, :, 0].astype(np.int16)
    g = scan[:, :, 1].astype(np.int16)
    b = scan[:, :, 2].astype(np.int16)
    m_pink = (r >= 185) & (g >= 145) & (g <= 216) & (b <= 234) & ((r - g) >= 24) & ((r - b) >= 8)
    fx = _select_best_fish_run(np.sum(m_pink, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=2, max_run_w=max_w)
    if fx >= 0:
        return True, fx
    if band_top_abs >= 4:
        top_slice = frame_rgb[:max(2, band_top_abs - 1)]
        tr, tg, tb = top_slice[:, :, 0].astype(np.int16), top_slice[:, :, 1].astype(np.int16), top_slice[:, :, 2].astype(np.int16)
        m_top = (tr >= 170) & (tg >= 135) & (tb >= 145) & ((tr - tg) >= 16)
        fx_top = _select_best_fish_run(
            np.sum(m_top, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(2, top_slice.shape[0] // 5), gap=2, max_run_w=max(28, int(round(w * 0.05)))
        )
        if fx_top >= 0:
            return True, fx_top
    return _detect_standard_fish(bar_frame, w, last_fish_x=last_fish_x, allow_arrow_fallback=False)


def _detect_evil_pitchfork_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Evil Pitchfork deep crimson vertical slider with orange overhead fish icon fallback."""
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    max_gb = np.maximum(g, b)
    m_crimson = (r >= 70) & (g <= 35) & (b <= 35) & ((r - max_gb) >= 40)
    min_h = max(3, bar_frame.shape[0] // 3)
    max_w = max(18, int(round(w * 0.03)))
    fx = _select_best_fish_run(np.sum(m_crimson, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=max_w)
    if fx >= 0:
        return True, fx
    if band_top_abs >= 4:
        top_slice = frame_rgb[:max(2, band_top_abs - 1)]
        tr = top_slice[:, :, 0].astype(np.int16)
        tg = top_slice[:, :, 1].astype(np.int16)
        tb = top_slice[:, :, 2].astype(np.int16)
        m_top = (tr >= 120) & ((tr - tb) >= 35) & ((tr - tg) >= 25) & (tg < 145) & (tb < 135)
        fx_top = _select_best_fish_run(
            np.sum(m_top, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(2, top_slice.shape[0] // 5), gap=2, max_run_w=max(24, int(round(w * 0.045)))
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1



def _detect_toxic_spire_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Toxic Spire fish slider as it shifts color over time (light blue-gray -> lavender -> dark purple)."""
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    m_fish = (b >= 115) & ((b - g) >= 16) & (r <= 165) & (((b - r) >= 12) | ((b - g) >= 48))
    min_h = max(3, bar_frame.shape[0] // 3)
    max_w = max(18, int(round(w * 0.03)))
    fx = _select_best_fish_run(np.sum(m_fish, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=max_w)
    if fx >= 0:
        return True, fx
    if band_top_abs >= 4:
        top_slice = frame_rgb[:max(2, band_top_abs - 1)]
        tr = top_slice[:, :, 0].astype(np.int16)
        tg = top_slice[:, :, 1].astype(np.int16)
        tb = top_slice[:, :, 2].astype(np.int16)
        m_top = (tb >= 115) & ((tb - tg) >= 14) & ((tb - tr) >= 12) & (tr <= 155)
        fx_top = _select_best_fish_run(
            np.sum(m_top, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(2, top_slice.shape[0] // 5), gap=2, max_run_w=max(24, int(round(w * 0.045)))
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1



def _detect_onirifalx_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Onirifalx pitch-black vertical line (rejecting small crescent symbols inside bar) + overhead black bird icon fallback."""
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    m_black = (r <= 32) & (g <= 32) & (b <= 38)
    min_h = max(8, int(round(bar_frame.shape[0] * 0.55)))
    max_w = max(16, int(round(w * 0.03)))
    fx = _select_best_fish_run(np.sum(m_black, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=max_w)
    if fx >= 0:
        return True, fx
    if band_top_abs >= 4:
        top_slice = frame_rgb[max(0, band_top_abs - 24):max(1, band_top_abs - 1)]
        tr = top_slice[:, :, 0].astype(np.int16)
        tg = top_slice[:, :, 1].astype(np.int16)
        tb = top_slice[:, :, 2].astype(np.int16)
        m_dove = (tr <= 36) & (tg <= 36) & (tb <= 42)
        fx_top = _select_best_fish_run(
            np.sum(m_dove, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(3, top_slice.shape[0] // 5), gap=2, max_run_w=max(24, int(round(w * 0.045)))
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1



def _detect_verdant_oath_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Verdant Oath blue-gray vertical slider with orange overhead icon fallback."""
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    m_slate = (b >= 68) & (b <= 145) & ((b - r) >= 12) & ((b - g) >= 6) & (r <= 105)
    min_h = max(6, int(round(bar_frame.shape[0] * 0.45)))
    max_w = max(16, int(round(w * 0.03)))
    fx = _select_best_fish_run(np.sum(m_slate, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=max_w)
    if fx >= 0:
        return True, fx
    if band_top_abs >= 4:
        top_slice = frame_rgb[max(0, band_top_abs - 22):max(1, band_top_abs - 1)]
        tr = top_slice[:, :, 0].astype(np.int16)
        tg = top_slice[:, :, 1].astype(np.int16)
        tb = top_slice[:, :, 2].astype(np.int16)
        m_orng = (tr >= 150) & ((tr - tb) >= 45) & ((tr - tg) >= 22)
        fx_top = _select_best_fish_run(
            np.sum(m_orng, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(2, top_slice.shape[0] // 5), gap=2, max_run_w=max(24, int(round(w * 0.045)))
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1



def _detect_blade_glorp_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Blade of Glorp fish slider (prioritizes dark notch inside lime bar to stay immune to black pets/shadows on track)."""
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    min_h = max(6, int(round(bar_frame.shape[0] * 0.42)))
    max_w = max(14, int(round(w * 0.025)))

    # 1. Prioritize dark notch inside player bar [bar_left..bar_right] (gap=3 bridges thin slash flashes)
    if bar_left >= 0 and bar_right >= bar_left:
        xl = max(0, int(bar_left) + 2)
        xr = min(w, int(bar_right) - 1)
        if xr > xl:
            col_in = np.zeros(w, dtype=np.int16)
            m_in = (r[:, xl:xr] <= 105) & (g[:, xl:xr] <= 122) & (b[:, xl:xr] >= 42) & (b[:, xl:xr] <= 72) & ((g[:, xl:xr] - b[:, xl:xr]) >= 14)
            col_in[xl:xr] = np.sum(m_in, axis=0)
            fx_in = _select_best_fish_run(col_in, w, last_fish_x=last_fish_x, min_col_h=min_h, gap=3, max_run_w=max_w)
            if fx_in >= 0:
                return True, fx_in

    # 2. Narrow dark line on track/bronze bar (cap max_run_w=12 to reject pet/rock silhouettes >= 15px)
    m_dark_line = (r <= 51) & (g <= 53) & (b <= 53)
    fx_dark = _select_best_fish_run(np.sum(m_dark_line, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=12)
    if fx_dark >= 0:
        return True, fx_dark

    # 3. Overhead orange/alien-green fish icon fallback just above track
    if band_top_abs >= 4:
        top_slice = frame_rgb[max(0, band_top_abs - 24):max(1, band_top_abs - 1)]
        tr = top_slice[:, :, 0].astype(np.int16)
        tg = top_slice[:, :, 1].astype(np.int16)
        tb = top_slice[:, :, 2].astype(np.int16)
        m_icon = ((tr >= 145) & ((tr - tb) >= 40) & ((tr - tg) >= 20)) | ((tg >= 135) & ((tg - tb) >= 28) & ((tg - tr) >= 8))
        fx_top = _select_best_fish_run(
            np.sum(m_icon, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(2, top_slice.shape[0] // 5), gap=2, max_run_w=max(24, int(round(w * 0.045)))
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1



def _detect_halibut_harpoon_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Halibut Harpoon vertical black harpoon line + overhead top-hat fish icon fallback."""
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    # Allow slight purple tint from anti-aliasing/motion blur over indigo bar (still rejects bar & track b>=112)
    m_harpoon = (r <= 52) & (g <= 50) & (b <= 72) & ((b - r) <= 28)
    col_h = np.sum(m_harpoon, axis=0)
    # Curved left/right frame borders (x<16 / x>w-17) require pure black to prevent false lock at x=12..14
    edge_pad = min(16, w // 12)
    if edge_pad > 0:
        m_strict = (r <= 22) & (g <= 22) & (b <= 26)
        strict_h = np.sum(m_strict, axis=0)
        strict_min_h = max(10, int(round(bar_frame.shape[0] * 0.78)))
        col_h[:edge_pad] = np.where(strict_h[:edge_pad] >= strict_min_h, col_h[:edge_pad], 0)
        col_h[w - edge_pad:] = np.where(strict_h[w - edge_pad:] >= strict_min_h, col_h[w - edge_pad:], 0)
    min_h = max(7, int(round(bar_frame.shape[0] * 0.50)))
    max_w = max(18, int(round(w * 0.03)))
    fx = _select_best_fish_run(col_h, w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=max_w)
    if fx >= 0:
        return True, fx

    if band_top_abs >= 4:
        top_slice = frame_rgb[max(0, band_top_abs - 24):max(1, band_top_abs - 2)]
        tr = top_slice[:, :, 0].astype(np.int16)
        tg = top_slice[:, :, 1].astype(np.int16)
        tb = top_slice[:, :, 2].astype(np.int16)
        m_hat_fish = ((tr <= 36) & (tg <= 36) & (tb <= 42)) | ((tr >= 150) & ((tr - tb) >= 42) & ((tr - tg) >= 16))
        fx_top = _select_best_fish_run(
            np.sum(m_hat_fish, axis=0), w, last_fish_x=last_fish_x,
            min_col_h=max(2, top_slice.shape[0] // 5), gap=2, max_run_w=max(24, int(round(w * 0.045)))
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1



def _detect_halibut_exclamation(frame_rgb, band_top_abs, w, h, fish_x=-1, last_excl_x=-1):
    """Detect Halibut Harpoon circular blue '!' harpoon barrage badge just above the track."""
    scale = max(0.5, float(w) / 762.0)
    if band_top_abs < int(round(18.0 * scale)) or h < int(round(36.0 * scale)):
        return -1

    s0 = max(0, int(band_top_abs) - int(round(80.0 * scale)))
    s1 = max(s0 + 1, int(band_top_abs) - int(round(2.0 * scale)))
    if (s1 - s0) < max(12, int(round(16.0 * scale))):
        return -1

    sub_search = frame_rgb[s0:s1]
    sr = sub_search[:, :, 0].astype(np.int16)
    sg = sub_search[:, :, 1].astype(np.int16)
    sb = sub_search[:, :, 2].astype(np.int16)
    m_blue = (sb >= 135) & ((sb - sr) >= 75) & ((sb - sg) >= 60) & (sr <= 110) & (sg <= 130)

    min_area = max(140, int(round(140.0 * scale * scale)))
    if int(np.sum(m_blue)) < min_area:
        return -1

    num, _, stats, centroids = cv2.connectedComponentsWithStats(m_blue.astype(np.uint8), connectivity=8)
    min_dim = max(14, int(round(16.0 * scale)))
    max_dim = max(44, int(round(54.0 * scale)))
    max_area = int(round(1850.0 * scale * scale))
    min_gap = max(2, int(round(2.0 * scale)))
    max_gap = max(48, int(round(52.0 * scale)))
    track_lock_r = max(60, int(round(85.0 * scale)))

    candidates = []
    for idx in range(1, num):
        x, y, bw, bh, area = (int(v) for v in stats[idx])
        if area < min_area or area > max_area:
            continue
        if bw < min_dim or bh < min_dim or bw > max_dim or bh > max_dim:
            continue
        aspect = max(float(bw) / float(bh), float(bh) / float(bw))
        if aspect > 1.75:
            continue
        if (float(area) / float(bw * bh)) < 0.36:
            continue

        abs_y0 = s0 + y
        abs_y1 = abs_y0 + bh - 1
        gap = int(band_top_abs) - abs_y1
        if gap < min_gap or gap > max_gap:
            continue

        # Verify dark '!' cutout inside the blue disc to reject uniform world VFX/auras
        sub = frame_rgb[abs_y0:abs_y1 + 1, x:x + bw]
        ix0, ix1 = max(0, int(bw * 0.22)), min(bw, int(bw * 0.78))
        iy0, iy1 = max(0, int(bh * 0.15)), min(bh, int(bh * 0.85))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inner = sub[iy0:iy1, ix0:ix1]
        inner_dark = int(np.sum((inner[:, :, 0] < 48) & (inner[:, :, 1] < 58) & (inner[:, :, 2] < 100)))
        if inner_dark < max(16, int(round(area * 0.045))):
            continue
        if inner_dark > int(round(bw * bh * 0.68)):
            continue

        cx = int(round(float(centroids[idx][0])))
        candidates.append((cx, area))

    if not candidates:
        return -1

    if last_excl_x >= 0:
        near = [c for c in candidates if abs(c[0] - last_excl_x) <= track_lock_r]
        if near:
            return min(near, key=lambda c: (abs(c[0] - last_excl_x), -c[1]))[0]

    best_cx, _ = max(candidates, key=lambda c: c[1])
    return best_cx


def _detect_yarncaster_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """
    Detect Nico's Yarncaster fish marker using the overhead pastel-pink / red-orange cat face
    head (immune to the white paw icon and slashes inside the bar), with vertical needle fallback.
    """
    scale = max(0.5, float(w) / 762.0)
    if band_top_abs >= int(round(12.0 * scale)) and frame_rgb is not None and frame_rgb.shape[0] > band_top_abs:
        hy0 = max(0, int(band_top_abs) - int(round(66.0 * scale)))
        hy1 = max(hy0 + 1, int(band_top_abs) - int(round(4.0 * scale)))
        if (hy1 - hy0) >= max(8, int(round(10.0 * scale))):
            h_roi = frame_rgb[hy0:hy1]
            hr = h_roi[:, :, 0].astype(np.int16)
            hg = h_roi[:, :, 1].astype(np.int16)
            hb = h_roi[:, :, 2].astype(np.int16)
            m_head = (hr >= 195) & ((hr - hg) >= 62) & ((hr - hb) >= 52)
            col_h = np.sum(m_head, axis=0)
            min_col_h = max(6, int(round(11.0 * scale)))
            min_rw = max(10, int(round(14.0 * scale)))
            # Measured cat head spans 22-45px at 1080p; capping at 52px rejects wide red cave props
            max_rw = max(42, int(round(52.0 * scale)))
            runs = [
                rn for rn in find_row_runs(col_h >= min_col_h, gap=2)
                if min_rw <= (rn[1] - rn[0] + 1) <= max_rw
            ]
            if runs:
                if last_fish_x >= 0:
                    best = min(runs, key=lambda rn: abs(((rn[0] + rn[1]) // 2) - last_fish_x))
                else:
                    # On initial lock, prefer a candidate backed by a vertical needle stem near track center
                    needle_cols = None
                    if bar_frame is not None and bar_frame.shape[0] >= 6:
                        nr = bar_frame[:, :, 0].astype(np.int16)
                        ng = bar_frame[:, :, 1].astype(np.int16)
                        nb = bar_frame[:, :, 2].astype(np.int16)
                        needle_cols = np.sum((nr >= 200) & ((nr - ng) >= 35) & ((nr - nb) >= 25), axis=0)
                    ref_c = (bar_left + bar_right) // 2 if bar_right > bar_left >= 0 else (w // 2)
                    pad_n = max(6, int(round(8.0 * scale)))

                    def _init_score(rn):
                        cx = (rn[0] + rn[1]) // 2
                        mass = float(np.sum(col_h[rn[0]:rn[1] + 1]))
                        stem = float(np.max(needle_cols[max(0, cx - pad_n):min(w, cx + pad_n + 1)])) if needle_cols is not None else 0.0
                        return stem * 40.0 + mass * 0.2 - abs(cx - ref_c) * 3.0

                    best = max(runs, key=_init_score)
                return True, (best[0] + best[1]) // 2

    # Fallback: narrow pink/red vertical needle inside bar interior (for headless crops)
    if bar_frame is not None and bar_frame.shape[0] >= 8:
        ih = bar_frame.shape[0]
        interior = bar_frame[min(4, ih // 6):max(min(4, ih // 6) + 1, ih - min(4, ih // 6))]
        r = interior[:, :, 0].astype(np.int16)
        g = interior[:, :, 1].astype(np.int16)
        b = interior[:, :, 2].astype(np.int16)
        m_needle = (r >= 205) & ((r - g) >= 42) & ((r - b) >= 32)
        col_n = np.sum(m_needle, axis=0)
        if bar_left > 14 and bar_left + 12 < w:
            # Suppress the bar's bright pink rounded left cap
            col_n[max(0, bar_left - 2):min(w, bar_left + 14)] = 0
        min_nh = max(6, int(round(interior.shape[0] * 0.50)))
        max_nw = max(18, int(round(w * 0.032)))
        fx = _select_best_fish_run(col_n, w, last_fish_x=last_fish_x, min_col_h=min_nh, gap=1, max_run_w=max_nw)
        if fx >= 0:
            return True, fx
    return False, -1


def detect_yarncaster_bar(frame_rgb, min_bar_w=60, med_w=0, last_bar_l=None, last_bar_r=None):
    """
    Locate Nico's Yarncaster pastel rainbow pill [y0, y1, bar_left, bar_right] using its
    opaque top/bottom pastel borders, full-height bright gradient fill, low vertical variance
    (excluding translucent fish/tracks/mushrooms), and mandatory pink->blue->gold tricolor check.
    """
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
        return None
    h, w = frame_rgb.shape[:2]
    if h < 20 or w < 120:
        return None
    scale = max(0.5, float(w) / 762.0)

    m_sat = _yarncaster_bar_mask(frame_rgb)
    row_sat = np.sum(m_sat, axis=1)
    min_row_sat = max(48, int(round(w * 0.11)))
    min_band_h = max(16, int(round(20.0 * scale)))
    runs = [rn for rn in find_row_runs(row_sat >= min_row_sat, gap=2) if (rn[1] - rn[0] + 1) >= min_band_h]
    if not runs:
        return None
    y0, y1 = max(runs, key=lambda rn: (rn[1] - rn[0], int(np.sum(row_sat[rn[0]:rn[1] + 1]))))
    max_bh = int(round(56.0 * scale))
    if (y1 - y0 + 1) > max_bh:
        y1 = y0 + max_bh - 1
    bh = y1 - y0 + 1

    top_rows = max(1, min(4, bh // 8))
    bot_rows = max(1, min(4, bh // 8))
    pad_s = max(top_rows + 2, int(round(6.0 * scale)))

    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    bright_pastel = (mn >= 135) & (mx >= 205) & ((r + g + b) >= 525)

    top_min_m = np.mean(mn[y0:y0 + top_rows], axis=0)
    bot_min_m = np.mean(mn[y1 - bot_rows + 1:y1 + 1], axis=0)
    top_ok = top_min_m >= 150
    bot_ok = bot_min_m >= 150
    interior = frame_rgb[y0 + top_rows:max(y0 + top_rows + 1, y1 - bot_rows + 1)]
    int_br = bright_pastel[y0 + top_rows:max(y0 + top_rows + 1, y1 - bot_rows + 1)]
    int_ok = np.sum(int_br, axis=0) >= max(4, int(round(int_br.shape[0] * 0.72)))

    if bh >= pad_s * 2 + 6:
        core = frame_rgb[y0 + pad_s:y1 - pad_s + 1].astype(np.float32)
        int_std = np.mean(np.std(core, axis=0), axis=1)
        # Reject semi-transparent glowing fish sprites / track overlays (std >= 14)
        opaque_ok = int_std <= 7.0
    else:
        core = interior.astype(np.float32)
        opaque_ok = np.ones(w, dtype=bool)

    solid_col = top_ok & bot_ok & int_ok & opaque_ok
    # Gap only needs to clear the centered white paw icon + optional overlapping needle (~48-60px),
    # preventing distant needles or background mushrooms from ever bridging into the bar.
    c_runs = find_row_runs(solid_col, gap=max(46, int(round(60.0 * scale))))
    if len(c_runs) > 1:
        # When paw + diagonal bite slash widen the central non-uniform gap up to ~75-90px,
        # top/bottom pastel borders & fill remain intact across the center whereas dark track does not.
        bridge_mask = top_ok & bot_ok & int_ok
        max_slash_gap = max(72, int(round(96.0 * scale)))
        merged = [list(c_runs[0])]
        for s, e in c_runs[1:]:
            pe = merged[-1][1]
            if (s - pe - 1) <= max_slash_gap and float(np.mean(bridge_mask[pe + 1:s])) >= 0.65:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        c_runs = [tuple(rn) for rn in merged]
    min_w = max(min_bar_w, int(round(w * 0.18)))
    max_w = int(round(w * 0.72))

    med_col = np.median(core, axis=0)
    top_mean = np.mean(frame_rgb[y0:y0 + top_rows], axis=(0, 2))
    bot_mean = np.mean(frame_rgb[y1 - bot_rows + 1:y1 + 1], axis=(0, 2))
    edge_b_ok = (top_min_m >= 130) & (bot_min_m >= 130) & (top_mean >= 165) & (bot_mean >= 165)
    pink_cap = edge_b_ok & (med_col[:, 0] >= 220) & ((med_col[:, 0] - med_col[:, 1]) >= 48)
    gold_cap = edge_b_ok & (med_col[:, 0] >= 220) & ((med_col[:, 0] - med_col[:, 2]) >= 45) & (med_col[:, 1] >= 180)
    cream_cap = (
        top_ok & bot_ok & int_ok
        & (med_col[:, 0] >= 235)
        & (np.minimum(np.minimum(med_col[:, 0], med_col[:, 1]), med_col[:, 2]) >= 180)
    )

    def _is_cap_col(x, want_pink):
        c = med_col[x]
        cmin = min(c[0], c[1], c[2])
        is_cream = (cmin >= 180) and (max(c[0], c[1], c[2]) >= 235) and ((c[0] + c[1] + c[2]) >= 620)
        if want_pink:
            return bool(is_cream or (c[0] >= 220 and (c[0] - c[1]) >= 48))
        return bool(is_cream or (c[0] >= 220 and (c[0] - c[2]) >= 45 and c[1] >= 180))

    extended = []
    max_ext = max(48, int(round(64.0 * scale)))
    for s, e in c_runs:
        if (e - s + 1) < int(round(min_w * 0.65)):
            continue
        bl_x, br_x = s, e
        while bl_x < br_x - 30 and not _is_cap_col(bl_x, want_pink=True):
            bl_x += 1
        while br_x > bl_x + 30 and not _is_cap_col(br_x, want_pink=False):
            br_x -= 1
        for _ in range(max_ext):
            if bl_x > 0 and (pink_cap[bl_x - 1] or (s - bl_x < 4 and cream_cap[bl_x - 1])):
                bl_x -= 1
            else:
                break
        for _ in range(max_ext):
            if br_x + 1 < w and (gold_cap[br_x + 1] or (br_x - e < 4 and cream_cap[br_x + 1])):
                br_x += 1
            else:
                break
        if min_w <= (br_x - bl_x + 1) <= max_w:
            extended.append([bl_x, br_x])

    if not extended:
        return None

    # Mandatory pink -> baby-blue -> peach/gold tricolor signature rejects text, wood, mushrooms, & snow
    def _is_tricolor(bl_c, br_c):
        bw_c = br_c - bl_c + 1
        if bw_c < 90:
            return False
        s0 = bl_c + max(2, int(bw_c * 0.03))
        s1 = bl_c + int(bw_c * 0.33)
        s2 = bl_c + int(bw_c * 0.67)
        s3 = br_c - max(2, int(bw_c * 0.03))
        if s1 <= s0 + 4 or s2 <= s1 + 4 or s3 <= s2 + 4:
            return False
        m_l = interior[:, s0:s1].mean(axis=(0, 1))
        m_m = interior[:, s1:s2].mean(axis=(0, 1))
        m_r = interior[:, s2:s3].mean(axis=(0, 1))
        ok_l = (m_l[0] >= 188.0) and ((m_l[0] - m_l[1]) >= 26.0) and ((m_l[0] - m_l[2]) >= 14.0)
        ok_m = (m_m[2] >= 185.0) and ((m_m[2] - m_m[0]) >= 12.0)
        ok_r = (m_r[0] >= 188.0) and ((m_r[0] - m_r[2]) >= 20.0) and (m_r[1] >= 168.0)
        return bool(ok_l and ok_m and ok_r)

    tri_valid = [rn for rn in extended if _is_tricolor(rn[0], rn[1])]
    if not tri_valid:
        return None

    if last_bar_l is not None and last_bar_r is not None:
        last_c = (last_bar_l + last_bar_r) / 2.0
        bl, br = min(tri_valid, key=lambda rn: abs(((rn[0] + rn[1]) / 2.0) - last_c) - (rn[1] - rn[0]) * 0.25)
    else:
        bl, br = max(tri_valid, key=lambda rn: rn[1] - rn[0])

    raw_w = br - bl + 1
    if med_w >= min_w and raw_w > int(round(med_w * 1.15)):
        if last_bar_l is not None and last_bar_r is not None:
            if abs(bl - last_bar_l) <= abs(br - last_bar_r):
                br = min(w - 1, bl + med_w - 1)
            else:
                bl = max(0, br - med_w + 1)
    return (y0, y1, bl, br)


def _detect_wishkeeper_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """Detect Santa's Wishkeeper slate-blue vertical fish needle (with standard fish fallback)."""
    scan_frame = bar_frame[2:-2] if bar_frame.shape[0] >= 12 else bar_frame
    r = scan_frame[:, :, 0].astype(np.int16)
    g = scan_frame[:, :, 1].astype(np.int16)
    b = scan_frame[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    # Verified live over both dark charcoal track [48,53,58] and red bar [219,45,54]
    m_slate = (
        (r >= 55) & (r <= 145) & (g >= 62) & (g <= 150) & (b >= 70) & (b <= 165)
        & ((mx - mn) <= 34) & ((b - r) >= 5)
    )
    min_h = max(4, int(round(scan_frame.shape[0] * 0.45)))
    max_w = max(20, int(round(w * 0.032)))
    fx = _select_best_fish_run(np.sum(m_slate, axis=0), w, last_fish_x=last_fish_x, min_col_h=min_h, gap=1, max_run_w=max_w)
    if fx >= 0:
        return True, fx

    ff, std_fx = _detect_standard_fish(bar_frame, w, last_fish_x=last_fish_x, allow_arrow_fallback=False, require_contrast=True)
    if ff:
        return True, std_fx
    return False, -1


class WishkeeperGiftTracker:
    """
    Ultra-lightweight motion + HSV tracker for Santa's Wishkeeper airborne presents.
    Operates strictly on the sky band above the resting sack/presents (4x downsampled, uint8)
    and requires genuine vertical displacement (|dy| >= 20px, |vy| >= 220 px/s) so static or
    gently swaying avatars, rods, rocks, and unlaunched gifts never trigger false events.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._bg = None
        self._tracks = []  # dicts: id, x, y, y0, y_min, vx, vy, dir ('up'|'down'|'?'), last_t, age
        self._next_id = 1
        self._hold_drop_x = -1
        self._hold_drop_until = 0.0
        self._last_t = None

    def update(self, sky_rgb, now=None, full_w=762):
        import time as _time
        if now is None:
            now = _time.perf_counter()
        if sky_rgb is None or sky_rgb.size == 0 or len(sky_rgb.shape) < 3:
            return {"gifts_up": [], "gifts_down": [], "gift_airborne": False, "gift_drop_x": -1}

        sh, sw = sky_rgb.shape[:2]
        if sh < 24 or sw < 60:
            return {"gifts_up": [], "gifts_down": [], "gift_airborne": False, "gift_drop_x": -1}

        # 4x downsample (~190x74) keeps 58x58px gifts crisp (~14x14px) at <1 ms/frame CPU cost
        dw = max(48, sw // 4)
        dh = max(24, sh // 4)
        small = cv2.resize(sky_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        sx = float(sw) / float(dw)
        sy = float(sh) / float(dh)
        scale = max(0.5, float(full_w) / 762.0)

        if self._bg is None or self._bg.shape != small.shape:
            self._bg = small.astype(np.float32)
            self._last_t = now
            return {"gifts_up": [], "gifts_down": [], "gift_airborne": False, "gift_drop_x": -1}

        dt = max(0.008, min(0.35, now - (self._last_t or now)))
        self._last_t = now

        # Fast uint8 diff against slow EMA background + vivid gift color filter
        bg_u8 = self._bg.astype(np.uint8)
        diff_bgr = cv2.absdiff(small, bg_u8)
        diff_max = cv2.max(cv2.max(diff_bgr[:, :, 0], diff_bgr[:, :, 1]), diff_bgr[:, :, 2])
        moving = diff_max >= 32
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        vivid = (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 100)
        mask = (moving & vivid).astype(np.uint8)

        # Time-normalized EMA background update so behavior matches across 30 FPS and 160+ FPS loops
        bg_alpha = min(0.12, max(0.012, dt * 0.9))
        cv2.accumulateWeighted(small, self._bg, bg_alpha)

        # Real 1080p gift box (~48-62px) -> ~12-16px box at 4x downsample (area ~60-360px)
        min_dim = max(4, int(round(6.0 * scale)))
        max_dim = max(18, int(round(26.0 * scale)))
        min_area = max(18, int(round(36.0 * scale * scale)))
        max_area = int(round(420.0 * scale * scale))

        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dets = []
        for k in range(1, num):
            bw = int(stats[k, cv2.CC_STAT_WIDTH])
            bh = int(stats[k, cv2.CC_STAT_HEIGHT])
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            if bw < min_dim or bh < min_dim or bw > max_dim or bh > max_dim:
                continue
            aspect = max(float(bw) / float(bh), float(bh) / float(bw))
            if aspect > 2.35:
                continue
            if (float(area) / float(bw * bh)) < 0.28:
                continue
            cx_full = float(centroids[k][0]) * sx
            cy_full = float(centroids[k][1]) * sy
            dets.append((cx_full, cy_full, area))

        # Match detections to active tracks (full-res coordinates)
        max_dist = max(48.0 * scale, min(320.0 * scale, 2400.0 * scale * dt))
        min_disp_y = 20.0 * scale
        min_vy = 320.0 * scale
        top_entry_y = 140.0 * scale
        sky_gap_est = 56.0 * scale
        y_land = float(sh) + sky_gap_est
        used_dets = set()
        new_tracks = []
        for tr in self._tracks:
            if (now - tr["last_t"]) > 0.24:
                continue
            best_i, best_d = -1, max_dist
            for i, (dx, dy, _) in enumerate(dets):
                if i in used_dets:
                    continue
                dist = float(np.hypot(dx - tr["x"], dy - tr["y"]))
                if dist < best_d:
                    best_d = dist
                    best_i = i
            if best_i >= 0:
                used_dets.add(best_i)
                nx, ny, _ = dets[best_i]
                moved = (abs(nx - tr["x"]) >= 1.0) or (abs(ny - tr["y"]) >= 1.0)
                if moved:
                    dt_tr = max(0.008, now - tr.get("last_move_t", tr["last_t"]))
                    inst_vx = (nx - tr["x"]) / dt_tr
                    inst_vy = (ny - tr["y"]) / dt_tr
                    vx = inst_vx if tr["age"] <= 1 else (0.65 * inst_vx + 0.35 * tr["vx"])
                    vy = inst_vy if tr["vy"] == 0.0 else (0.72 * inst_vy + 0.28 * tr["vy"])
                    last_move_t = now
                else:
                    # Ignore duplicate 60Hz frames so vx/vy do not decay toward zero mid-flight
                    vx = tr["vx"]
                    vy = tr["vy"]
                    last_move_t = tr.get("last_move_t", tr["last_t"])
                y_min = min(tr["y_min"], ny)
                disp_y = ny - tr["y0"]
                drop_from_apex = ny - y_min
                if disp_y <= -min_disp_y and vy <= -min_vy:
                    dlabel = "up"
                elif (
                    (tr["dir"] == "up" and drop_from_apex >= 10.0 * scale and vy >= 160.0 * scale)
                    or (tr["y0"] <= top_entry_y and disp_y >= 12.0 * scale and vy >= 260.0 * scale)
                    or (drop_from_apex >= min_disp_y and vy >= min_vy)
                ):
                    dlabel = "down"
                else:
                    dlabel = tr["dir"]
                tr.update({
                    "x": nx, "y": ny, "y_min": y_min,
                    "vx": vx, "vy": vy, "dir": dlabel,
                    "last_t": now, "last_move_t": last_move_t, "age": tr["age"] + 1,
                })
                new_tracks.append(tr)
            elif (now - tr["last_t"]) <= 0.06 and tr["dir"] in ("up", "down"):
                new_tracks.append(tr)

        for i, (dx, dy, _) in enumerate(dets):
            if i in used_dets:
                continue
            new_tracks.append({
                "id": self._next_id,
                "x": dx, "y": dy, "y0": dy, "y_min": dy,
                "vx": 0.0, "vy": 0.0,
                "dir": "?", "last_t": now, "last_move_t": now, "age": 1,
            })
            self._next_id += 1

        self._tracks = new_tracks

        gifts_up = []
        gifts_down = []
        max_vx_clamp = 650.0 * scale
        for tr in self._tracks:
            if tr["dir"] not in ("up", "down"):
                continue
            entry = {"x": int(round(tr["x"])), "y": int(round(tr["y"])), "vy": round(tr["vy"], 1)}
            if tr["dir"] == "up":
                gifts_up.append(entry)
            else:
                # Predict landing X from horizontal drift so steering aims ahead of diagonal arcs
                vx_c = max(-max_vx_clamp, min(max_vx_clamp, float(tr["vx"]))) if tr["age"] >= 2 else 0.0
                vy_eff = max(260.0 * scale, float(tr["vy"]))
                t_rem = max(0.0, min(0.55, (y_land - float(tr["y"])) / vy_eff))
                land_x = max(0.0, min(float(full_w - 1), float(tr["x"]) + vx_c * t_rem))
                entry["vx"] = round(vx_c, 1)
                entry["land_x"] = int(round(land_x))
                gifts_down.append(entry)

        drop_x = -1
        if gifts_down:
            lowest = max(gifts_down, key=lambda g: g["y"])
            drop_x = int(lowest.get("land_x", lowest["x"]))
            self._hold_drop_x = drop_x
            self._hold_drop_until = now + 0.14
        elif now <= self._hold_drop_until and self._hold_drop_x >= 0:
            drop_x = int(self._hold_drop_x)

        return {
            "gifts_up": gifts_up,
            "gifts_down": gifts_down,
            "gift_airborne": bool(gifts_up or gifts_down or drop_x >= 0),
            "gift_drop_x": drop_x,
        }


def _igneous_bar_mask(frame_rgb):
    """Mask for Igneous Rupturer bar: neutral standard white or magma spire orange/peach flashes."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    white_base = (r >= 200) & (g >= 200) & (b >= 200) & ((cmax - cmin) <= 24)
    molten_flash = (r >= 208) & (g >= 115) & (b >= 35) & (r >= g - 5) & (g >= b - 10) & ((r - b) <= 220)
    return ((white_base | molten_flash).astype(np.uint8)) * 255


def _igneous_translucent_mask(frame_rgb):
    """Mask for warm translucent bar (olive-gray/copper) when the fish leaves the Igneous Rupturer bar."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    m_warm = (r >= 68) & (r <= 165) & (g >= 50) & (g <= 145) & (b >= 40) & (b <= 125) & (r >= g - 8) & (g >= b - 10)
    return (m_warm.astype(np.uint8)) * 255


def _requiem_bar_mask(frame_rgb):
    """Emerald-teal bar mask for Requiem's dark-centered emerald pill bar."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    return (g >= 85) & ((g - r) >= 35) & (b >= 55)


def _detect_requiem_fish(bar_frame, frame_rgb, w, bar_left, bar_right, last_fish_x=-1, band_top_abs=0):
    """
    Detect Requiem's dark emerald pill needle via its protruding top emerald outline cap
    above the bar rim (rejects internal left/right black arrows), dark-track vertical stem
    outside the bar, and overhead diagonal teal fish icon fallback.
    """
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
        return False, -1
    h, fw = frame_rgb.shape[:2]
    scale = max(0.5, float(w) / 762.0)
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)

    bh = bar_frame.shape[0] if (bar_frame is not None and bar_frame.shape[0] >= 12) else max(24, int(round(44.0 * scale)))
    y0 = max(0, int(band_top_abs))
    y1 = min(h - 1, y0 + bh - 1)

    c0 = max(0, y0 - max(4, int(round(11.0 * scale))))
    c1 = max(0, y0 - max(2, int(round(2.0 * scale))))
    cap_ok = np.zeros(fw, dtype=bool)
    if c1 > c0:
        cap_em = ((g[c0:c1] - r[c0:c1]) >= 34) & (g[c0:c1] >= 90)
        min_cap_rows = 2 if (c1 - c0) >= 3 else 1
        cap_ok = np.sum(cap_em, axis=0) >= min_cap_rows

    in_mask = np.zeros(fw, dtype=bool)
    if bar_right >= bar_left >= 0:
        pad_edge = max(4, int(round(6.0 * scale)))
        in_mask[max(0, bar_left - pad_edge):min(fw, bar_right + pad_edge + 1)] = True

    out_sig = np.zeros(fw, dtype=bool)
    if y1 >= y0:
        out_em = (g[y0:y1 + 1] >= 65) & ((g[y0:y1 + 1] - r[y0:y1 + 1]) >= 22)
        out_sig = (~in_mask) & (np.sum(out_em, axis=0) >= max(4, int(round(bh * 0.45))))

    sig = cap_ok | out_sig
    # Suppress extreme rounded corners where outer pill blur grazes y0-2
    if bar_right >= bar_left >= 0:
        corner_r = max(3, int(round(5.0 * scale)))
        sig[max(0, bar_left - 3):min(fw, bar_left + corner_r)] = False
        sig[max(0, bar_right - corner_r):min(fw, bar_right + 4)] = False

    n_runs = [
        rn for rn in find_row_runs(sig, gap=max(8, int(round(12.0 * scale))))
        if 2 <= (rn[1] - rn[0] + 1) <= max(20, int(round(26.0 * scale)))
    ]
    if n_runs:
        if last_fish_x >= 0:
            best = min(n_runs, key=lambda rn: abs(((rn[0] + rn[1]) // 2) - last_fish_x))
        else:
            bc = (bar_left + bar_right) / 2.0 if bar_right > bar_left >= 0 else (fw / 2.0)
            best = max(
                n_runs,
                key=lambda rn: int(np.sum(cap_ok[rn[0]:rn[1] + 1])) * 50 - abs(((rn[0] + rn[1]) / 2.0) - bc),
            )
        return True, (best[0] + best[1]) // 2

    if y0 >= int(round(12.0 * scale)):
        hy0 = max(0, y0 - int(round(36.0 * scale)))
        hy1 = max(hy0 + 1, y0 - int(round(3.0 * scale)))
        th = np.sum((g[hy0:hy1] - r[hy0:hy1] >= 18) & (g[hy0:hy1] >= 70), axis=0)
        fx_top = _select_best_fish_run(
            th, fw, last_fish_x=last_fish_x,
            min_col_h=max(4, (hy1 - hy0) // 4),
            gap=2,
            max_run_w=max(20, int(round(38.0 * scale))),
        )
        if fx_top >= 0:
            return True, fx_top
    return False, -1


def detect_requiem_bar(frame_rgb, min_bar_w=60, med_w=0, last_bar_l=None, last_bar_r=None):
    """
    Locate Requiem's emerald-bordered dark-centered bar [y0, y1, bar_left, bar_right],
    bridging the internal left/right black arrow symbols cleanly while rejecting lower progress flares.
    """
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
        return None
    h, w = frame_rgb.shape[:2]
    if h < 20 or w < 120:
        return None
    scale = max(0.5, float(w) / 762.0)

    m_em = _requiem_bar_mask(frame_rgb)
    row_em = np.sum(m_em, axis=1)
    min_row_em = max(48, int(round(w * 0.11)))
    min_band_h = max(16, int(round(20.0 * scale)))
    runs = [rn for rn in find_row_runs(row_em >= min_row_em, gap=1) if (rn[1] - rn[0] + 1) >= min_band_h]
    if not runs:
        return None
    y0, y1 = max(runs, key=lambda rn: (rn[1] - rn[0], int(np.sum(row_em[rn[0]:rn[1] + 1]))))
    max_bh = int(round(52.0 * scale))
    if (y1 - y0 + 1) > max_bh:
        y1 = y0 + max_bh - 1
    bh = y1 - y0 + 1

    col_em = np.sum(m_em[y0:y1 + 1], axis=0)
    min_col_em = max(4, int(round(bh * 0.14)))
    arrow_gap = max(24, int(round(36.0 * scale)))
    min_w = max(min_bar_w, int(round(w * 0.14)))
    max_w = int(round(w * 0.80))
    cands = [
        rn for rn in find_row_runs(col_em >= min_col_em, gap=arrow_gap)
        if min_w <= (rn[1] - rn[0] + 1) <= max_w
    ]
    if not cands:
        return None

    if last_bar_l is not None and last_bar_r is not None:
        last_c = (last_bar_l + last_bar_r) / 2.0
        bl, br = min(cands, key=lambda rn: abs(((rn[0] + rn[1]) / 2.0) - last_c) - (rn[1] - rn[0]) * 0.25)
    else:
        bl, br = max(cands, key=lambda rn: rn[1] - rn[0])

    raw_w = br - bl + 1
    if med_w >= min_w and raw_w > int(round(med_w * 1.15)):
        if last_bar_l is not None and last_bar_r is not None:
            if abs(bl - last_bar_l) <= abs(br - last_bar_r):
                br = min(w - 1, bl + med_w - 1)
            else:
                bl = max(0, br - med_w + 1)
    return (y0, y1, bl, br)



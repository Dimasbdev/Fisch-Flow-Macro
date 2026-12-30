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
    m_trans = (r >= 78) & (r <= 148) & (g >= 52) & (g <= 142) & (b >= 45) & (b <= 138) & ((r - g) <= 36) & ((b - r) <= 18) & ((g - b) <= 28)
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



"""Bar and fish detection for standard fishing rods."""

import cv2
import numpy as np
from fischflow.core import config
from .common import find_row_runs, _select_best_fish_run, _neutral_white_mask

def _detect_standard_bar(bar_frame, w, med_w=0, last_bar_l=None, last_bar_r=None, min_bar_w=20, bar_mask_fn=None):
    """
    Detect a bright/white bar run on the bar strip without stretching toward distant noise
    or chromatic backgrounds such as snow or water.
    Returns (best_run: (l, r) | None, col_bar).
    """
    if bar_mask_fn is not None:
        mask_neutral = bar_mask_fn(bar_frame)
        mask_bar = mask_neutral
    else:
        lower_bar = np.clip(np.array(config.COLOR_BAR) - config.COLOR_BAR_TOLERANCE, 0, 255)
        upper_bar = np.clip(np.array(config.COLOR_BAR) + config.COLOR_BAR_TOLERANCE, 0, 255)
        mask_bar = cv2.inRange(bar_frame, lower_bar, upper_bar)

        # Achromatic filter (true white bar has R~=G~=B; bluish snow/water has high chroma)
        mask_neutral = _neutral_white_mask(bar_frame, mask_bar, 22)
    col_bar = np.sum(mask_neutral > 0, axis=0)

    bar_h = bar_frame.shape[0]
    min_col_h = max(2, min(6, bar_h // 4))
    raw_runs = find_row_runs(col_bar >= min_col_h, gap=2)
    if not raw_runs:
        col_bar_raw = np.sum(mask_bar > 0, axis=0)
        raw_runs = find_row_runs(col_bar_raw >= min_col_h, gap=2)
        if not raw_runs and bar_h < 12:
            raw_runs = find_row_runs(col_bar_raw >= 2, gap=2)
        if raw_runs:
            col_bar = col_bar_raw

    if not raw_runs:
        return None, col_bar

    max_bridge_gap = max(8, int(round(w * 0.05)))
    max_bar_w = max(100, int(w * 0.88))

    # Build candidates by bridging the dark fish notch only across plausible runs, never distant specks
    bridged = [list(raw_runs[0])]
    for s, e in raw_runs[1:]:
        prev_s, prev_e = bridged[-1]
        gap_len = s - prev_e - 1
        span = e - prev_s + 1
        prev_w = prev_e - prev_s + 1
        cur_w = e - s + 1
        span_matches_med = (med_w >= min_bar_w and abs(span - med_w) <= max(18, int(round(med_w * 0.22))))
        edge_notch = (
            gap_len <= max(14, int(round(w * 0.02)))
            and ((prev_w >= 2 and cur_w >= 20) or (prev_w >= 20 and cur_w >= 2))
        )
        if gap_len <= max_bridge_gap and span <= max_bar_w and (span_matches_med or (prev_w >= 6 and cur_w >= 6) or edge_notch):
            bridged[-1][1] = e
        else:
            bridged.append([s, e])
    runs_bar = [(r[0], r[1]) for r in bridged]

    # Filter candidates by vertical density and maximum bar width
    candidates = []
    for s, e in runs_bar:
        rw = e - s + 1
        if rw > max_bar_w:
            continue
        mass = int(np.sum(col_bar[s:e + 1]))
        if bar_h > 4 and mass < max(4, int(rw * bar_h * 0.20)):
            continue
        if med_w >= min_bar_w:
            if rw >= 8:
                candidates.append((s, e, rw, mass))
        else:
            if rw >= min_bar_w:
                candidates.append((s, e, rw, mass))

    if not candidates:
        return None, col_bar

    prev_c = ((last_bar_l + last_bar_r) / 2.0) if (last_bar_l is not None and last_bar_r is not None) else None

    def _score_bar(item):
        s, e, rw, mass = item
        score = float(mass)
        if med_w >= min_bar_w:
            w_diff = abs(rw - med_w)
            # Heavily penalize candidates much wider or narrower than the known bar width
            if rw > med_w * 1.25:
                score -= w_diff * 20.0
            else:
                score -= w_diff * 4.0
        if prev_c is not None:
            c = (s + e) / 2.0
            score -= abs(c - prev_c) * 3.0
        return score

    best = max(candidates, key=_score_bar)
    return (best[0], best[1]), col_bar


def _contrast_filter_mask(scan_frame, mask, min_diff=20):
    """Reject flat background regions (e.g. rocks matching COLOR_FISH) lacking sharp left/right edges."""
    sh, sw = scan_frame.shape[:2]
    dx = max(10, min(18, int(round(sw * 0.018))))
    if sw <= dx * 2 + 2:
        return mask
    sf = scan_frame.astype(np.int16)
    diff_l = np.max(np.abs(sf[:, dx:] - sf[:, :-dx]), axis=2) >= min_diff
    diff_r = np.max(np.abs(sf[:, :-dx] - sf[:, dx:]), axis=2) >= min_diff
    contrast = np.zeros((sh, sw), dtype=bool)
    contrast[:, dx:sw - dx] = diff_l[:, :sw - 2 * dx] & diff_r[:, dx:sw - dx]
    contrast[:, :dx] = diff_r[:, :dx]
    contrast[:, sw - dx:] = diff_l[:, sw - 2 * dx:]
    return np.where(contrast, mask, 0).astype(np.uint8)


def _detect_standard_fish(bar_frame, w, last_fish_x=-1, allow_arrow_fallback=True, require_contrast=False):
    """
    Detect standard fish line X position (COLOR_FISH) or arrow fallback (COLOR_ARROW)
    using narrow vertical runs & last_fish_x continuity (rejecting wide track border lines).
    Returns (fish_found: bool, fish_x: int).
    """
    bar_h = bar_frame.shape[0]
    # Trim top/bottom edges when strip height allows so horizontal track/rock lines are ignored
    if bar_h >= 24:
        scan_frame = bar_frame[3:-3]
    elif bar_h >= 18:
        scan_frame = bar_frame[2:-2]
    else:
        scan_frame = bar_frame
    scan_h = scan_frame.shape[0]
    min_col_h = max(3, min(8, int(round(scan_h * 0.24)))) if scan_h >= 12 else max(2, scan_h // 4)
    max_fish_w = max(24, int(round(w * 0.035)))

    lower_fish = np.clip(np.array(config.COLOR_FISH) - config.COLOR_FISH_TOLERANCE, 0, 255)
    upper_fish = np.clip(np.array(config.COLOR_FISH) + config.COLOR_FISH_TOLERANCE, 0, 255)
    mask_fish = cv2.inRange(scan_frame, lower_fish, upper_fish)
    if require_contrast:
        mask_fish = _contrast_filter_mask(scan_frame, mask_fish, min_diff=20)
    col_fish = np.sum(mask_fish > 0, axis=0)

    fx = _select_best_fish_run(col_fish, w, last_fish_x=last_fish_x, min_col_h=min_col_h, gap=2, max_run_w=max_fish_w)
    if fx >= 0:
        return True, fx

    # Contrast-guarded fallback for tinted/shadowed/bloomed standard fish pills (e.g. underwater/sand/night)
    if bar_mask_is_wide := (scan_h >= 10):
        tol_wide = max(28, int(config.COLOR_FISH_TOLERANCE) + 13)
        lf_w = np.clip(np.array(config.COLOR_FISH) - tol_wide, 0, 255)
        uf_w = np.clip(np.array(config.COLOR_FISH) + tol_wide, 0, 255)
        mask_wide = cv2.inRange(scan_frame, lf_w, uf_w)
        # Keep only cool/slate pixels matching the standard fish marker (reject warm sand/rocks)
        sr = scan_frame[:, :, 0].astype(np.int16)
        sg = scan_frame[:, :, 1].astype(np.int16)
        sb = scan_frame[:, :, 2].astype(np.int16)
        spread = np.maximum(np.maximum(sr, sg), sb) - np.minimum(np.minimum(sr, sg), sb)
        slate_ok = (spread <= 42) & (sb >= sr - 4)
        mask_wide = np.where(slate_ok, mask_wide, 0).astype(np.uint8)
        mask_wide = _contrast_filter_mask(scan_frame, mask_wide, min_diff=25)
        col_wide = np.sum(mask_wide > 0, axis=0)
        fx_w = _select_best_fish_run(col_wide, w, last_fish_x=last_fish_x, min_col_h=min_col_h, gap=2, max_run_w=max_fish_w)
        if fx_w >= 0:
            return True, fx_w

    if not allow_arrow_fallback:
        return False, -1

    lower_arrow = np.clip(np.array(config.COLOR_ARROW) - config.COLOR_ARROW_TOLERANCE, 0, 255)
    upper_arrow = np.clip(np.array(config.COLOR_ARROW) + config.COLOR_ARROW_TOLERANCE, 0, 255)
    mask_arrow = cv2.inRange(scan_frame, lower_arrow, upper_arrow)
    col_arrow = np.sum(mask_arrow > 0, axis=0)

    max_arrow_w = max(20, int(round(w * 0.030)))
    fx_arrow = _select_best_fish_run(col_arrow, w, last_fish_x=last_fish_x, min_col_h=max(4, min_col_h), gap=2, max_run_w=max_arrow_w)
    if fx_arrow >= 0:
        if last_fish_x is not None and last_fish_x >= 0 and abs(fx_arrow - last_fish_x) > max(140, int(round(w * 0.22))):
            return False, -1
        return True, fx_arrow

    return False, -1


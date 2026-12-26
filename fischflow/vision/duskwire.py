"""
Duskwire rod vision detection and background-agnostic tracker.

Detects Duskwire reliably across ALL in-game environments (dark caves/night,
bright snow, daytime sand, bright ocean, colored/lava props, and popup/collapsed
hotbar positions) even when the interior `♪` emblem fades or bursts off-bar:
  1. Locates the `~41 px` catching bar horizon `[bt, bb]` using unified evidence:
     - Outer `~31 px` semi-transparent dark track step contrast (snow/sand/daylight),
     - Protruding opaque dark/gradient bar caps (`~5 px` above & below outer track),
     - Lit neutral rims/gradient fill and Dimmed warm 1px rims `[21, 11, 10]`,
     - Continuous narrow vertical white fish needle span (`>= 26 px` scaled height),
     while strictly suppressing wide white progress bars, hotbar boxes, and snowfields.
  2. Reconstructs `[bar_left, bar_right]` cleanly across Lit & Dimmed states from:
     - Lit left neutral gradient edge (`bl_lit`) + dark right tail (`blk_r`) / `♪`,
     - Solid opaque dark bar block `[blk_l .. blk_r]` over non-pitch-black backgrounds,
     - Dimmed warm 1px rim `[dim_l]` + calibrated bar width over pitch-black water,
     - Optional interior `♪` center emblem (`note_cx`) when present.
  3. Requires a genuine tall narrow white fish needle when initiating an uncalibrated
     minigame so idle frames, hotbar text, and buff icons never false-trigger.
"""

from __future__ import annotations

import numpy as np

from fischflow.core import config
from fischflow.vision.common import find_row_runs


class DuskwireScanner:
    """Temporal state, calibrated width buffer, and stabilizer for Duskwire."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_bar_l = None
        self.last_bar_r = None
        self.bar_widths = []
        self.clean_widths = []
        self.bar_age = 0
        self.last_bar_top = None
        self.last_bar_bottom = None
        self.stable_bt_count = 0
        self._last_scan_bt = None
        self._width_outlier_streak = 0
        self._center_jump_streak = 0
        self.last_fish_x = -1
        self.fish_age = 0


def _filter_narrow_white_runs(mask: np.ndarray, max_run_w: int) -> np.ndarray:
    """Keep only contiguous horizontal True runs of width <= `max_run_w`."""
    h, w = mask.shape
    if h == 0 or w == 0:
        return mask.copy()
    padded = np.empty((h, w + 2), dtype=np.uint8)
    padded[:, 0] = 0
    padded[:, -1] = 0
    padded[:, 1:-1] = mask
    flat = padded.ravel()
    diff = np.diff(flat.astype(np.int8))
    starts = np.flatnonzero(diff == 1) + 1
    ends = np.flatnonzero(diff == -1) + 1
    if starts.size == 0:
        return np.zeros((h, w), dtype=bool)
    bad = (ends - starts) > max_run_w
    if np.any(bad):
        for s, e in zip(starts[bad], ends[bad]):
            flat[int(s):int(e)] = 0
    return padded[:, 1:-1].astype(bool)


def _find_duskwire_horizon(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    minc: np.ndarray,
    maxc: np.ndarray,
    white_soft: np.ndarray,
    narrow_w: np.ndarray,
    hi_narrow_w: np.ndarray,
    dark_row: np.ndarray,
    w: int,
    h: int,
    scale_x: float,
    scale_y: float,
    scanner: DuskwireScanner | None,
) -> tuple[int, int]:
    """Locate the `[bt, bb]` vertical bounds of the Duskwire bar across all backgrounds."""
    sep = max(18, int(round(40.0 * scale_y)))
    if h < sep + 4:
        return -1, -1

    pad_cap = max(2, int(round(5.0 * scale_y)))

    # Rim and interior masks separating Lit bar, Dimmed bar, and opaque dark body
    lit_int_px = (minc >= 20) & (maxc <= 145) & ((maxc - minc) <= 15)
    lit_rim_px = (minc >= 38) & (maxc <= 170) & ((maxc - minc) <= 16)
    dim_rim_px = (r >= 14) & (r <= 72) & ((r - b) >= 5) & ((r - g) >= 3)
    dark_body_px = (maxc <= 34) & ((b - r) <= 8)

    row_lit_int = np.sum(lit_int_px, axis=1).astype(np.float32)
    row_lit_rim = np.sum(lit_rim_px, axis=1).astype(np.float32)
    row_dim_rim = np.sum(dim_rim_px, axis=1).astype(np.float32)
    row_dark_body = np.sum(dark_body_px, axis=1).astype(np.float32)
    row_white = np.sum(narrow_w, axis=1).astype(np.float32)
    sample_maxc = maxc[:, ::4].astype(np.float32)
    row_med = (
        0.5 * np.median(sample_maxc, axis=1).astype(np.float32)
        + 0.5 * np.percentile(sample_maxc, 75, axis=1).astype(np.float32)
    )

    # Suppress borders adjacent to thin wide white progress bars / UI strips
    wide_white = white_soft & ~narrow_w
    wide_row = np.sum(wide_white, axis=1) >= max(24, int(round(28.0 * scale_x)))
    max_pb_h = max(10, int(round(14.0 * scale_y)))
    dil = max(2, int(round(3.0 * scale_y)))
    pb_mask = np.zeros(h, dtype=bool)
    y_idx = 0
    while y_idx < h:
        if not wide_row[y_idx]:
            y_idx += 1
            continue
        y_end = y_idx
        while y_end + 1 < h and wide_row[y_end + 1]:
            y_end += 1
        if (y_end - y_idx + 1) <= max_pb_h:
            lo = max(0, y_idx - dil)
            hi = min(h, y_end + dil + 1)
            pb_mask[lo:hi] = True
            row_lit_rim[lo:hi] = 0.0
            row_dim_rim[lo:hi] = 0.0
            row_lit_int[lo:hi] = 0.0
            row_dark_body[lo:hi] = 0.0
        y_idx = y_end + 1

    # Mask spurious wide dark blocks along hotbar/bottom UI or full-row dark fields unless contrasted
    csum_lit = np.concatenate(([0.0], np.cumsum(row_lit_int)))
    csum_white = np.concatenate(([0.0], np.cumsum(row_white)))
    csum_dark = np.concatenate(([0], np.cumsum(dark_row.astype(np.int32))))
    csum_med = np.concatenate(([0.0], np.cumsum(row_med)))
    csum_pb = np.concatenate(([0], np.cumsum(pb_mask.astype(np.int32))))
    csum_dark_body = np.concatenate(([0.0], np.cumsum(row_dark_body)))
    csum_hi_w = np.vstack((np.zeros((1, w), dtype=np.int32), np.cumsum(hi_narrow_w, axis=0, dtype=np.int32)))

    prior_bt = scanner.last_bar_top if (scanner is not None and scanner.last_bar_top is not None) else None
    max_shift = max(8, int(round(12.0 * scale_y)))
    min_mid_h = max(10, int(round(18.0 * scale_y)))
    min_needle_cols = max(2, int(round(3.0 * scale_x)))
    edge_w = max(2, int(round(3.0 * scale_y)))
    max_sane_lit = max(70.0, float(w) * 0.30)
    max_sane_dim = max(80.0, float(w) * 0.45)

    best_bt, best_bb = -1, -1
    best_score = -1e9
    best_step = 0.0

    for y0 in range(0, h - sep):
        y1 = y0 + sep
        trk_t = y0 + pad_cap
        trk_b = y1 - pad_cap
        if trk_b <= trk_t + 8:
            continue

        # Check outer 31px track darkness fraction (allows protruding 5px bar caps to cross bright snow/sand!)
        trk_rows = trk_b - trk_t + 1
        dark_trk_frac = float(csum_dark[trk_b + 1] - csum_dark[trk_t]) / float(trk_rows)
        if dark_trk_frac < 0.72:
            continue

        # Skip bands centered directly on a suppressed progress-bar band
        if float(csum_pb[trk_b + 1] - csum_pb[trk_t]) / float(trk_rows) > 0.35:
            continue

        # Compute exact track edge contrast via O(1) prefix sums (3 rows outside vs 3 rows inside)
        t_in_hi = min(trk_b, trk_t + edge_w)
        b_in_lo = max(trk_t, trk_b - edge_w + 1)
        in_top_v = float(csum_med[t_in_hi] - csum_med[trk_t]) / float(max(1, t_in_hi - trk_t))
        in_bot_v = float(csum_med[trk_b + 1] - csum_med[b_in_lo]) / float(max(1, trk_b + 1 - b_in_lo))
        if trk_t > 0:
            out_t_lo = max(0, trk_t - edge_w)
            out_top_v = float(csum_med[trk_t] - csum_med[out_t_lo]) / float(trk_t - out_t_lo)
        else:
            out_top_v = float(csum_med[trk_b - 1] - csum_med[trk_t + 2]) / float(max(1, trk_b - trk_t - 3))
        if trk_b + 1 < h:
            out_b_hi = min(h, trk_b + 1 + edge_w)
            out_bot_v = float(csum_med[out_b_hi] - csum_med[trk_b + 1]) / float(out_b_hi - trk_b - 1)
        else:
            out_bot_v = out_top_v

        top_drop = max(0.0, out_top_v - in_top_v)
        bot_rise = max(0.0, out_bot_v - in_bot_v)
        if trk_b + 1 < h and (csum_pb[min(h, trk_b + 1 + edge_w)] - csum_pb[trk_b + 1]) > 0:
            track_step = top_drop * 0.75
        elif trk_t <= 1 or trk_b >= h - 2:
            track_step = max(top_drop, bot_rise) * 0.7
        else:
            track_step = min(top_drop, bot_rise)

        # Require a coherent tall vertical sprite or clear Duskwire rims inside [y0..y1]
        band_nw_cols = int(np.sum((csum_hi_w[trk_b + 1] - csum_hi_w[trk_t]) >= min_mid_h))
        int_w = float(csum_white[y1 - 2] - csum_white[y0 + 3])

        lit_t = float(row_lit_rim[y0]) if row_lit_rim[y0] <= max_sane_lit else 0.0
        lit_b = float(row_lit_rim[y1]) if row_lit_rim[y1] <= max_sane_lit else 0.0
        dim_t = float(row_dim_rim[y0]) if row_dim_rim[y0] <= max_sane_dim else 0.0
        dim_b = float(row_dim_rim[y1]) if row_dim_rim[y1] <= max_sane_dim else 0.0

        has_both_lit = (lit_t >= 6.0 and lit_b >= 6.0)
        has_both_dim = (dim_t >= 6.0 and dim_b >= 6.0)
        lit_rim_sum = lit_t + lit_b
        dim_rim_sum = dim_t + dim_b

        # Protruding opaque dark bar cap signature (above/below track in bright scenes)
        cap_dark_score = 0.0
        if track_step >= 18.0:
            cap_t_dark = float(csum_dark_body[trk_t] - csum_dark_body[y0 + 1]) / float(trk_t - y0 - 1) if trk_t > y0 + 1 else 0.0
            cap_b_dark = float(csum_dark_body[y1] - csum_dark_body[trk_b + 1]) / float(y1 - trk_b - 1) if y1 > trk_b + 1 else 0.0
            out_t_dark = float(row_dark_body[max(0, y0 - 2)]) if y0 >= 2 else 0.0
            out_b_dark = float(row_dark_body[min(h - 1, y1 + 2)]) if y1 + 2 < h else 0.0
            if cap_t_dark >= 25.0 * scale_x and cap_b_dark >= 25.0 * scale_x:
                cap_dark_score = (cap_t_dark + cap_b_dark - out_t_dark - out_b_dark) * 1.1

        # Reject bands that neither show track contrast nor bar rims nor continuous vertical sprite
        if band_nw_cols < min_needle_cols and not (has_both_lit or has_both_dim) and cap_dark_score <= 0.0:
            continue

        lit_box_avg = min(max_sane_lit, float(csum_lit[y1] - csum_lit[y0 + 1]) / max(1.0, float(sep - 1)))
        rim_score = lit_rim_sum * (2.2 if has_both_lit else 0.4)
        dim_score = dim_rim_sum * (2.6 if has_both_dim else 0.4)

        edge_white = float(row_white[y0] + row_white[y1])
        score = (
            track_step * 12.0
            + cap_dark_score
            + int_w * 0.55
            + rim_score
            + dim_score
            + lit_box_avg * 1.2
            - edge_white * 0.6
        )

        if prior_bt is not None and abs(y0 - prior_bt) <= max_shift:
            score += 45.0 * max(scale_x, 0.5)

        if score > best_score:
            best_score = score
            best_bt, best_bb = y0, y1
            best_step = track_step

    if best_bt < 0:
        return -1, -1

    # On non-dark backgrounds (`best_step >= 22`), track step already aligns bt/bb cleanly;
    # only refine via rim peaks when track step contrast is low (e.g. dark caves) and rims stay localized.
    if best_step < 22.0:
        adj = max(2, int(round(2.0 * scale_y)))
        sane_lit = np.where(row_lit_rim <= max(70.0, float(w) * 0.30), row_lit_rim, 0.0)
        sane_dim = np.where(row_dim_rim <= max(80.0, float(w) * 0.45), row_dim_rim, 0.0)
        rim_profile = sane_lit * 1.2 + sane_dim * 1.5
        min_rim_peak = max(12.0, 16.0 * scale_x)
        min_sep = max(18, sep - max(2, int(round(3.0 * scale_y))))

        cand_bt = best_bt
        t_lo = max(0, best_bt - adj)
        t_hi = min(best_bb - min_sep, best_bt + adj)
        if t_hi >= t_lo and float(np.max(rim_profile[t_lo:t_hi + 1])) >= min_rim_peak:
            cand_bt = t_lo + int(np.argmax(rim_profile[t_lo:t_hi + 1]))

        cand_bb = best_bb
        b_lo = max(cand_bt + min_sep, best_bb - adj)
        b_hi = min(h - 1, best_bb + adj)
        if b_hi >= b_lo and float(np.max(rim_profile[b_lo:b_hi + 1])) >= min_rim_peak:
            cand_bb = b_lo + int(np.argmax(rim_profile[b_lo:b_hi + 1]))

        return cand_bt, cand_bb

    return best_bt, best_bb


def _detect_note_and_fish(
    narrow_w: np.ndarray,
    hi_narrow_w: np.ndarray,
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    bt: int,
    bb: int,
    w: int,
    h: int,
    scale_x: float,
    scale_y: float,
    last_fish_x: int = -1,
) -> tuple[int, bool, bool, int]:
    """
    Separate the optional centered interior `♪` emblem (`note_cx`, `note_clean`)
    from the tall vertical white fish needle (`fish_found`, `fish_x`).
    """
    y_lo = max(0, bt - int(round(14.0 * scale_y)))
    y_hi = min(h, bb + int(round(15.0 * scale_y)))
    col_h = np.sum(hi_narrow_w[y_lo:y_hi, :], axis=0)
    track_h = np.sum(hi_narrow_w[bt:bb + 1, :], axis=0)

    # Fish needle stays tall across the track even over bright snow/sand
    min_needle_h = max(16, int(round(26.0 * scale_y)))
    min_track_span = max(14, int(round(22.0 * scale_y)))
    max_needle_w = max(10, int(round(14.0 * scale_x)))
    min_needle_w = max(2, int(round(3.0 * scale_x)))

    needle_cols = (col_h >= min_needle_h) & (track_h >= min_track_span)
    needle_runs = find_row_runs(needle_cols, gap=1)
    pad_cap = max(2, int(round(5.0 * scale_y)))
    mid_t = min(h - 1, bt + pad_cap)
    mid_b = max(mid_t + 2, bb - pad_cap)

    mean_band = ((r[mid_t:mid_b + 1] + g[mid_t:mid_b + 1] + b[mid_t:mid_b + 1]) // 3)
    valid_needles = []
    for a, b_x in needle_runs:
        if not (min_needle_w <= (b_x - a + 1) <= max_needle_w):
            continue
        # Ensure immediate left/right flanks inside the track are noticeably darker than the white needle
        fl_l = max(0, a - max(3, int(round(4.0 * scale_x))))
        fl_r = min(w, b_x + 1 + max(3, int(round(4.0 * scale_x))))
        left_med = float(np.median(mean_band[:, fl_l:a])) if a > fl_l else 0.0
        right_med = float(np.median(mean_band[:, b_x + 1:fl_r])) if fl_r > b_x + 1 else 0.0
        if min(left_med, right_med) <= 135.0 and max(left_med, right_med) <= 145.0:
            valid_needles.append((a, b_x))

    fish_found, fish_x = False, -1
    if valid_needles:
        def _score_needle(ab):
            a, b_x = ab
            s = float(np.sum(col_h[a:b_x + 1])) + 0.5 * float(np.sum(track_h[a:b_x + 1]))
            if last_fish_x >= 0:
                cx = 0.5 * (a + b_x)
                s -= abs(cx - last_fish_x) * 0.15
            return s

        fa, fb = max(valid_needles, key=_score_needle)
        weights = col_h[fa:fb + 1].astype(np.float64)
        xs = np.arange(fa, fb + 1, dtype=np.float64)
        wsum = float(np.sum(weights))
        fish_x = int(round(float(np.sum(xs * weights) / wsum))) if wsum > 0 else (fa + fb) // 2
        fish_found = True

    # Interior `♪` emblem sits strictly inside [bt+4 .. bb-3] when visible
    nt_y0 = bt + max(3, int(round(4.0 * scale_y)))
    nt_y1 = bb - max(2, int(round(3.0 * scale_y)))
    note_cx = -1
    note_clean = False
    if nt_y1 > nt_y0 + 6:
        note_band = narrow_w[nt_y0:nt_y1 + 1, :]
        col_note = np.sum(note_band, axis=0)
        min_col_n = max(3, int(round(5.0 * scale_y)))
        n_mask = col_note >= min_col_n
        n_runs = find_row_runs(n_mask, gap=max(1, int(round(2.0 * scale_x))))

        min_note_w = max(6, int(round(8.0 * scale_x)))
        max_note_w = max(18, int(round(25.0 * scale_x)))
        min_note_mass = max(24.0, 48.0 * scale_x * scale_y)

        ext_t0 = max(0, bt - int(round(6.0 * scale_y)))
        ext_t1 = min(h, bt + max(2, int(round(3.0 * scale_y))))
        ext_b0 = max(0, bb - max(1, int(round(2.0 * scale_y))))
        ext_b1 = min(h, bb + int(round(7.0 * scale_y)))

        best_note_score = -1e9
        overlap_pad = max(3, int(round(4.0 * scale_x)))
        for a, b_x in n_runs:
            rw = b_x - a + 1
            if not (min_note_w <= rw <= max_note_w):
                continue
            mass = float(np.sum(col_note[a:b_x + 1]))
            if mass < min_note_mass:
                continue

            contains_fish = fish_found and (a - overlap_pad <= fish_x <= b_x + overlap_pad)
            if contains_fish and rw <= max(8, int(round(10.0 * scale_x))):
                continue

            ext_px = int(np.sum(hi_narrow_w[ext_t0:ext_t1, a:b_x + 1])) + int(
                np.sum(hi_narrow_w[ext_b0:ext_b1, a:b_x + 1])
            )
            if not contains_fish and ext_px > max(4, int(round(8.0 * scale_x * scale_y))):
                continue

            is_clean = not contains_fish
            weights = col_note[a:b_x + 1].astype(np.float64)
            xs = np.arange(a, b_x + 1, dtype=np.float64)
            wsum = float(np.sum(weights))
            cx = int(round(float(np.sum(xs * weights) / wsum))) if wsum > 0 else (a + b_x) // 2

            score = mass + (120.0 if is_clean else 0.0) - ext_px * 2.0
            if score > best_note_score:
                best_note_score = score
                note_cx = cx
                note_clean = is_clean

    return note_cx, note_clean, fish_found, fish_x


def _detect_lit_left(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    minc: np.ndarray,
    maxc: np.ndarray,
    bt: int,
    bb: int,
    note_cx: int,
    w: int,
    scale_x: float,
    scale_y: float,
) -> int:
    """
    Detect the sharp left edge `bl_lit` of Duskwire's illuminated neutral-gray gradient bar,
    across both dark caves (brighter than background) and bright snow/sand (darker/neutral).
    Returns `-1` when the bar is in its dimmed dark state.
    """
    h = minc.shape[0]
    t0 = max(0, bt - 1)
    t1 = min(h, bt + 2)
    b0 = max(0, bb - 1)
    b1 = min(h, bb + 2)
    i0 = min(h - 1, bt + max(2, int(round(2.0 * scale_y))))
    i1 = max(i0 + 1, bb - max(1, int(round(1.0 * scale_y))))

    top_lit = np.any(
        (minc[t0:t1, :] >= 34) & (maxc[t0:t1, :] <= 145) & ((maxc[t0:t1, :] - minc[t0:t1, :]) <= 16),
        axis=0,
    )
    bot_lit = np.any(
        (minc[b0:b1, :] >= 34) & (maxc[b0:b1, :] <= 145) & ((maxc[b0:b1, :] - minc[b0:b1, :]) <= 16),
        axis=0,
    )
    int_gray = (
        (minc[i0:i1, :] >= 16)
        & (maxc[i0:i1, :] <= 125)
        & ((maxc[i0:i1, :] - minc[i0:i1, :]) <= 16)
    )
    col_int_frac = np.mean(int_gray, axis=0)
    lit_col = (top_lit & bot_lit) | ((top_lit | bot_lit) & (col_int_frac >= 0.42))

    # Bridge across the ~6-8px white fish needle if it falls on the left lit slope
    runs = find_row_runs(lit_col, gap=max(5, int(round(10.0 * scale_x))))
    if not runs:
        return -1

    min_glow_w = max(10, int(round(14.0 * scale_x)))
    max_glow_w = int(round(0.32 * w))
    min_half_bw = max(16, int(round(0.025 * w)))
    max_half_bw = int(round(0.24 * w))
    max_bw = int(round(0.45 * w))

    int_row_mean = np.mean(maxc[i0:i1, :], axis=0)
    top_mean = np.mean(maxc[t0:t1, :], axis=0)
    rim_rgb = (
        np.mean(r[t0:t1, :], axis=0),
        np.mean(g[t0:t1, :], axis=0),
        np.mean(b[t0:t1, :], axis=0),
    )

    best_bl = -1
    best_sc = -1e9
    for a, b_x in runs:
        rw = b_x - a + 1
        if rw < min_glow_w or rw > max_glow_w:
            continue
        if note_cx >= 0:
            half_w = note_cx - a
            if not (min_half_bw <= half_w <= max_half_bw):
                continue

        # Left exterior must differ sharply in RGB from the neutral lit rim/fill at `a`
        in_r = min(w, a + max(4, int(round(6.0 * scale_x))))
        if a >= 4:
            out_l = max(0, a - max(6, int(round(8.0 * scale_x))))
            dr = abs(float(np.mean(rim_rgb[0][a:in_r])) - float(np.mean(rim_rgb[0][out_l:a])))
            dg = abs(float(np.mean(rim_rgb[1][a:in_r])) - float(np.mean(rim_rgb[1][out_l:a])))
            db = abs(float(np.mean(rim_rgb[2][a:in_r])) - float(np.mean(rim_rgb[2][out_l:a])))
            if max(dr, dg, db) < 16.0:
                continue

        # Left-to-right decay into dark bar tail (`maxc <= 22` within `max_bw` columns)
        mid_x = min(b_x + 1, a + max(4, rw // 2))
        tail_v = float(np.mean(int_row_mean[mid_x:b_x + 1])) if b_x >= mid_x else float(np.mean(int_row_mean[a:in_r]))
        head_v = float(np.mean(int_row_mean[a:mid_x])) if mid_x > a else tail_v
        tail_probe_l = min(w - 1, b_x + 1)
        tail_probe_r = min(w, a + max_bw)
        has_dark_tail = False
        if tail_probe_r > tail_probe_l + 4:
            has_dark_tail = bool(np.sum(int_row_mean[tail_probe_l:tail_probe_r] <= 24.0) >= max(4, int(round(6.0 * scale_x))))
        if not has_dark_tail and head_v <= tail_v + 4.0:
            continue

        sc = float(rw) + (head_v - tail_v) * 0.6 + float(np.mean(top_mean[a:in_r])) * 0.35
        if sc > best_sc:
            best_sc = sc
            best_bl = a

    return best_bl


def _detect_dark_bar_block(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    maxc: np.ndarray,
    white_soft: np.ndarray,
    bt: int,
    bb: int,
    w: int,
    h: int,
    scale_x: float,
    scale_y: float,
    prior_bc: int | None = None,
) -> tuple[int, int, bool]:
    """
    Detect the solid/pitch-black catching bar block `[blk_a, blk_b]` on ANY non-pitch-black
    background (snow, sand, daylight ocean, candy cane, colored props).
    Returns `(blk_a, blk_b, is_full_dim_span)`.
    """
    i0 = bt + 1
    i1 = bb
    if i1 <= i0 + 6:
        return -1, -1, False

    pad_cap = max(2, int(round(5.0 * scale_y)))
    trk_t = bt + pad_cap
    trk_b = bb - pad_cap
    non_w = ~white_soft[i0:i1, :]
    # Neutral/pitch-dark body check (allows dimmed left gradient [28..36] while cap_row_med<=24 rejects gray rocks)
    dark_px = (maxc[i0:i1, :] <= 36) & ((b[i0:i1, :] - r[i0:i1, :]) <= 5) & ((r[i0:i1, :] - b[i0:i1, :]) <= 18)
    valid_cnt = np.maximum(1, np.sum(non_w, axis=0))
    dark_frac = np.where(np.sum(non_w, axis=0) >= max(8, (i1 - i0) // 3), np.sum(dark_px & non_w, axis=0) / valid_cnt, 0.0)

    # Protruding top/bot caps [bt+1..trk_t] & [trk_b+1..bb-1] must be genuinely dark (<=30)
    cap_top_arr = maxc[bt + 1:max(bt + 2, trk_t), :]
    cap_bot_arr = maxc[min(bb, trk_b + 1):bb, :]
    cap_top = cap_top_arr <= 30
    cap_bot = cap_bot_arr <= 30
    has_caps = (trk_t > bt + 1 and bb > trk_b + 1)
    cap_frac = 0.5 * (np.mean(cap_top, axis=0) + np.mean(cap_bot, axis=0)) if has_caps else dark_frac
    cap_row_med = (
        0.5 * (np.median(cap_top_arr, axis=0) + np.median(cap_bot_arr, axis=0))
        if has_caps
        else np.median(maxc[i0:i1, :], axis=0)
    )

    col_blk = (dark_frac >= 0.72) & (cap_frac >= 0.60)
    runs = find_row_runs(col_blk, gap=max(9, int(round(14.0 * scale_x))))
    if not runs:
        return -1, -1, False

    min_part_w = max(18, int(round(28.0 * scale_x)))
    min_bw = max(36, int(round(0.05 * w)))
    max_bw = int(round(0.45 * w))

    # Measure background brightness outside [bt..bb] & along track to distinguish bar from dark water
    out_t = max(0, bt - max(3, int(round(5.0 * scale_y))))
    out_b = min(h, bb + 1 + max(3, int(round(5.0 * scale_y))))
    mid_t = min(h - 1, bt + pad_cap + 2)
    mid_b = max(mid_t + 2, bb - pad_cap - 1)

    cands = []
    for a, b_x in runs:
        rw = b_x - a + 1
        if rw < min_part_w or rw > max_bw:
            continue
        out_rows_v = []
        if bt > out_t:
            out_rows_v.append(float(np.median(maxc[out_t:bt - 1, a:b_x + 1])))
        if out_b > bb + 2:
            out_rows_v.append(float(np.median(maxc[bb + 2:out_b, a:b_x + 1])))
        out_v = max(out_rows_v) if out_rows_v else 0.0

        trk_l = float(np.median(maxc[mid_t:mid_b, max(0, a - 10):a])) if a >= 6 else 0.0
        trk_r = float(np.median(maxc[mid_t:mid_b, b_x + 1:min(w, b_x + 11)])) if b_x + 6 < w else 0.0
        bar_core_v = float(np.median(maxc[mid_t:mid_b, a:b_x + 1]))
        cap_core_v = float(np.median(cap_row_med[a:b_x + 1]))
        cap_l = float(np.median(cap_row_med[max(0, a - 10):a])) if a >= 6 else 0.0
        cap_r = float(np.median(cap_row_med[b_x + 1:min(w, b_x + 11)])) if b_x + 6 < w else 0.0

        side_bg = max(trk_l, trk_r)
        cap_side_bg = max(cap_l, cap_r)
        has_trk_contrast = (side_bg >= 26.0) and ((side_bg - bar_core_v) >= 15.0)
        has_cap_contrast = (cap_side_bg >= 24.0) and ((cap_side_bg - cap_core_v) >= 16.0)
        if cap_core_v > 24.0 or out_v < 24.0 or (out_v - cap_core_v) < 16.0:
            continue
        if not (has_trk_contrast or has_cap_contrast):
            continue

        # Left side dimmed bar is slightly brighter [18..36] decaying to [0..8] on the right (`b_x`),
        # whereas lit bar's left half is [38..85] so blk only captures the right half (`is_full_dim=False`)
        left_end_v = float(np.mean(maxc[bt + 2:bb - 1, a:min(b_x + 1, a + max(4, int(round(6.0 * scale_x))))]))
        right_end_v = float(np.mean(maxc[bt + 2:bb - 1, max(a, b_x - max(4, int(round(6.0 * scale_x)))):b_x + 1]))
        sharp_left = (
            (trk_l - bar_core_v >= 16.0)
            or (cap_l - cap_core_v >= 16.0)
            or (out_v - left_end_v >= 22.0 and rw >= min_bw)
        )
        is_full_dim = (rw >= min_bw) and sharp_left and (left_end_v <= 42.0) and (right_end_v <= 14.0)
        sc = float(rw) + (max(out_v, trk_r, cap_r) - right_end_v) * 0.5
        if prior_bc is not None:
            sc -= abs(0.5 * (a + b_x) - prior_bc) * 0.3
        cands.append((sc, a, b_x, is_full_dim))

    if not cands:
        return -1, -1, False
    _, best_a, best_b, best_full = max(cands, key=lambda it: it[0])
    return best_a, best_b, best_full


def _detect_dim_rim_left(
    r: np.ndarray,
    b: np.ndarray,
    bt: int,
    bb: int,
    w: int,
    scale_x: float,
    prior_bl: int | None = None,
) -> int:
    """Detect the warm reddish-brown 1px rim start `bl` in dimmed dark-cave frames."""
    rim_t = (r[bt] >= 14) & (r[bt] <= 72) & ((r[bt] - b[bt]) >= 5)
    rim_b = (r[bb] >= 14) & (r[bb] <= 72) & ((r[bb] - b[bb]) >= 5)
    both = rim_t & rim_b
    runs = find_row_runs(both, gap=max(3, int(round(6.0 * scale_x))))
    if not runs:
        return -1
    min_run = max(18, int(round(26.0 * scale_x)))
    max_run = int(round(0.32 * w))
    cands = [(a, b_x) for a, b_x in runs if min_run <= (b_x - a + 1) <= max_run]
    if not cands:
        return -1
    if prior_bl is not None:
        return min(cands, key=lambda ab: abs(ab[0] - prior_bl))[0]
    return max(cands, key=lambda ab: ab[1] - ab[0])[0]


def detect_duskwire(frame_rgb: np.ndarray, scanner: DuskwireScanner | None = None) -> dict:
    """
    Detect Duskwire's illuminated/dimmed catching bar and tall achromatic fish needle,
    with background-agnostic width calibration and idle/snow rejection.
    """
    if frame_rgb is None or frame_rgb.ndim != 3 or frame_rgb.shape[0] < 24 or frame_rgb.shape[1] < 80:
        return {
            "active": False,
            "bar_found": False,
            "bar_center": 0,
            "bar_left": 0,
            "bar_right": 0,
            "fish_found": False,
            "fish_x": -1,
            "frame_width": 0 if frame_rgb is None else int(frame_rgb.shape[1]),
            "special_rod": "Duskwire",
        }

    h, w = frame_rgb.shape[:2]
    scale_x = max(0.35, float(w) / 786.0)
    scale_y = max(0.35, float(h) / 118.0)

    rgb16 = frame_rgb.astype(np.int16)
    r, g, b = rgb16[:, :, 0], rgb16[:, :, 1], rgb16[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)

    achrom = np.abs(r - b) <= 28
    max_diff = (maxc - minc) <= 34
    white_soft = (minc >= 160) & achrom & max_diff
    white_hi = (minc >= 180) & achrom & max_diff

    max_run_px = max(16, int(round(21.0 * scale_x)))
    narrow_w = _filter_narrow_white_runs(white_soft, max_run_px)
    hi_narrow_w = narrow_w & white_hi

    mean_rgb = (r + g + b) // 3
    dark_row = np.mean(mean_rgb <= 132, axis=1) >= 0.38

    stateless = scanner is None
    if scanner is None:
        scanner = DuskwireScanner()

    bt, bb = _find_duskwire_horizon(
        r, g, b, minc, maxc, white_soft, narrow_w, hi_narrow_w, dark_row, w, h, scale_x, scale_y, scanner
    )

    bar_found = False
    bl, br, bc = 0, 0, w // 2
    fish_found, fish_x = False, -1

    if bt >= 0 and bb > bt + 12:
        if scanner._last_scan_bt is not None and abs(bt - scanner._last_scan_bt) <= max(10, int(round(14.0 * scale_y))):
            scanner.stable_bt_count += 1
        else:
            scanner.stable_bt_count = 0
        scanner._last_scan_bt = bt

        note_cx, note_clean, raw_ff, raw_fx = _detect_note_and_fish(
            narrow_w, hi_narrow_w, r, g, b, bt, bb, w, h, scale_x, scale_y, last_fish_x=scanner.last_fish_x
        )

        # Require a valid fish needle on initial frame acquisition so idle HUD/hotbar never triggers
        allow_detect = raw_ff or (scanner.last_bar_l is not None and scanner.bar_age < 4)
        if allow_detect:
            bl_lit = _detect_lit_left(r, g, b, minc, maxc, bt, bb, note_cx, w, scale_x, scale_y)
            prior_bc = (
                (scanner.last_bar_l + scanner.last_bar_r) // 2
                if scanner.last_bar_l is not None
                else None
            )
            blk_a, blk_b, blk_full = _detect_dark_bar_block(
                r, g, b, maxc, white_soft, bt, bb, w, h, scale_x, scale_y, prior_bc=prior_bc
            )
            bl_dim_rim = _detect_dim_rim_left(r, b, bt, bb, w, scale_x, prior_bl=scanner.last_bar_l)

            if note_cx >= 0 or bl_lit >= 0 or blk_b >= 0 or bl_dim_rim >= 0:
                min_bw = max(36, int(round(0.05 * w)))
                max_bw = int(round(0.45 * w))
                fallback_bw = max(min_bw, int(round(0.115 * w)))
                prior_bw = (
                    int(round(float(np.median(scanner.clean_widths))))
                    if scanner.clean_widths
                    else (
                        int(round(float(np.median(scanner.bar_widths))))
                        if scanner.bar_widths
                        else fallback_bw
                    )
                )

                # Width calibration from any two independent boundary anchors
                meas_bw = None
                is_clean_meas = False
                two_edge_clean = False
                if bl_lit >= 0 and blk_b > bl_lit + min_bw - 1 and (blk_b - bl_lit + 1) <= max_bw:
                    meas_bw = blk_b - bl_lit + 1
                    is_clean_meas = True
                    two_edge_clean = True
                elif bl_lit >= 0 and note_cx >= 0:
                    w_cand = int(round(2.0 * (note_cx - bl_lit) + 1.0))
                    if min_bw <= w_cand <= max_bw:
                        meas_bw = w_cand
                        is_clean_meas = note_clean
                elif blk_full and (blk_b - blk_a + 1) >= min_bw:
                    meas_bw = blk_b - blk_a + 1
                    is_clean_meas = True
                    two_edge_clean = True
                elif note_cx >= 0 and blk_b > note_cx + 16 * scale_x:
                    w_cand = int(round(2.0 * (blk_b - note_cx) + 1.0))
                    if min_bw <= w_cand <= max_bw:
                        meas_bw = w_cand
                        is_clean_meas = note_clean

                if meas_bw is not None and min_bw <= meas_bw <= max_bw:
                    ref_bw = (
                        float(np.median(scanner.clean_widths))
                        if len(scanner.clean_widths) >= 2
                        else (float(np.median(scanner.bar_widths)) if len(scanner.bar_widths) >= 3 else None)
                    )
                    accept_w = True
                    if ref_bw is not None and abs(meas_bw - ref_bw) > 0.25 * ref_bw:
                        # Only genuine two-edge clean measurements can ever challenge a locked width,
                        # and only after >=10 sustained frames (prevents dark rock/fireballs growing bar).
                        if not two_edge_clean:
                            accept_w = False
                        else:
                            scanner._width_outlier_streak += 1
                            if scanner._width_outlier_streak < 10:
                                accept_w = False
                            else:
                                scanner.clean_widths.clear()
                                scanner.bar_widths.clear()
                                scanner._width_outlier_streak = 0
                    else:
                        scanner._width_outlier_streak = 0

                    if accept_w:
                        if is_clean_meas:
                            scanner.clean_widths.append(meas_bw)
                            if len(scanner.clean_widths) > 25:
                                scanner.clean_widths.pop(0)
                            scanner.bar_widths.append(meas_bw)
                            if len(scanner.bar_widths) > 25:
                                scanner.bar_widths.pop(0)
                        elif not scanner.clean_widths:
                            scanner.bar_widths.append(meas_bw)
                            if len(scanner.bar_widths) > 25:
                                scanner.bar_widths.pop(0)

                use_bw = (
                    int(round(float(np.median(scanner.clean_widths))))
                    if scanner.clean_widths
                    else (
                        int(round(float(np.median(scanner.bar_widths))))
                        if scanner.bar_widths
                        else (meas_bw if meas_bw is not None else prior_bw)
                    )
                )
                use_bw = max(min_bw, min(max_bw, int(use_bw)))

                cand_bl, cand_br = -1, -1
                if (
                    bl_lit >= 0
                    and blk_b > bl_lit + min_bw - 1
                    and (blk_b - bl_lit + 1) <= max_bw
                    and (not scanner.clean_widths or abs((blk_b - bl_lit + 1) - use_bw) <= max(14, int(round(0.25 * use_bw))))
                ):
                    cand_bl, cand_br = bl_lit, blk_b
                elif blk_full and abs((blk_b - blk_a + 1) - use_bw) <= max(10, int(round(0.15 * use_bw))):
                    cand_bl, cand_br = blk_a, blk_b
                elif bl_lit >= 0:
                    cand_bl = max(0, bl_lit)
                    cand_br = min(w - 1, cand_bl + use_bw - 1)
                elif note_cx >= 0:
                    cand_bl = max(0, int(round(note_cx - 0.5 * (use_bw - 1))))
                    cand_br = min(w - 1, cand_bl + use_bw - 1)
                elif blk_b >= 0 and not blk_full:
                    cand_br = min(w - 1, blk_b)
                    cand_bl = max(0, cand_br - use_bw + 1)
                elif blk_full:
                    cand_bl, cand_br = blk_a, blk_b
                elif bl_dim_rim >= 0:
                    cand_bl = max(0, bl_dim_rim)
                    cand_br = min(w - 1, cand_bl + use_bw - 1)

                if cand_bl >= 0 and cand_br - cand_bl + 1 < use_bw and cand_bl > 0:
                    cand_bl = max(0, cand_br - use_bw + 1)

                if cand_bl >= 0 and cand_br > cand_bl:
                    cand_bc = (cand_bl + cand_br) // 2
                    max_center_jump = max(140, int(round(w * 0.25)))
                    if scanner.last_bar_l is not None and scanner.bar_age < 4:
                        prev_bc = (scanner.last_bar_l + scanner.last_bar_r) // 2
                        if abs(cand_bc - prev_bc) > max_center_jump:
                            scanner._center_jump_streak += 1
                            if scanner._center_jump_streak < 2:
                                cand_bl, cand_br = scanner.last_bar_l, scanner.last_bar_r
                                cand_bc = prev_bc
                        else:
                            scanner._center_jump_streak = 0
                    else:
                        scanner._center_jump_streak = 0

                    bl, br, bc = cand_bl, cand_br, cand_bc
                    bar_found = True
                    scanner.last_bar_l = bl
                    scanner.last_bar_r = br
                    scanner.last_bar_top = bt
                    scanner.last_bar_bottom = bb
                    scanner.bar_age = 0

        if bar_found:
            max_fish_jump = max(180, int(round(w * 0.35)))
            if raw_ff and scanner.last_fish_x >= 0 and abs(raw_fx - scanner.last_fish_x) > max_fish_jump and scanner.fish_age < 2:
                raw_ff, raw_fx = False, -1
            if raw_ff and raw_fx >= 0:
                fish_found, fish_x = True, raw_fx
                scanner.last_fish_x = raw_fx
                scanner.fish_age = 0
            else:
                scanner.fish_age += 1
                if scanner.fish_age <= 5 and scanner.last_fish_x >= 0:
                    fish_found, fish_x = True, scanner.last_fish_x
                elif scanner.fish_age > 5:
                    scanner.last_fish_x = -1

    if not bar_found:
        scanner.bar_age += 1
        if scanner.bar_age <= 3 and scanner.last_bar_l is not None:
            bar_found = True
            bl, br = scanner.last_bar_l, scanner.last_bar_r
            bc = (bl + br) // 2
            if scanner.last_fish_x >= 0 and scanner.fish_age <= 5:
                fish_found, fish_x = True, scanner.last_fish_x

    active = bool(bar_found) and (
        stateless or scanner.stable_bt_count >= 1 or len(scanner.clean_widths) >= 1 or len(scanner.bar_widths) >= 2
    )

    return {
        "active": bool(active),
        "bar_found": bool(bar_found),
        "bar_center": int(bc),
        "bar_left": int(bl),
        "bar_right": int(br),
        "fish_found": bool(fish_found),
        "fish_x": int(fish_x),
        "frame_width": int(w),
        "special_rod": "Duskwire",
    }

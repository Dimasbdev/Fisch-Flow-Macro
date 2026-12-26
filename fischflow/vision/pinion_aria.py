"""
Pinion's Aria vision detection, gravity-based falling-note tracker,
and Dual-Coverage + Timed Note Intercept planner.

Captures one unified frame covering the top-of-screen note corridor down through
the catching bar (`MONITOR_PINION`) and provides:
  1. Cyan->lavender bar detection across night sky, daytime sky, bright snow,
     and crimson miss-flash states with width/jump stabilization.
  2. Wing-crest + cyan vertical needle fish detection (`fish_x`).
  3. Vertical multi-note tracking with duplicate-frame-immune gravity kinematics
     (`y + v_y*dt + 0.5*a*dt^2`) and rapid upper-corridor lock (`y <= 36%` in 2 frames).
  4. Committed never-skip Dual-Coverage + Velocity-Aware Timed Intercept planning
     so Perfect Catch (2.42x XP) and 7-note Resonance stay intact.
"""

from __future__ import annotations

import math
import time
import numpy as np

from fischflow.core import config
from fischflow.vision.common import find_row_runs


class PinionScanner:
    """Temporal state and multi-note gravity tracker for Pinion's Aria rod."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_bar_l = None
        self.last_bar_r = None
        self.bar_widths = []
        self.bar_age = 0
        self.last_bar_top = None
        self.last_bar_bottom = None
        self.stable_bt_count = 0
        self._last_scan_bt = None
        self._width_outlier_streak = 0
        self._center_jump_streak = 0
        self._last_bc = None
        self._last_bc_t = 0.0
        self.bar_vel_x = 0.0

        self.last_fish_x = -1
        self.fish_age = 0

        # Falling musical note tracks
        self.tracks = []
        self.next_track_id = 1
        self.notes_hit = 0
        self.notes_missed = 0
        self.last_note_x = -1
        self.last_note_tti = None
        self.committed_note_id = None

    def update_notes(
        self,
        raw_notes: list[tuple[int, int]],
        now: float,
        bar_top: int,
        bar_left: int,
        bar_right: int,
        scale_y: float = 1.0,
    ):
        """
        Associate falling musical notes vertically, fit duplicate-frame-immune gravity kinematics,
        record note catches/misses on impact, and return sorted upcoming `(tti, nx, ny, id)` list.
        """
        accel_y = 360.0 * max(0.35, float(scale_y))
        impact_y = float(bar_top) - max(8.0, 14.0 * scale_y)
        dx_tol = max(18.0, 28.0 * scale_y)
        top_zone_y = float(bar_top) * 0.38
        used_raw = set()
        kept = []

        def _is_confirmed(tr_d) -> bool:
            dy_total = tr_d["y"] - tr_d["y_start"]
            if tr_d["y_start"] <= top_zone_y:
                return tr_d["seen"] >= 2 and dy_total >= max(8.0, 10.0 * scale_y)
            return tr_d["seen"] >= 3 and dy_total >= max(24.0, 34.0 * scale_y)

        for tr in self.tracks:
            dt = max(0.0, now - tr["t"])
            pred_y = tr["y"] + tr["vy"] * dt + 0.5 * accel_y * dt * dt
            max_dy = max(65.0, (1100.0 * scale_y) * dt + 35.0)
            best_i = None
            best_score = 1e9

            for idx, (rx, ry) in enumerate(raw_notes):
                if idx in used_raw:
                    continue
                dy = ry - tr["y"]
                if abs(rx - tr["x"]) <= dx_tol and (-8.0 * scale_y <= dy <= max_dy):
                    score = abs(rx - tr["x"]) + abs(ry - pred_y) * 0.5
                    if score < best_score:
                        best_score = score
                        best_i = idx

            if best_i is not None:
                rx, ry = raw_notes[best_i]
                used_raw.add(best_i)
                # Only update vertical velocity when note visibly drops (ignore duplicate 60Hz frames!)
                dt_vel = now - tr["t_vel_ref"]
                dy_vel = float(ry) - tr["y_vel_ref"]
                if dy_vel >= max(4.0, 5.0 * scale_y) and dt_vel >= 0.008:
                    inst_vy = dy_vel / dt_vel
                    v_lo = 180.0 * max(0.35, scale_y)
                    v_hi = 1050.0 * max(0.35, scale_y)
                    clamped_vy = max(v_lo, min(v_hi, inst_vy))
                    smoothed = 0.55 * clamped_vy + 0.45 * tr["vy"]
                    # Gravity floor: falling note cannot slow down mid-air
                    tr["vy"] = max(tr["vy"] - 20.0 * scale_y, smoothed)
                    tr["y_vel_ref"] = float(ry)
                    tr["t_vel_ref"] = now
                tr["x"] = 0.55 * float(rx) + 0.45 * tr["x"]
                tr["y"] = float(ry)
                tr["t"] = now
                tr["seen"] += 1
                tr["age_missing"] = 0
                if ry >= impact_y and _is_confirmed(tr) and not tr["checked"]:
                    tr["checked"] = True
                    pad = max(10.0, 14.0 * scale_y)
                    if (bar_left - pad) <= tr["x"] <= (bar_right + pad):
                        self.notes_hit += 1
                    else:
                        self.notes_missed += 1
                    if self.committed_note_id == tr["id"]:
                        self.committed_note_id = None
                else:
                    kept.append(tr)
            else:
                tr["age_missing"] += 1
                if pred_y >= impact_y and _is_confirmed(tr) and not tr["checked"]:
                    tr["checked"] = True
                    pad = max(10.0, 14.0 * scale_y)
                    if (bar_left - pad) <= tr["x"] <= (bar_right + pad):
                        self.notes_hit += 1
                    else:
                        self.notes_missed += 1
                    if self.committed_note_id == tr["id"]:
                        self.committed_note_id = None
                elif pred_y < impact_y and dt <= 0.42 and tr["seen"] >= 2:
                    kept.append(tr)
                elif self.committed_note_id == tr["id"]:
                    self.committed_note_id = None

        spawn_y_limit = float(bar_top) * 0.85
        for idx, (rx, ry) in enumerate(raw_notes):
            if idx not in used_raw and float(ry) < spawn_y_limit:
                kept.append({
                    "id": self.next_track_id,
                    "x": float(rx),
                    "y": float(ry),
                    "y_start": float(ry),
                    "y_vel_ref": float(ry),
                    "t_vel_ref": now,
                    "vy": 360.0 * max(0.35, scale_y),
                    "t": now,
                    "seen": 1,
                    "age_missing": 0,
                    "checked": False,
                })
                self.next_track_id += 1

        self.tracks = kept

        upcoming = []
        for tr in self.tracks:
            if tr["checked"] or not _is_confirmed(tr):
                continue
            dt = max(0.0, now - tr["t"])
            cur_y = tr["y"] + tr["vy"] * dt + 0.5 * accel_y * dt * dt
            cur_vy = tr["vy"] + accel_y * dt
            dist_y = max(0.0, impact_y - cur_y)
            disc = cur_vy * cur_vy + 2.0 * accel_y * dist_y
            tti = (-cur_vy + math.sqrt(max(0.0, disc))) / max(1.0, accel_y)
            upcoming.append((float(tti), float(tr["x"]), float(cur_y), tr["id"]))

        upcoming.sort(key=lambda tup: tup[0])
        return upcoming


def _detect_pinion_bar(frame_rgb: np.ndarray, scanner: PinionScanner | None = None):
    """
    Locate Pinion's Aria catching bar `[bar_left..bar_right]` cleanly across pastel fill,
    crimson red miss-flash, and outer glowing borders while rejecting bright snow & idle hotbar.
    """
    h, w = frame_rgb.shape[:2]
    config_bar_h = int(getattr(config, "BAR_HEIGHT", 28))
    win_h = max(12, min(32, config_bar_h))

    if h > 360:
        # Cover both standard bar position (y~901..947) and auto-hidden hotbar position (y~952..997)
        y_lo = int(round(h * 0.870))
        y_hi = h
    elif h > 180:
        y_lo = int(h * 0.45)
        y_hi = h
    else:
        y_lo = 0
        y_hi = h
    if (y_hi - y_lo) < win_h:
        y_lo = max(0, y_hi - win_h)

    r_all = frame_rgb[y_lo:y_hi, :, 0].astype(np.int16)
    g_all = frame_rgb[y_lo:y_hi, :, 1].astype(np.int16)
    b_all = frame_rgb[y_lo:y_hi, :, 2].astype(np.int16)

    # Pinion's Aria bar spans cyan ([162,215,252]) -> lavender ([189,193,254]) -> pink ([213,166,255]);
    # unlike the translucent outer track (B <= 242 even during catch-start splash) or snow, the active
    # bar consistently hits high saturated luminance B >= 246 and B - min(R,G) >= 45 across >= 12 rows.
    hi_b_mask = (b_all >= 246) & ((b_all - np.minimum(r_all, g_all)) >= 45)
    row_hb = np.sum(hi_b_mask, axis=1)
    min_hb_row = max(45, int(round(w * 0.08)))

    best_y, best_sc = -1, -1
    for y_rel in range(0, r_all.shape[0] - win_h + 1):
        h_sum = int(np.sum(row_hb[y_rel:y_rel + win_h]))
        if h_sum >= win_h * min_hb_row and h_sum > best_sc:
            best_sc = h_sum
            best_y = y_lo + y_rel

    used_fallback = False
    bt = bb = -1
    bl = br = -1

    if best_y >= 0:
        med_h = float(np.median(row_hb[best_y - y_lo:best_y - y_lo + win_h]))
        thr = max(float(min_hb_row), med_h * 0.55)
        bt = best_y
        bb = best_y + win_h - 1
        while bt > y_lo and row_hb[bt - 1 - y_lo] >= thr:
            bt -= 1
        while bb < y_hi - 1 and row_hb[bb + 1 - y_lo] >= thr:
            bb += 1

        band = frame_rgb[bt:bb + 1].astype(np.int16)
        br_c, bg_c, bb_c = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        band_hb = (bb_c >= 246) & ((bb_c - np.minimum(br_c, bg_c)) >= 45)
        band_pink = (bb_c >= 235) & (br_c >= bg_c + 2) & ((bb_c - bg_c) >= 38)

        col_hb = np.mean(band_hb, axis=0) >= 0.42
        col_pink = np.mean(band_pink, axis=0) >= 0.35
        gap = max(18, int(round(w * 0.025)))
        runs = find_row_runs(col_hb, gap=gap)
        if runs:
            min_bar_w = max(85, int(round(w * 0.11)))
            max_span = int(round(w * 0.72))
            min_pink_cols = max(10, int(round(w * 0.02)))
            valid_runs = []
            for a, b_x in runs:
                rw = b_x - a + 1
                if not (min_bar_w <= rw <= max_span):
                    continue
                # Reject shadowed snow pockets ([199,208,254], G > R) by requiring genuine lavender-pink columns
                if int(np.sum(col_pink[a:b_x + 1])) < min_pink_cols:
                    continue
                if float(np.mean(col_hb[a:b_x + 1])) < 0.65:
                    continue
                valid_runs.append((a, b_x))

            if valid_runs:
                def _score_bar(ab):
                    a, b_x = ab
                    sc = float(np.sum(col_hb[a:b_x + 1])) + (b_x - a + 1) * 0.25
                    if scanner is not None and scanner.last_bar_l is not None and scanner.last_bar_r is not None:
                        prev_c = 0.5 * (scanner.last_bar_l + scanner.last_bar_r)
                        sc -= abs(0.5 * (a + b_x) - prev_c) * 0.25
                    return sc

                bl, br = max(valid_runs, key=_score_bar)

    # Active-catch fallbacks along tracked bar horizon: crimson miss-flash OR glowing rim
    if bl < 0 and scanner is not None and scanner.last_bar_l is not None and scanner.last_bar_top is not None:
        bt_est = int(scanner.last_bar_top)
        bb_est = int(scanner.last_bar_bottom)
        if 6 <= bt_est and bb_est + 6 < h:
            prev_c = 0.5 * (scanner.last_bar_l + scanner.last_bar_r)
            max_span = int(round(w * 0.72))
            min_bar_w = max(85, int(round(w * 0.11)))

            # 1. Crimson red miss-flash bar ([~198, 69, 81])
            f_band = frame_rgb[bt_est:bb_est + 1].astype(np.int16)
            fr_c, fg_c, fb_c = f_band[:, :, 0], f_band[:, :, 1], f_band[:, :, 2]
            crimson = (fr_c >= 165) & ((fr_c - fg_c) >= 45) & ((fr_c - fb_c) >= 35)
            col_crim = np.mean(crimson, axis=0) >= 0.45
            c_runs = [ab for ab in find_row_runs(col_crim, gap=18) if min_bar_w <= (ab[1] - ab[0] + 1) <= max_span]
            if c_runs:
                bl, br = min(c_runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - prev_c))
                if scanner.bar_widths:
                    med_w = int(round(float(np.median(scanner.bar_widths))))
                    rw_c = br - bl + 1
                    if 0.75 * med_w <= rw_c < med_w - 6:
                        cc_x = 0.5 * (bl + br)
                        bl = max(0, int(round(cc_x - 0.5 * (med_w - 1))))
                        br = min(w - 1, bl + med_w - 1)
                bt, bb = bt_est, bb_est
                used_fallback = True
            else:
                # 2. Glowing outer cyan/lavender top + bottom horizontal rim (when bar interior dims translucent)
                top_rim = frame_rgb[bt_est - 4:bt_est + 5].astype(np.int16)
                bot_rim = frame_rgb[bb_est - 4:bb_est + 5].astype(np.int16)
                t_mask = (top_rim[:, :, 2] >= 242) & ((top_rim[:, :, 2] - np.minimum(top_rim[:, :, 0], top_rim[:, :, 1])) >= 45)
                b_mask = (bot_rim[:, :, 2] >= 242) & ((bot_rim[:, :, 2] - np.minimum(bot_rim[:, :, 0], bot_rim[:, :, 1])) >= 45)
                col_rim = np.any(t_mask, axis=0) & np.any(b_mask, axis=0)
                r_runs = find_row_runs(col_rim, gap=max(5, int(round(w * 0.008))))
                cand_runs = [ab for ab in r_runs if min_bar_w <= (ab[1] - ab[0] + 1) <= max_span]
                if cand_runs:
                    bl, br = min(cand_runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - prev_c))
                    bt, bb = bt_est, bb_est
                    used_fallback = True

    # Stateless dimmed-bar fallback: locate paired top/bottom horizontal rim lines (~32..56px apart)
    if bl < 0 and hi_b_mask.shape[0] >= 24:
        min_rim_row = max(85, int(round(w * 0.11)))
        rim_rows = np.where(row_hb >= min_rim_row)[0]
        if len(rim_rows) >= 2:
            scale_ref = float(h) / max(300.0, float(getattr(config, "SCREEN_HEIGHT", 1080))) if h > 360 else float(w) / 762.0
            sep_lo = max(18, int(round(32.0 * max(0.35, scale_ref))))
            sep_hi = max(sep_lo + 12, int(round(58.0 * max(0.35, scale_ref))))
            yr_t = int(rim_rows[0])
            yr_b = int(rim_rows[-1])
            if sep_lo <= (yr_b - yr_t) <= sep_hi:
                top_sl = hi_b_mask[max(0, yr_t - 1):min(hi_b_mask.shape[0], yr_t + 4)]
                bot_sl = hi_b_mask[max(0, yr_b - 3):min(hi_b_mask.shape[0], yr_b + 2)]
                col_rim = np.any(top_sl, axis=0) & np.any(bot_sl, axis=0)
                min_bar_w = max(85, int(round(w * 0.11)))
                max_span = int(round(w * 0.72))
                r_runs = find_row_runs(col_rim, gap=max(5, int(round(w * 0.008))))
                cand_runs = [ab for ab in r_runs if min_bar_w <= (ab[1] - ab[0] + 1) <= max_span]
                if cand_runs:
                    if scanner is not None and scanner.last_bar_l is not None and scanner.last_bar_r is not None:
                        prev_c = 0.5 * (scanner.last_bar_l + scanner.last_bar_r)
                        bl, br = min(cand_runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - prev_c))
                    else:
                        bl, br = max(cand_runs, key=lambda ab: ab[1] - ab[0])
                    bt, bb = y_lo + yr_t, y_lo + yr_b
                    used_fallback = True

    if bl < 0:
        return False, -1, -1, -1, -1, -1

    raw_w = br - bl + 1
    cand_c = 0.5 * (bl + br)

    if scanner is not None:
        if scanner._last_scan_bt is not None and abs(bt - scanner._last_scan_bt) <= 4:
            scanner.stable_bt_count += 1
        else:
            scanner.stable_bt_count = 0
        scanner._last_scan_bt = bt

        if scanner.bar_widths:
            med_w = int(round(float(np.median(scanner.bar_widths))))
            scanner._center_jump_streak = 0

            if med_w >= 80 and (raw_w > med_w * 1.65 or raw_w < med_w * 0.70):
                scanner._width_outlier_streak += 1
                if scanner._width_outlier_streak < 3 and scanner.last_bar_l is not None:
                    if abs(bl - scanner.last_bar_l) <= abs(br - scanner.last_bar_r):
                        br = min(w - 1, bl + med_w - 1)
                    else:
                        bl = max(0, br - med_w + 1)
                    raw_w = br - bl + 1
            else:
                scanner._width_outlier_streak = 0
        else:
            scanner._center_jump_streak = 0

        if not used_fallback and (scanner._width_outlier_streak == 0 or scanner._width_outlier_streak >= 3):
            scanner.bar_widths.append(raw_w)
            if len(scanner.bar_widths) > 5:
                scanner.bar_widths.pop(0)
            if scanner._width_outlier_streak >= 3:
                scanner._width_outlier_streak = 0

    bc = (bl + br) // 2
    return True, bl, br, bc, bt, bb


def _detect_pinion_fish(
    frame_rgb: np.ndarray,
    w: int,
    h: int,
    bt: int,
    bb: int,
    scale_y: float = 1.0,
    last_fish_x: int = -1,
) -> tuple[bool, int]:
    """
    Detect Pinion's Aria fish needle using BOTH:
      1. Localized bright pastel wing emblem above `bar_top`.
      2. Cyan vertical needle column inside `[bt..bb]`.
    """
    margin_x = max(8, int(round(w * 0.025)))
    x0, x1 = margin_x, max(margin_x + 20, w - margin_x)

    band = frame_rgb[bt:bb + 1, x0:x1].astype(np.int16)
    br, bg, bb_ch = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    stem_mask = (bb_ch >= 242) & (bg >= 180) & (br <= 185)
    stem_cols = np.sum(stem_mask, axis=0)
    min_stem_h = max(4, (bb - bt + 1) // 3)
    stem_runs = [ab for ab in find_row_runs(stem_cols >= min_stem_h, gap=2) if (ab[1] - ab[0] + 1) <= max(16, int(round(w * 0.025)))]
    stem_xs = [x0 + (a + b_x) // 2 for a, b_x in stem_runs]

    # Wing emblem search strictly above bar_top glow
    wing_h = max(18, int(round(52.0 * scale_y)))
    wy0 = max(0, bt - wing_h)
    wy1 = max(wy0 + 4, bt - max(4, int(round(5.0 * scale_y))))
    wing = frame_rgb[wy0:wy1, x0:x1].astype(np.int16)
    wr_c, wg_c, wb_c = wing[:, :, 0], wing[:, :, 1], wing[:, :, 2]
    # Require high blue saturation over min(R,G) so snow ([195,204,224]) & daytime sky never match
    wmask = (wb_c >= 218) & ((wb_c - np.minimum(wr_c, wg_c)) >= 34) & (wr_c >= 160)
    wcols = np.sum(wmask, axis=0)
    min_w_h = max(4, int(round(wing.shape[0] * 0.12)))
    max_w_span = max(24, int(round(w * 0.075)))

    wing_cands = []
    for a, b_x in find_row_runs(wcols >= min_w_h, gap=3):
        span = b_x - a + 1
        if 3 <= span <= max_w_span:
            weights = np.maximum(1.0, wcols[a:b_x + 1].astype(np.float32))
            cx = int(round(x0 + float(np.sum(np.arange(a, b_x + 1) * weights) / np.sum(weights))))
            score = float(np.sum(wcols[a:b_x + 1]))
            if any(abs(cx - sx) <= 18 for sx in stem_xs):
                score += 600.0
            if last_fish_x >= 0:
                score -= abs(cx - last_fish_x) * 0.8
            wing_cands.append((score, cx))

    if wing_cands:
        _, best_wx = max(wing_cands, key=lambda tup: tup[0])
        return True, int(best_wx)

    if stem_xs:
        if last_fish_x >= 0:
            best_sx = min(stem_xs, key=lambda sx: abs(sx - last_fish_x))
        else:
            best_sx = max(stem_xs, key=lambda sx: int(stem_cols[sx - x0]))
        return True, int(best_sx)

    return False, -1


def _detect_raw_notes(
    frame_rgb: np.ndarray,
    bt: int,
    w: int,
    fish_x: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> list[tuple[int, int]]:
    """
    Detect compact falling musical notes in `[0 : bt - 4]` across night sky,
    daytime sky (`[115, 170, 230]`), and bright white snow while masking out the wing emblem.
    """
    sky_top = 0
    sky_bot = max(1, int(bt) - max(4, int(round(6.0 * scale_y))))
    if sky_bot - sky_top < max(20, int(round(28.0 * scale_y))):
        return []

    pad_x = max(8, int(round(w * 0.025)))
    x0, x1 = pad_x, max(pad_x + 32, w - pad_x)
    step = max(2, min(3, int(round(3.0 * min(scale_x, scale_y)))))

    # Downsample BEFORE int16 conversion (~9x faster than scanning all sky pixels then subsampling)
    sky = frame_rgb[sky_top:sky_bot:step, x0:x1:step].astype(np.int16)
    sr, sg, sb = sky[:, :, 0], sky[:, :, 1], sky[:, :, 2]

    # Reject daytime blue sky (G - R ~ +55) via G - R <= 26 & B - G >= 24; catch night notes (R>=125, B>=165)
    ds = ((sb >= 205) & (sr >= 136) & ((sg - sr) <= 26) & ((sb - sg) >= 24)) | (
        (sb >= 165) & (sr >= 122) & ((sb - sg) >= 28) & ((sb - sr) >= 22) & (sg <= 165)
    )

    if fish_x >= 0:
        wy0 = max(0, ((bt - int(round(52.0 * scale_y))) - sky_top) // step)
        fx_rel = (fish_x - x0) // step
        rad_d = max(4, int(round(32.0 * scale_x)) // step)
        fx_lo = max(0, fx_rel - rad_d)
        fx_hi = min(ds.shape[1], fx_rel + rad_d)
        if fx_hi > fx_lo and wy0 < ds.shape[0]:
            ds[wy0:, fx_lo:fx_hi] = False

    if ds.size == 0 or not np.any(ds):
        return []

    min_dim = max(2, int(round(2.5 * min(scale_x, scale_y))))
    min_w = max(9, int(round(12.0 * scale_x)))
    max_w = max(48, int(round(115.0 * scale_x)))
    min_h = max(8, int(round(10.0 * scale_y)))
    max_h = max(48, int(round(115.0 * scale_y)))
    min_area = max(5, int(round(8.0 * scale_x * scale_y)))

    raw_notes = []
    row_any = np.any(ds, axis=1)
    for y0_d, y1_d in find_row_runs(row_any, gap=2):
        if (y1_d - y0_d) < min_dim:
            continue
        sub = ds[y0_d:y1_d + 1, :]
        col_any = np.any(sub, axis=0)
        for x0_d, x1_d in find_row_runs(col_any, gap=2):
            if (x1_d - x0_d) < min_dim:
                continue
            area = int(np.sum(sub[:, x0_d:x1_d + 1]))
            nw = (x1_d - x0_d) * step
            nh = (y1_d - y0_d) * step
            if area >= min_area and min_w <= nw <= max_w and min_h <= nh <= max_h:
                nx = int(round(((x0_d + x1_d) * 0.5) * step)) + x0
                ny = int(round(((y0_d + y1_d) * 0.5) * step)) + sky_top
                raw_notes.append((nx, ny))
    return raw_notes


def detect_pinion(
    frame_rgb: np.ndarray,
    scanner: PinionScanner | None = None,
    now: float | None = None,
) -> dict:
    """
    Detect Pinion's Aria bar, wing/needle fish, falling notes, and return the
    Dual-Coverage + Velocity-Aware Timed Intercept target (`target_x`).
    """
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or frame_rgb.ndim < 3:
        return {
            "active": False,
            "bar_found": False,
            "bar_center": -1,
            "bar_left": -1,
            "bar_right": -1,
            "fish_found": False,
            "fish_x": -1,
            "target_x": -1,
            "is_note": False,
            "note_x": -1,
            "note_tti": None,
            "notes_hit": 0,
            "notes_missed": 0,
            "notes_active": 0,
            "frame_width": 0,
            "special_rod": "Pinion's Aria",
        }

    stateless = scanner is None
    if scanner is None:
        scanner = PinionScanner()

    curr = time.perf_counter() if now is None else float(now)
    h, w = frame_rgb.shape[:2]
    ref_bw = max(200.0, float(getattr(config, "BAR_WIDTH", 762)))
    ref_bh = max(300.0, float(getattr(config, "SCREEN_HEIGHT", 1080)))
    scale_x = max(0.35, float(w) / ref_bw)
    scale_y = max(0.35, float(h) / ref_bh) if h > 360 else scale_x

    bar_found, bl, br, bc, bt, bb = _detect_pinion_bar(frame_rgb, scanner=scanner)
    if bar_found:
        if scanner._last_bc is not None and scanner._last_bc_t > 0.0 and abs(bc - scanner._last_bc) >= 2:
            dt_b = curr - scanner._last_bc_t
            if 0.005 <= dt_b <= 0.25:
                v_raw = max(-2500.0, min(2500.0, (bc - scanner._last_bc) / dt_b))
                scanner.bar_vel_x = 0.50 * v_raw + 0.50 * scanner.bar_vel_x
            scanner._last_bc = bc
            scanner._last_bc_t = curr
        elif scanner._last_bc is None:
            scanner._last_bc = bc
            scanner._last_bc_t = curr
        elif (curr - scanner._last_bc_t) > 0.04:
            scanner.bar_vel_x *= 0.65

        scanner.last_bar_l = bl
        scanner.last_bar_r = br
        scanner.last_bar_top = bt
        scanner.last_bar_bottom = bb
        scanner.bar_age = 0
    else:
        scanner.bar_age += 1
        if scanner.last_bar_l is not None and scanner.bar_age <= 5:
            bl, br = scanner.last_bar_l, scanner.last_bar_r
            bc = (bl + br) // 2
            bt = scanner.last_bar_top if scanner.last_bar_top is not None else max(0, h - 36)
            bb = scanner.last_bar_bottom if scanner.last_bar_bottom is not None else h - 4
            bar_found = True
        else:
            scanner.last_bar_l = None
            scanner.last_bar_r = None
            scanner.bar_age = 0
            scanner.last_fish_x = -1
            scanner.fish_age = 0
            scanner.stable_bt_count = 0
            scanner.committed_note_id = None
            scanner._last_bc = None
            scanner.bar_vel_x = 0.0

    fish_found, fish_x = False, -1
    is_note = False
    note_x = -1
    note_tti = None
    upcoming = []

    if bar_found:
        max_jump = max(180, int(round(w * 0.35)))
        raw_ff, raw_fx = _detect_pinion_fish(
            frame_rgb, w, h, bt, bb, scale_y=scale_y, last_fish_x=scanner.last_fish_x
        )
        if raw_ff and scanner.last_fish_x >= 0 and abs(raw_fx - scanner.last_fish_x) > max_jump and scanner.fish_age < 2:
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

        raw_notes = _detect_raw_notes(frame_rgb, bt, w, fish_x, scale_x=scale_x, scale_y=scale_y)
        if scanner.bar_age == 0:
            upcoming = scanner.update_notes(raw_notes, curr, bt, bl, br, scale_y=scale_y)

    active = bool(bar_found) and (stateless or scanner.stable_bt_count >= 1 or bool(scanner.bar_widths and len(scanner.bar_widths) >= 2))

    # Predictive Dual-Coverage + Committed Velocity-Aware Timed Intercept planning
    target_x = fish_x if fish_x >= 0 else bc
    if bar_found and upcoming:
        tti, nx, _ny, nid = upcoming[0]
        note_x = int(round(nx))
        note_tti = round(tti, 4)
        bw = max(20.0, float(br - bl))
        half_bar = 0.5 * bw
        safe_margin = max(14.0, 0.14 * bw)
        safe_reach = max(8.0, half_bar - safe_margin)
        min_c = nx - safe_reach
        max_c = nx + safe_reach

        dual_tgt = float(np.clip(fish_x, min_c, max_c)) if fish_x >= 0 else float(nx)
        if scanner.committed_note_id == nid:
            # Stay committed to the active note intercept until it hits the bar without toggling
            target_x = int(round(dual_tgt))
            is_note = True
        elif fish_x < 0 or (min_c <= fish_x <= max_c):
            target_x = int(round(dual_tgt))
            if fish_x < 0:
                scanner.committed_note_id = nid
                is_note = True
        else:
            dx_needed = dual_tgt - float(bc)
            dir_sign = 1.0 if dx_needed >= 0.0 else -1.0
            v_away = max(0.0, -dir_sign * scanner.bar_vel_x)
            t_turn = v_away / (1300.0 * max(0.35, scale_x))
            eff_dist = abs(dx_needed) + 0.5 * v_away * t_turn
            t_move = t_turn + 2.0 * math.sqrt(eff_dist / (950.0 * max(0.35, scale_x))) + 0.14
            if tti <= t_move:
                scanner.committed_note_id = nid
                target_x = int(round(dual_tgt))
                is_note = True
    else:
        scanner.committed_note_id = None

    scanner.last_note_x = note_x
    scanner.last_note_tti = note_tti

    return {
        "active": bool(active),
        "bar_found": bool(bar_found),
        "bar_center": int(bc),
        "bar_left": int(bl),
        "bar_right": int(br),
        "fish_found": bool(fish_found),
        "fish_x": int(fish_x),
        "target_x": int(target_x),
        "is_note": bool(is_note),
        "note_x": int(note_x),
        "note_tti": note_tti,
        "notes_hit": int(scanner.notes_hit),
        "notes_missed": int(scanner.notes_missed),
        "notes_active": len(upcoming),
        "frame_width": int(w),
        "special_rod": "Pinion's Aria",
    }

"""Dual-edge gradient bar and sepia/star fish detector for Astraeus Serenade."""

import cv2
import numpy as np
from fischflow.core import config
from .common import parse_color_list, find_row_runs, _select_best_fish_run, create_multi_color_mask

def detect_astraeus(frame_rgb, bar_offset_y=18, bar_height=28,
                    left_colors=None, right_colors=None, bar_tol=10,
                    fish_colors=None, fish_tol=20,
                    arrow_colors=None, arrow_tol=15,
                    last_fish_x=-1, bar_width_history=None):
    """
    Deteksi minigame untuk joran Astraeus Serenade (FischFlow AstraMigrateColours):
    - Bar gradien: ujung kiri bernuansa emas/kuning (0xD8C55B / 0xCCC19A),
                   ujung kanan bernuansa ungu kosmis (0x9E59FF / 0x845AC0).
    - Ikan: garis cokelat / sepia (0x98816E / 0x8C7A7E / 0x434B5B).
    - Fallback panah (0x848587) jika garis ikan tertutup.
    """
    if frame_rgb is None or not hasattr(frame_rgb, 'shape') or len(frame_rgb.shape) < 3 or frame_rgb.size == 0:
        return {
            "active": False,
            "bar_found": False,
            "bar_center": -1,
            "bar_left": -1,
            "bar_right": -1,
            "fish_found": False,
            "fish_x": -1,
            "frame_width": 0,
            "special_rod": "Astraeus Serenade"
        }

    h, w, _ = frame_rgb.shape
    if w < 40 or h < 6:
        return {
            "active": False,
            "bar_found": False,
            "bar_center": -1,
            "bar_left": -1,
            "bar_right": -1,
            "fish_found": False,
            "fish_x": -1,
            "frame_width": w,
            "special_rod": "Astraeus Serenade"
        }

    # Potong area bar horizontal; dukung extended crop (90px) dengan isolasi track gelap + anti progress-bar
    is_ext_crop = h > bar_height + bar_offset_y + 10
    if is_ext_crop:
        scan_h = (h - 12) if h >= 80 else h
        sub = frame_rgb[:scan_h]
        sr, sg, sb = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        min_dark_row = max(75, int(w * 0.12))
        dk_rows = np.sum((sr < 62) & (sg < 58) & (sb < 74), axis=1) >= min_dark_row
        track_runs = [r for r in find_row_runs(dk_rows, gap=2) if (r[1] - r[0] + 1) >= 8]
        if not track_runs:
            return {
                "active": False, "bar_found": False, "bar_center": -1,
                "bar_left": -1, "bar_right": -1, "fish_found": False,
                "fish_x": -1, "frame_width": w, "special_rod": "Astraeus Serenade"
            }
        # Jika hampir seluruh tinggi gelap (frame sintetis dark bg), pakai window sekitar bar_offset_y
        ts, te = max(track_runs, key=lambda r: (r[1] - r[0] + 1))
        if (te - ts + 1) > bar_height + 24:
            y0 = max(0, min(sub.shape[0] - bar_height, bar_offset_y - 6))
            y1 = min(sub.shape[0], y0 + bar_height + 16)
        else:
            y0 = max(0, ts - 7)
            y1 = min(sub.shape[0], te + 4)
        bar_frame = sub[y0:y1]
    elif h >= bar_height + bar_offset_y - 2:
        bar_frame = frame_rgb[bar_offset_y:bar_offset_y + bar_height]
    else:
        bar_frame = frame_rgb

    # Resolusi default warna dari konfigurasi jika None / string / tuple
    if left_colors is None:
        left_colors = getattr(config, 'ASTRAEUS_BAR_LEFT_COLORS', '0xD8C55B, 0xCCC19A')
    left_colors = parse_color_list(left_colors)
    if not left_colors:
        left_colors = [getattr(config, 'ASTRAEUS_BAR_LEFT_COLOR', (216, 197, 91))]

    if right_colors is None:
        right_colors = getattr(config, 'ASTRAEUS_BAR_RIGHT_COLORS', '0x9E59FF, 0x845AC0')
    right_colors = parse_color_list(right_colors)
    if not right_colors:
        right_colors = [getattr(config, 'ASTRAEUS_BAR_RIGHT_COLOR', (158, 89, 255))]

    if fish_colors is None:
        fish_colors = getattr(config, 'ASTRAEUS_FISH_COLORS', '0x98816E, 0x8C7A7E, 0x434B5B')
    fish_colors = parse_color_list(fish_colors)
    if not fish_colors:
        fish_colors = [getattr(config, 'ASTRAEUS_FISH_COLOR', (152, 129, 110))]

    if arrow_colors is None:
        arrow_colors = [getattr(config, 'ASTRAEUS_ARROW_COLOR', (132, 133, 135))]
    arrow_colors = parse_color_list(arrow_colors)
    if not arrow_colors:
        arrow_colors = [(132, 133, 135)]

    is_full_frame = (w >= 600)

    # 1. Deteksi Bar Gradien / Track Arrows Astraeus (Emas di kiri, Ungu di kanan)
    mask_left = create_multi_color_mask(bar_frame, left_colors, bar_tol)
    mask_right = create_multi_color_mask(bar_frame, right_colors, bar_tol)

    col_left = np.sum(mask_left > 0, axis=0)
    col_right = np.sum(mask_right > 0, axis=0)

    left_runs = find_row_runs(col_left >= 2, gap=2)
    right_runs = find_row_runs(col_right >= 2, gap=2)

    has_left_arrow = False
    has_right_arrow = False
    l_min = int(round(w * (80.0 / 762.0)))
    l_max = int(round(w * (125.0 / 762.0)))
    r_min = int(round(w * (635.0 / 762.0)))
    r_max = int(round(w * (680.0 / 762.0)))
    if is_full_frame:
        has_left_arrow = any(l_min <= r[0] <= l_max for r in left_runs)
        has_right_arrow = any(r_min <= r[1] <= r_max for r in right_runs)
    track_arrows_present = has_left_arrow and has_right_arrow

    if track_arrows_present:
        p_left = min(l_max - 10, int(w * 0.16))
        p_right = max(p_left + 40, min(w - 1, int(w * 0.85)))
    else:
        p_left = 0
        p_right = w

    # 2. Deteksi Core Bintang Lavender-Putih (Celestial Star Marker)
    # Core bintang Astraeus memiliki karakteristik RGB: R>180, G>140, B>200, B-G>=20, R-G>=15
    bf_int = bar_frame.astype(np.int16)
    core_mask = (
        (bar_frame[:, :, 0] > 180) &
        (bar_frame[:, :, 1] > 140) &
        (bar_frame[:, :, 2] > 200) &
        ((bf_int[:, :, 2] - bf_int[:, :, 1]) >= 20) &
        ((bf_int[:, :, 0] - bf_int[:, :, 1]) >= 15)
    ).astype(np.uint8)

    if track_arrows_present:
        core_mask[:, :p_left] = 0
        core_mask[:, p_right:] = 0

    total_core = int(np.sum(core_mask))
    max_core_cluster = 0
    if total_core >= 25:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(core_mask)
        if num_labels > 1:
            max_core_cluster = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
    has_real_core = (total_core >= 25 and max_core_cluster >= 15)

    bar_found = False
    bar_left = -1
    bar_right = -1
    bar_center = -1
    max_w = int(round(w * 0.84))

    # 3. Candidate pairs (gradient bar)
    # Bila ada border luar (Herculean >600px membungkus panah '<' / '>'), abaikan run panah dalam agar bar tidak terpotong
    has_outer_left = any(r[0] < l_min and r[1] < l_min for r in left_runs)
    has_outer_right = any(r[1] > r_max and r[0] > r_max for r in right_runs)
    cand_left_runs = [r for r in left_runs if not (has_outer_left and l_min <= r[0] and r[1] <= l_max)]
    cand_right_runs = [r for r in right_runs if not (has_outer_right and r_min <= r[0] and r[1] <= r_max)]

    candidate_pairs = []
    for l_run in cand_left_runs:
        for r_run in cand_right_runs:
            cl = l_run[0]
            cr = r_run[1]
            c_width = cr - cl
            # Rejection: stationary track arrows pair
            if track_arrows_present and (l_min <= cl <= l_max and r_min <= cr <= r_max):
                continue
            if 20 <= c_width <= max_w:
                l_mass = int(np.sum(col_left[l_run[0]:l_run[1]+1]))
                r_mass = int(np.sum(col_right[r_run[0]:r_run[1]+1]))
                total_mass = l_mass + r_mass
                candidate_pairs.append((cl, cr, c_width, total_mass, l_run, r_run))

    history = [x for x in (bar_width_history or []) if x > 0]
    if candidate_pairs:
        if history:
            med_hist = float(np.median(history))
            best = max(candidate_pairs, key=lambda p: (p[3] / (1.0 + 0.1 * abs(p[2] - med_hist))))
        else:
            best = max(candidate_pairs, key=lambda p: p[3])
        bar_left = best[0]
        bar_right = best[1]
        bar_center = bar_left + ((bar_right - bar_left) // 2)
        bar_found = True
    elif len(cand_left_runs) > 0 and len(cand_right_runs) > 0 and not track_arrows_present:
        cl = int(cand_left_runs[0][0])
        cr = int(cand_right_runs[-1][1])
        c_width = cr - cl
        if 20 <= c_width <= max_w:
            bar_left = cl
            bar_right = cr
            bar_center = bar_left + (c_width // 2)
            bar_found = True

    # History partial occlusion
    if not bar_found and history:
        known_w = int(np.median(history))
        valid_l_runs = [r for r in cand_left_runs if not (track_arrows_present and l_min <= r[0] <= l_max)]
        valid_r_runs = [r for r in cand_right_runs if not (track_arrows_present and r_min <= r[1] <= r_max)]
        l_mass = sum(int(np.sum(col_left[r[0]:r[1]+1])) for r in valid_l_runs) if valid_l_runs else 0
        r_mass = sum(int(np.sum(col_right[r[0]:r[1]+1])) for r in valid_r_runs) if valid_r_runs else 0

        if l_mass >= 4 and l_mass >= r_mass and valid_l_runs:
            bar_left = int(valid_l_runs[0][0])
            bar_right = min(w - 1, bar_left + known_w)
            bar_center = bar_left + ((bar_right - bar_left) // 2)
            bar_found = True
        elif r_mass >= 4 and valid_r_runs:
            bar_right = int(valid_r_runs[-1][1])
            bar_left = max(0, bar_right - known_w)
            bar_center = bar_left + ((bar_right - bar_left) // 2)
            bar_found = True

    # 4. Structural Track Contrast (FischFlow FindBarRelative)
    # Dijalankan jika track minigame atau star core terkonfirmasi
    if not bar_found and (track_arrows_present or has_real_core):
        col_lum = np.mean(bar_frame, axis=(0, 2))
        track_vals = col_lum[p_left:p_right]
        if len(track_vals) > 20:
            bg_lum = float(np.percentile(track_vals, 25))
            peak_lum = float(np.percentile(track_vals, 95))
            elev = peak_lum - bg_lum
            if elev >= 6.0:
                thr = bg_lum + min(6.0, max(3.5, elev * 0.25))
                above = (col_lum > thr)
                above[:p_left] = False
                above[p_right:] = False
                elev_runs = find_row_runs(above, gap=8)
                valid_elev = [r for r in elev_runs if 20 <= (r[1] - r[0] + 1) <= max_w]
                if valid_elev:
                    if history:
                        med_w = float(np.median(history))
                        best_run = min(valid_elev, key=lambda r: abs((r[1] - r[0] + 1) - med_w))
                    else:
                        best_run = max(valid_elev, key=lambda r: (r[1] - r[0] + 1))
                    bar_left = int(best_run[0])
                    bar_right = int(best_run[1])
                    bar_center = (bar_left + bar_right) // 2
                    bar_found = True

    # 5. Standard White Bar Fallback (hanya jika latar memiliki area track gelap agar UI terang/emote tidak false positive)
    if not bar_found:
        bfr, bfg, bfb = bar_frame[:, :, 0], bar_frame[:, :, 1], bar_frame[:, :, 2]
        has_bf_dark = int(np.sum(np.sum((bfr < 65) & (bfg < 65) & (bfb < 75), axis=0) >= max(2, bar_frame.shape[0] // 3))) >= max(35, int(w * 0.08))
        if has_bf_dark:
            lower_std = np.clip(np.array(config.COLOR_BAR) - config.COLOR_BAR_TOLERANCE, 0, 255)
            upper_std = np.clip(np.array(config.COLOR_BAR) + config.COLOR_BAR_TOLERANCE, 0, 255)
            mask_std = cv2.inRange(bar_frame, lower_std, upper_std)
            col_std = np.sum(mask_std > 0, axis=0)
            std_runs = find_row_runs(col_std >= 2, gap=3)
            valid_std = [r for r in std_runs if 20 <= (r[1] - r[0] + 1) <= max_w]
            if valid_std:
                best_std = max(valid_std, key=lambda r: (r[1] - r[0] + 1))
                bar_left = int(best_std[0])
                bar_right = int(best_std[1])
                bar_center = (bar_left + bar_right) // 2
                bar_found = True

    # Active gate: Jika tidak ada bar, tidak ada track arrows, dan tidak ada star core -> bukan minigame
    if not bar_found and not track_arrows_present and not has_real_core:
        return {
            "active": False,
            "bar_found": False,
            "bar_center": -1,
            "bar_left": -1,
            "bar_right": -1,
            "fish_found": False,
            "fish_x": -1,
            "frame_width": w,
            "special_rod": "Astraeus Serenade"
        }

    # 6. Deteksi Ikan / Target Marker Astraeus (Celestial Star Marker Core + Sepia Aura + Fallback Panah)
    fish_found = False
    fish_x = -1
    if has_real_core:
        core_cols = np.sum(core_mask > 0, axis=0)
        core_runs = find_row_runs(core_cols >= 2, gap=10)
        valid_core = [r for r in core_runs if (r[1] - r[0] + 1) <= 65]
        if valid_core:
            best_c = max(valid_core, key=lambda r: int(np.sum(core_cols[r[0]:r[1]+1])))
            fish_x = int((best_c[0] + best_c[1]) // 2)
            fish_found = True

    if not fish_found:
        mask_fish = create_multi_color_mask(bar_frame, fish_colors, fish_tol)
        combined_fish = cv2.bitwise_or(mask_fish, (core_mask * 255).astype(np.uint8))
        if track_arrows_present:
            combined_fish[:, :p_left] = 0
            combined_fish[:, p_right:] = 0
        col_fish = np.sum(combined_fish > 0, axis=0)
        fish_runs = find_row_runs(col_fish >= 2, gap=10)
        valid_fish_runs = [r for r in fish_runs if (r[1] - r[0] + 1) <= 65]

        if valid_fish_runs:
            max_mass = max(int(np.sum(col_fish[r[0]:r[1]+1])) for r in valid_fish_runs)
            significant_runs = [r for r in valid_fish_runs if int(np.sum(col_fish[r[0]:r[1]+1])) >= max(4, int(max_mass * 0.25))]
            candidates = significant_runs if significant_runs else valid_fish_runs
            if last_fish_x >= 0:
                nearby_runs = [r for r in candidates if abs(((r[0] + r[1]) / 2.0) - last_fish_x) <= 55]
                if nearby_runs:
                    best_run = min(nearby_runs, key=lambda r: abs(((r[0] + r[1]) / 2.0) - last_fish_x))
                else:
                    best_run = max(candidates, key=lambda r: int(np.sum(col_fish[r[0]:r[1]+1])))
            else:
                best_run = max(candidates, key=lambda r: int(np.sum(col_fish[r[0]:r[1]+1])))
            fish_x = int((best_run[0] + best_run[1]) // 2)
            fish_found = True
        else:
            mask_arrow = create_multi_color_mask(bar_frame, arrow_colors, arrow_tol)
            if track_arrows_present:
                mask_arrow[:, :p_left] = 0
                mask_arrow[:, p_right:] = 0
            col_arrow = np.sum(mask_arrow > 0, axis=0)
            fx_arrow = _select_best_fish_run(col_arrow, w, last_fish_x=last_fish_x, min_col_h=2, gap=2)
            if fx_arrow >= 0:
                fish_x = fx_arrow
                fish_found = True

    active = (track_arrows_present or has_real_core or bar_found)
    return {
        "active": active,
        "bar_found": bar_found,
        "bar_center": bar_center,
        "bar_left": bar_left,
        "bar_right": bar_right,
        "fish_found": fish_found,
        "fish_x": fish_x,
        "frame_width": w,
        "special_rod": "Astraeus Serenade"
    }


"""Bar, fish marker, and track scanner for Tryhard Rod."""

import cv2
import numpy as np
from fischflow.core import config
from .common import parse_color_list, rod_cap, find_row_runs, merge_runs

def try_track_px(px):
    """
    Mengecek apakah satu pixel merupakan warna track merah gelap.
    Sesuai TryTrackPx() di FischFlow:
    R + 16 >= B and R < 70 and B < 70 and G >= 18 and (G < 40 or (G < 48 and R >= G))
    """
    r, g, b = int(px[0]), int(px[1]), int(px[2])
    return (r + 16 >= b and r < 70 and b < 70 and g >= 18 and (g < 40 or (g < 48 and r >= g)))


def try_track_at(frame_rgb, bar_offset_y, x, w, h_bar, extra_track=None, extra_track_tol=20):
    """
    Mengecek apakah kolom X pada baris 30%, 50%, 70% cocok dengan warna track.
    Sesuai TryTrackAt() & TryTrackAtX() di FischFlow.
    """
    xi = int(round(x))
    if xi < 0 or xi >= w:
        return False
    tk_n = 0
    total_h = frame_rgb.shape[0]
    for y_pct in [0.30, 0.50, 0.70]:
        y = bar_offset_y + int(h_bar * y_pct)
        if y >= total_h:
            continue
        px = frame_rgb[y, xi]
        r, g, b = int(px[0]), int(px[1]), int(px[2])
        hit = (r + 16 >= b and r < 110 and b < 110 and (g < 65 or (g < 80 and r >= g)))
        if not hit and extra_track:
            for tr, tg, tb in extra_track:
                if abs(r - tr) <= extra_track_tol and abs(g - tg) <= extra_track_tol and abs(b - tb) <= extra_track_tol:
                    hit = True
                    break
        if hit:
            tk_n += 1
    return tk_n >= 2


def try_gap_bright(row_rgb, a, b, w):
    """
    Mengecek apakah celah antar run merupakan bar terang (red >= 140).
    Sesuai TryGapBright() di FischFlow.
    """
    ai = int(round(a))
    bi = int(round(b))
    if ai < 0 or bi >= len(row_rgb) or ai > bi or (bi - ai + 1) > w * 0.06:
        return False
    gap_red = row_rgb[ai:bi + 1, 0]
    gb_n = bi - ai + 1
    gb_hi = int(np.sum(gap_red >= 140))
    return (gb_hi == gb_n) or (gb_n <= w * 0.03 and gb_hi >= 2 and gb_hi * 5 >= gb_n)


def try_fish_line_at(frame_rgb, bar_offset_y, c, k, w, h_bar):
    """
    Memvalidasi kontras garis ikan terhadap tetangga kiri/kanan.
    Sesuai TryFishLineAt() di FischFlow.
    """
    ci = int(round(c))
    if ci < 0 or ci >= w:
        return False
    ki = int(round(k))
    ca = (ci - ki) if (ci - ki) >= 0 else None
    cb = (ci + ki) if (ci + ki) < w else None
    if ca is None and cb is None:
        return False

    n = 0
    total_h = frame_rgb.shape[0]
    for y_pct in [0.30, 0.50, 0.70]:
        y = bar_offset_y + int(h_bar * y_pct)
        if y >= total_h:
            continue
        row = frame_rgb[y]
        v = row[ci].astype(int)
        a = row[ca].astype(int) if ca is not None else None
        b = row[cb].astype(int) if cb is not None else None
        if a is None:
            a = b
        if b is None:
            b = a
        if a is None:
            continue
        mid = (a + b) / 2.0
        diff = np.max(np.abs(v - mid))
        if diff >= 8:
            n += 1
    return n >= 2


def tryhard_scan(frame_rgb, last_fish_x=-1, bar_offset_y=18, bar_height=28, window_height=1080,
                 extra_bar_colors=None, extra_bar_tol=20,
                 extra_fish_colors=None, extra_fish_tol=14,
                 extra_track_colors=None, extra_track_tol=20):
    """
    Implementasi penuh algoritma deteksi Tryhard Rod dari FischFlow:
    TryhardScan() dan TryhardScanX().
    
    Tahapan:
    1. Mencari marker ikan di 3 baris di ATAS bar (tfO = ~3, 5, 7 px).
       Warna target TryPrmF: 0x2F020C (47, 2, 12), tol 14.
    2. Mencari bar di 3 baris di DALAM bar (30%, 50%, 70% tinggi bar).
       Warna target:
         - TryPrm1: 0x33030B (51, 3, 11), tol 14
         - TryPrm2: 0x5F020A (95, 2, 10), tol 30
         - TryPrm3: 0xBE0C0E (190, 12, 14), tol 66
       Menggabungkan potongan bar yang terang (TryGapBright), memvalidasi batas track (TryTrackAt),
       dan menyesuaikan batas bar gelap (Red avg <= 90).
    3. Fallback 1: Jika ikan belum ditemukan di atas bar, cari celah gelap di dalam bar merah terang.
    4. Fallback 2: Jika masih belum ditemukan, cari garis ikan di track luar (0x3A0608).
    
    Mengembalikan: (bar_found, bar_left, bar_right, bar_center, fish_x)
    """
    if frame_rgb is None or not hasattr(frame_rgb, 'shape') or len(frame_rgb.shape) < 3:
        return False, -1, -1, -1, -1
    total_h, w, _ = frame_rgb.shape
    if w < 40 or total_h < 6:
        return False, -1, -1, -1, -1
    h_bar = bar_height

    tf_max_w = round(w * 0.02)
    tf_near = round(w * 0.003) + 1

    # -------------------------------------------------------------------------
    # 1. Deteksi Marker Ikan di Atas Bar (3 baris sampling)
    # -------------------------------------------------------------------------
    tfC = []
    offsets = [round(window_height * 0.0028), round(window_height * 0.0049), round(window_height * 0.0069)]
    for tf_i, tf_o in enumerate(offsets):
        if tf_o < 1 or tf_o > bar_offset_y:
            continue
        row_y = bar_offset_y - tf_o
        if row_y < 0 or row_y >= total_h:
            continue
        row_rgb = frame_rgb[row_y]

        # Target built-in TryPrmF: 0x2F020C (47, 2, 12), tol 14
        target_f = np.array([47, 2, 12])
        mask_f = np.all(np.abs(row_rgb.astype(int) - target_f) <= 14, axis=-1)
        runs_f = find_row_runs(mask_f, gap=1)

        # Tambahkan extra fish colors jika ada
        if extra_fish_colors:
            for f_rgb in extra_fish_colors:
                mask_ef = np.all(np.abs(row_rgb.astype(int) - np.array(f_rgb)) <= extra_fish_tol, axis=-1)
                runs_ef = find_row_runs(mask_ef, gap=1)
                runs_f.extend(runs_ef)
            runs_f = merge_runs(runs_f, gap=1)

        for s, e in runs_f:
            run_len = e - s + 1
            if 3 <= run_len <= tf_max_w:
                tfC.append(((s + e) / 2.0, tf_i))

    # Jika extra fish colors digunakan, filter dengan TryFishLineAt
    if extra_fish_colors and len(extra_fish_colors) > 0:
        tv_k = round(w * 0.012) + 2
        tfC = [v for v in tfC if try_fish_line_at(frame_rgb, bar_offset_y, v[0], tv_k, w, h_bar)]

    tf_best = -1.0
    tf_best_d = 999999.0
    for c1, r1 in tfC:
        seen = {r1}
        for c2, r2 in tfC:
            if abs(c2 - c1) <= tf_near:
                seen.add(r2)
        # Konsensus: minimal 2 dari 3 baris melihat marker
        if len(seen) >= 2:
            tf_d = abs(c1 - last_fish_x) if last_fish_x >= 0 else abs(c1 - w / 2.0)
            if tf_d < tf_best_d:
                tf_best_d = tf_d
                tf_best = c1

    # -------------------------------------------------------------------------
    # 2. Deteksi Bar di Dalam Strip Bar (3 baris sampling: 30%, 50%, 70%)
    # -------------------------------------------------------------------------
    tb_gap = round(w * 0.006)
    tb_min_w = max(8, round(w * 0.012))
    tbLs = []
    tbRs = []

    # Target warna bar (TryPrm1, TryPrm2, TryPrm3)
    prm_bars = [
        (np.array([51, 3, 11]), 14),   # 0x33030B
        (np.array([95, 2, 10]), 30),   # 0x5F020A
        (np.array([190, 12, 14]), 66)  # 0xBE0C0E
    ]
    if extra_bar_colors:
        for b_rgb in extra_bar_colors:
            tol = rod_cap(b_rgb, extra_track_colors or [], extra_bar_tol)
            prm_bars.append((np.array(b_rgb), tol))

    for tb_i, y_pct in enumerate([0.30, 0.50, 0.70]):
        tb_y = bar_offset_y + int(h_bar * y_pct)
        if tb_y >= total_h:
            continue
        row_rgb = frame_rgb[tb_y]

        tbR = []
        for prm_target, prm_tol in prm_bars:
            mask = np.all(np.abs(row_rgb.astype(int) - prm_target) <= prm_tol, axis=-1)
            runs = find_row_runs(mask, gap=0)
            tbR.extend(runs)

        tbR.sort(key=lambda r: r[0])

        tbA = -1
        tbB = -1
        tbS = -1
        tbE = -1
        min_main_bar_w = max(32, round(w * 0.042))
        for s, e in tbR:
            gap_len = s - tbE - 1
            should_merge = False
            if tbS >= 0 and (gap_len <= tb_gap or try_gap_bright(row_rgb, tbE + 1, s - 1, w)):
                should_merge = True
                # Jangan menggabungkan pil ikan di tepi luar yang terpisah border netral gelap dari bar utama
                if gap_len >= 3 and tbE + 1 < s:
                    gap_seg = row_rgb[tbE + 1:s]
                    if int(np.max(gap_seg[:, 0])) <= 55:
                        left_len = tbE - tbS + 1
                        right_len = e - s + 1
                        if left_len >= min_main_bar_w and right_len <= tf_max_w:
                            should_merge = False
                        elif left_len <= tf_max_w and right_len >= min_main_bar_w:
                            # Buang fragmen pil kiri dan mulai bar utama dari fragmen kanan
                            tbS = s
                            tbE = e
                            continue
            if should_merge:
                if e > tbE:
                    tbE = e
            else:
                if tbS >= 0 and (tbE - tbS) > (tbB - tbA):
                    tbA = tbS
                    tbB = tbE
                tbS = s
                tbE = e
        if tbS >= 0 and (tbE - tbS) > (tbB - tbA):
            tbA = tbS
            tbB = tbE

        if tbA >= 0 and (tbB - tbA + 1) >= tb_min_w and (tbB - tbA + 1) <= w * 0.6:
            tbLs.append(tbA)
            tbRs.append(tbB)

    if len(tbLs) < 2:
        return False, -1, -1, -1, -1

    if len(tbLs) == 3:
        tbA = int(round(float(np.median(tbLs))))
        tbB = int(round(float(np.median(tbRs))))
    else:
        tbA = int(round(float(sum(tbLs) / len(tbLs))))
        tbB = int(round(float(sum(tbRs) / len(tbRs))))

    # Validasi track pembatas di kiri dan kanan bar
    tbO = round(w * 0.006) + 2
    tbTL = try_track_at(frame_rgb, bar_offset_y, tbA - tbO, w, h_bar, extra_track_colors, extra_track_tol)
    tbTR = try_track_at(frame_rgb, bar_offset_y, tbB + tbO, w, h_bar, extra_track_colors, extra_track_tol)
    track_ok = ((tbTL or tbA - tbO < 0) and (tbTR or tbB + tbO >= w) and (tbTL or tbTR))
    if not track_ok:
        # Fallback contrast check: jika track ambient lebih terang tetapi bar merah memiliki kontras terukur
        mid_y = min(total_h - 1, bar_offset_y + int(h_bar * 0.50))
        row_mid = frame_rgb[mid_y]
        pts = [int(round(tbA + (tbB - tbA) * (i + 1) / 10.0)) for i in range(1, 9)]
        pts = [p for p in pts if 0 <= p < w]
        if pts:
            bar_red = sum(int(row_mid[p, 0]) - max(int(row_mid[p, 1]), int(row_mid[p, 2])) for p in pts) / len(pts)
            tk_l = max(0, tbA - tbO)
            tk_r = min(w - 1, tbB + tbO)
            track_red_l = int(row_mid[tk_l, 0]) - max(int(row_mid[tk_l, 1]), int(row_mid[tk_l, 2]))
            track_red_r = int(row_mid[tk_r, 0]) - max(int(row_mid[tk_r, 1]), int(row_mid[tk_r, 2]))
            if bar_red >= 12 and (bar_red - min(track_red_l, track_red_r) >= 4):
                track_ok = True
        # Konsistensi multi-row sampling: jika 2 baris sampling menemukan bar di kolom yang sama
        if not track_ok and len(tbLs) >= 2:
            if abs(tbLs[0] - tbLs[1]) <= max(4, round(w * 0.015)) and abs(tbRs[0] - tbRs[1]) <= max(4, round(w * 0.015)):
                track_ok = True
    if not track_ok:
        return False, -1, -1, -1, -1

    # Penyesuaian batas bar gelap jika ikan berada di luar bar (hanya untuk bar lebar > 40px)
    if tf_best >= 0 and (tbB - tbA + 1) > 40:
        mid_y = bar_offset_y + int(h_bar * 0.50)
        if mid_y < total_h:
            row_mid = frame_rgb[mid_y]
            pts = [int(round(tbA + (tbB - tbA) * (i + 1) / 10.0)) for i in range(1, 9)]
            pts = [p for p in pts if 0 <= p < w]
            if pts:
                tb_sum = sum(int(row_mid[p, 0]) for p in pts)
                if tb_sum <= len(pts) * 90:
                    tb_ph = round(w * 0.006)
                    if tbA - tb_ph <= tf_best <= tbA + tb_ph + 2:
                        tbA = int(round(tf_best + tb_ph + 1))
                    elif tbB - tb_ph - 2 <= tf_best <= tbB + tb_ph:
                        tbB = int(round(tf_best - tb_ph - 1))

    if (tbB - tbA + 1) < tb_min_w:
        return False, -1, -1, -1, -1

    # -------------------------------------------------------------------------
    # 3. Fallback 1: Ikan di dalam bar merah terang (dark notch)
    # -------------------------------------------------------------------------
    if tf_best < 0:
        tqC = []
        x_lo = max(0, tbA + 2)
        x_hi = min(w - 1, tbB - 1)
        if x_hi > x_lo:
            for tq_i, y_pct in enumerate([0.30, 0.50, 0.70]):
                row_y = bar_offset_y + int(h_bar * y_pct)
                if row_y >= total_h:
                    continue
                seg = frame_rgb[row_y, x_lo:x_hi].astype(np.int16)
                r_s, g_s, b_s = seg[:, 0], seg[:, 1], seg[:, 2]
                bright_mask = (r_s > g_s + 60) & (r_s > b_s + 60)
                if int(np.sum(bright_mask)) < 8:
                    continue
                tq_ref = float(np.mean(r_s[bright_mask]))
                if tq_ref < 110:
                    continue

                dark_mask = (r_s < tq_ref * 0.72) & (g_s < 40) & (b_s < 40)
                for ds, de in find_row_runs(dark_mask, gap=0):
                    tq_s = x_lo + ds
                    tq_e = x_lo + de + 1
                    run_len = tq_e - tq_s
                    if 3 <= run_len <= tf_max_w:
                        cost = 100000 if (tq_s <= tbA + 2 or tq_e >= tbB - 1) else 0
                        tqC.append(((tq_s + tq_e - 1) / 2.0, tq_i, cost))

        tq_best_d = 999999.0
        for c1, r1, cost1 in tqC:
            seen = {r1}
            for c2, r2, cost2 in tqC:
                if abs(c2 - c1) <= tf_near:
                    seen.add(r2)
            if len(seen) >= 2:
                target_ref = last_fish_x if last_fish_x >= 0 else (tbA + tbB) / 2.0
                tq_d = abs(c1 - target_ref) + cost1
                if tq_d < tq_best_d:
                    tq_best_d = tq_d
                    tf_best = c1

        # Fallback 1b: Pil ikan putih terang ([215..255]) tepat di tengah bar merah terang
        if tf_best < 0 and x_hi > x_lo:
            bar_w = tbB - tbA + 1
            inner_pad = max(12, int(round(bar_w * 0.16)))
            wx_lo = tbA + inner_pad
            wx_hi = tbB - inner_pad + 1
            if wx_hi > wx_lo + 2 and bar_w >= 40:
                twC = []
                for tw_i, y_pct in enumerate([0.30, 0.50, 0.70]):
                    row_y = bar_offset_y + int(h_bar * y_pct)
                    if row_y >= total_h:
                        continue
                    seg = frame_rgb[row_y, x_lo:x_hi].astype(np.int16)
                    bright_mask = (seg[:, 0] > seg[:, 1] + 60) & (seg[:, 0] > seg[:, 2] + 60)
                    if int(np.sum(bright_mask)) < 8 or float(np.mean(seg[bright_mask, 0])) < 110:
                        continue
                    wseg = frame_rgb[row_y, wx_lo:wx_hi]
                    wmask = (wseg[:, 0] >= 215) & (wseg[:, 1] >= 200) & (wseg[:, 2] >= 200)
                    for ds, de in find_row_runs(wmask, gap=0):
                        rw = de - ds + 1
                        if 3 <= rw <= tf_max_w:
                            twC.append((wx_lo + (ds + de) / 2.0, tw_i))
                tw_best_d = 999999.0
                tw_near = max(tf_near, round(w * 0.012))
                for c1, r1 in twC:
                    seen = {r1}
                    for c2, r2 in twC:
                        if abs(c2 - c1) <= tw_near:
                            seen.add(r2)
                    if len(seen) >= 2:
                        target_ref = last_fish_x if last_fish_x >= 0 else (tbA + tbB) / 2.0
                        tw_d = abs(c1 - target_ref)
                        if tw_d < tw_best_d:
                            tw_best_d = tw_d
                            tf_best = c1

    # -------------------------------------------------------------------------
    # 4. Fallback 2: Ikan di track luar bar (TryPrmT: 0x3A0608)
    # -------------------------------------------------------------------------
    if tf_best < 0:
        ttC = []
        ttK = round(w * 0.003) + 2
        for tt_i, y_pct in enumerate([0.30, 0.50, 0.70]):
            row_y = bar_offset_y + int(h_bar * y_pct)
            if row_y >= total_h:
                continue
            row_rgb = frame_rgb[row_y]
            t_target = np.array([58, 6, 8])
            mask_t = np.all(np.abs(row_rgb.astype(int) - t_target) <= 14, axis=-1)
            runs_t = find_row_runs(mask_t, gap=1)
            for s, e in runs_t:
                run_len = e - s + 1
                if run_len < 2 or run_len > tf_max_w:
                    continue
                if e >= tbA - tbO and s <= tbB + tbO:
                    continue
                if s - ttK < 0 or e + ttK >= w:
                    continue
                if try_track_px(row_rgb[s - ttK]) and try_track_px(row_rgb[e + ttK]):
                    ttC.append(((s + e) / 2.0, tt_i))

        tt_best_d = 999999.0
        for c1, r1 in ttC:
            seen = {r1}
            for c2, r2 in ttC:
                if abs(c2 - c1) <= tf_near:
                    seen.add(r2)
            if len(seen) >= 2:
                target_ref = last_fish_x if last_fish_x >= 0 else (tbA + tbB) / 2.0
                tt_d = abs(c1 - target_ref)
                if tt_d < tt_best_d:
                    tt_best_d = tt_d
                    tf_best = c1

    # -------------------------------------------------------------------------
    # 5. Fallback 3: Pil ikan crimson gelap di atas track terang/pasir/tepi bar
    # -------------------------------------------------------------------------
    if tf_best < 0:
        tpC = []
        for tp_i, y_pct in enumerate([0.30, 0.50, 0.70]):
            row_y = bar_offset_y + int(h_bar * y_pct)
            if row_y >= total_h:
                continue
            row_i16 = frame_rgb[row_y].astype(np.int16)
            r_arr, g_arr, b_arr = row_i16[:, 0], row_i16[:, 1], row_i16[:, 2]
            chrom = r_arr - np.maximum(g_arr, b_arr)
            mask_p = (chrom >= 24) & (r_arr >= 42) & (r_arr <= 105) & (g_arr <= 32) & (b_arr <= 32)
            for s, e in find_row_runs(mask_p, gap=1):
                run_len = e - s + 1
                if run_len < 2 or run_len > tf_max_w:
                    continue
                if e >= tbA - 1 and s <= tbB + 1:
                    continue
                # Pastikan diapit border kapsul gelap/track netral di kiri dan kanan (atau 1 sisi jika terpotong slash miring)
                l_lo, l_hi = max(0, s - 4), max(1, s)
                r_lo, r_hi = min(w - 1, e + 1), min(w, e + 5)
                l_dark_border = (s > 1) and (int(np.min(r_arr[l_lo:l_hi])) <= 46) and (int(np.min(chrom[l_lo:l_hi])) <= 18)
                r_dark_border = (e < w - 2) and (int(np.min(r_arr[r_lo:r_hi])) <= 46) and (int(np.min(chrom[r_lo:r_hi])) <= 18)
                l_ok = (s <= 1) or (int(np.min(chrom[l_lo:l_hi])) < 20 and int(np.min(g_arr[l_lo:l_hi])) < 90)
                r_ok = (e >= w - 2) or (int(np.min(chrom[r_lo:r_hi])) < 20 and int(np.min(g_arr[r_lo:r_hi])) < 90)
                if run_len >= 3 and l_ok and r_ok:
                    tpC.append(((s + e) / 2.0, tp_i))
                elif (l_dark_border or r_dark_border) and int(np.max(chrom[s:e + 1])) >= 28:
                    tpC.append(((s + e) / 2.0, tp_i))

        tp_best_d = 999999.0
        tp_near = max(tf_near, round(w * 0.011))
        for c1, r1 in tpC:
            seen = {r1}
            for c2, r2 in tpC:
                if abs(c2 - c1) <= tp_near:
                    seen.add(r2)
            if len(seen) >= 2:
                target_ref = last_fish_x if last_fish_x >= 0 else (tbA + tbB) / 2.0
                tp_d = abs(c1 - target_ref)
                if tp_d < tp_best_d:
                    tp_best_d = tp_d
                    tf_best = c1

    bar_center = (tbA + tbB) // 2
    fish_x = int(round(tf_best)) if tf_best >= 0 else -1
    return True, tbA, tbB, bar_center, fish_x


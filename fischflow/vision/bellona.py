"""Dual-bar luminance profiling scanner for Bellona Waraxe."""

import cv2
import numpy as np
from fischflow.core import config
from .common import find_row_runs

def detect_bellona(frame_rgb, bar_offset_y=None, bar_height=None, step=4):
    """
    Deteksi minigame bar khusus Bellona's Waraxe.
    Porting presisi dari fungsi BellonaScan() di FischFlow (lines 8202-8389).
    Membagi lebar capture menjadi 2 separuh (Side 1 = Left Click, Side 2 = Right Click).
    Melakukan profiling rata-rata luminansi kolom, prefix sum, histogram background (20%)
    dan peak (98%), thresholding kontras, serta deteksi fish notch gelap di dalam bar.
    """
    empty_result = {
        "active": False,
        "bel_res": 0,
        "bel_seen": False,
        "bel_ok": [False, False],
        "bel_a": [0, 0],
        "bel_b": [0, 0],
        "bel_f": [-1, -1],
        "side1": {
            "ok": False, "bar_found": False, "bar_left": 0, "bar_right": 0,
            "bar_center": -1, "bar_width": 0, "fish_found": False, "fish_x": -1
        },
        "side2": {
            "ok": False, "bar_found": False, "bar_left": 0, "bar_right": 0,
            "bar_center": -1, "bar_width": 0, "fish_found": False, "fish_x": -1
        },
        "bar_found": False,
        "bar_left": -1,
        "bar_right": -1,
        "bar_center": -1,
        "fish_found": False,
        "fish_x": -1,
        "frame_width": 0,
        "special_rod": "Bellona's Waraxe"
    }

    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
        return empty_result

    h, w = frame_rgb.shape[:2]
    if w <= 0 or h <= 0:
        res = dict(empty_result)
        res["frame_width"] = w
        return res

    # Penanganan padding bar_top_extra
    bar_top_extra = getattr(config, 'BAR_TOP_EXTRA', 18)
    config_bar_h = getattr(config, 'BAR_HEIGHT', 28)

    if bar_offset_y is None:
        if h >= config_bar_h + bar_top_extra - 2:
            bar_offset_y = bar_top_extra
            bar_height = config_bar_h
        else:
            bar_offset_y = 0
            bar_height = h
    if bar_height is None:
        bar_height = min(h - bar_offset_y, config_bar_h)

    if bar_offset_y >= h or bar_height <= 0:
        res = dict(empty_result)
        res["frame_width"] = w
        return res

    # Crop bagian strip bar vertikal
    bar_strip = frame_rgb[bar_offset_y:min(h, bar_offset_y + bar_height)]
    h_bar = bar_strip.shape[0]
    if h_bar <= 0:
        res = dict(empty_result)
        res["frame_width"] = w
        return res

    if step <= 0:
        step = 4
    ncol = w // step
    if ncol < 2:
        res = dict(empty_result)
        res["frame_width"] = w
        return res

    # Sampling vertikal: y dari 5 sampai h_bar - 5 dengan interval 4 (FischFlow)
    y_indices = list(range(5, h_bar - 5, 4))
    if not y_indices:
        # Fallback jika bar sangat tipis / h_bar kecil
        y_indices = [max(0, min(h_bar - 1, h_bar // 2))]

    # Profiling luminansi rata-rata per kolom: col[i]
    # Mendukung input 2D (grayscale), 3D 1-channel, 3D 3-channel (RGB), 3D 4-channel (RGBA/BGRA)
    x_indices = np.arange(ncol) * step
    if bar_strip.ndim == 2:
        sub = bar_strip[y_indices, :][:, x_indices]
        lum = sub.astype(np.int32)
    elif bar_strip.ndim == 3:
        if bar_strip.shape[2] >= 3:
            sub = bar_strip[y_indices, :][:, x_indices, :3]
            lum = (sub[:, :, 0].astype(np.int32) + sub[:, :, 1].astype(np.int32) + sub[:, :, 2].astype(np.int32)) // 3
        elif bar_strip.shape[2] == 1:
            sub = bar_strip[y_indices, :][:, x_indices, 0]
            lum = sub.astype(np.int32)
        else:
            res = dict(empty_result)
            res["frame_width"] = w
            return res
    else:
        res = dict(empty_result)
        res["frame_width"] = w
        return res

    col = (np.sum(lum, axis=0) // len(y_indices)).astype(np.int32)

    # Prefix sum untuk query rata-rata luminansi rentang [bestS, bestE] secara O(1)
    pref = np.zeros(ncol + 1, dtype=np.int64)
    pref[1:] = np.cumsum(col)

    halfc = ncol // 2
    gapmax = int(round(ncol * 0.035))
    if gapmax < 4:
        gapmax = 4
    minw = int(round(halfc * 0.15))
    maxw = int(round(halfc * 0.85))

    bel_seen = False
    bel_a = [0, 0]
    bel_b = [0, 0]
    bel_f = [-1, -1]
    bel_ok = [False, False]

    for sd_idx in (0, 1):
        sd = sd_idx + 1  # 1 for side1, 2 for side2
        lo = 0 if sd == 1 else halfc
        hi = halfc if sd == 1 else ncol

        k = hi - lo
        if k <= 0:
            continue

        # Histogram 64 bin: col[i] // 4
        sub_col = col[lo:hi]
        bi_vals = np.clip(sub_col // 4, 0, 63)
        hist = np.bincount(bi_vals, minlength=64)

        # Background percentile (20%)
        need_bg = int(round(k * 0.20))
        acc = 0
        bg = 0
        for bi in range(64):
            acc += hist[bi]
            if acc >= need_bg:
                bg = bi * 4
                break

        # Peak percentile (98%)
        need_pk = int(round(k * 0.98))
        acc = 0
        pk = 255
        for bi in range(64):
            acc += hist[bi]
            if acc >= need_pk:
                pk = bi * 4
                break

        thr = bg + ((pk - bg) * 0.40)
        if thr < bg + 25:
            thr = bg + 25

        best_len = 0
        best_s = -1
        best_e = -1
        rs = -1
        re = -1
        gap = 0

        for i in range(lo, hi):
            if col[i] >= thr:
                if rs < 0:
                    rs = i
                re = i
                gap = 0
            elif rs >= 0:
                gap += 1
                if gap > gapmax:
                    if re - rs > best_len:
                        best_len = re - rs
                        best_s = rs
                        best_e = re
                    rs = -1
                    gap = 0

        if rs >= 0 and (re - rs > best_len):
            best_len = re - rs
            best_s = rs
            best_e = re

        barw = best_len + 1
        best_in = float(pref[best_e + 1] - pref[best_s]) / barw if best_s >= 0 else 0.0
        best_sc = best_in - bg

        if best_s >= 0 and minw <= barw <= maxw and best_sc >= 28:
            bel_seen = True

        if best_s >= 0 and minw <= barw <= maxw and best_sc >= 120:
            bel_a[sd_idx] = int(best_s * step)
            bel_b[sd_idx] = int(best_e * step)
            bel_ok[sd_idx] = True

            fhi = best_in * 0.62
            flo = (pk - bg) * 0.15
            if flo < 20:
                flo = 20.0
            flo = bg + flo
            wcap = int(round(halfc * 0.10))
            if wcap < 2:
                wcap = 2

            s0 = max(lo, best_s - 3)
            s1 = min(hi - 1, best_e + 3)

            fbest = 99999.0
            fs = -1
            fe = -1
            cs = -1

            for i in range(s0, s1 + 2):
                isf = (i <= s1 and flo <= col[i] < fhi)
                if isf:
                    if cs < 0:
                        cs = i
                elif cs >= 0:
                    ce = i - 1
                    if (ce - cs <= wcap and cs > lo and ce < hi - 1
                            and col[cs - 1] >= fhi and col[ce + 1] >= fhi):
                        cm = float(pref[ce + 1] - pref[cs]) / (ce - cs + 1)
                        if cm < fbest:
                            fbest = cm
                            fs = cs
                            fe = ce
                    cs = -1

            if fs >= 0:
                bel_f[sd_idx] = int(((fs + fe) * step) // 2)

    bel_res = 2 if (bel_ok[0] or bel_ok[1]) else (1 if bel_seen else 0)
    active = bool(bel_res > 0)

    # Susun detail side 1 dan side 2
    s1_center = int((bel_a[0] + bel_b[0]) // 2) if bel_ok[0] else -1
    s1_w = int(bel_b[0] - bel_a[0]) if bel_ok[0] else 0
    side1 = {
        "ok": bool(bel_ok[0]),
        "bar_found": bool(bel_ok[0]),
        "bar_left": int(bel_a[0]),
        "bar_right": int(bel_b[0]),
        "bar_center": s1_center,
        "bar_width": s1_w,
        "fish_found": bool(bel_f[0] >= 0),
        "fish_x": int(bel_f[0])
    }

    s2_center = int((bel_a[1] + bel_b[1]) // 2) if bel_ok[1] else -1
    s2_w = int(bel_b[1] - bel_a[1]) if bel_ok[1] else 0
    side2 = {
        "ok": bool(bel_ok[1]),
        "bar_found": bool(bel_ok[1]),
        "bar_left": int(bel_a[1]),
        "bar_right": int(bel_b[1]),
        "bar_center": s2_center,
        "bar_width": s2_w,
        "fish_found": bool(bel_f[1] >= 0),
        "fish_x": int(bel_f[1])
    }

    # Atribut umum (kompatibilitas dengan API standar)
    common_bar_found = bool(bel_ok[0] or bel_ok[1])
    common_fish_found = bool(bel_f[0] >= 0 or bel_f[1] >= 0)
    if common_bar_found:
        common_bar_left = int(bel_a[0]) if bel_ok[0] else int(bel_a[1])
        common_bar_right = int(bel_b[1]) if bel_ok[1] else int(bel_b[0])
        common_bar_center = s1_center if bel_ok[0] else s2_center
    else:
        common_bar_left = -1
        common_bar_right = -1
        common_bar_center = -1
    common_fish_x = int(bel_f[0]) if bel_f[0] >= 0 else int(bel_f[1])

    return {
        "active": active,
        "bel_res": bel_res,
        "bel_seen": bel_seen,
        "bel_ok": list(bel_ok),
        "bel_a": list(bel_a),
        "bel_b": list(bel_b),
        "bel_f": list(bel_f),
        "side1": side1,
        "side2": side2,
        "bar_found": common_bar_found,
        "bar_left": common_bar_left,
        "bar_right": common_bar_right,
        "bar_center": common_bar_center,
        "fish_found": common_fish_found,
        "fish_x": common_fish_x,
        "frame_width": w,
        "special_rod": "Bellona's Waraxe"
    }


class BellonaScanner:
    """
    Stateful scanner untuk Bellona's Waraxe.
    Menyimpan history BelA, BelB, BelF, BelOK, BelSeen, serta failsafe counters.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.bel_seen = False
        self.bel_a = [0, 0]
        self.bel_b = [0, 0]
        self.bel_f = [-1, -1]
        self.bel_ok = [False, False]
        self.bel_res = 0

    def scan(self, frame_rgb, bar_offset_y=None, bar_height=None, step=4):
        res = detect_bellona(frame_rgb, bar_offset_y=bar_offset_y, bar_height=bar_height, step=step)
        self.bel_seen = res["bel_seen"]
        self.bel_a = list(res["bel_a"])
        self.bel_b = list(res["bel_b"])
        self.bel_f = list(res["bel_f"])
        self.bel_ok = list(res["bel_ok"])
        self.bel_res = res["bel_res"]
        return res


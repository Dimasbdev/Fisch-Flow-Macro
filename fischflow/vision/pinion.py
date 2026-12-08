"""Falling-note scanner, progress reader, and planner for Pinions Aria."""

import time
import cv2
import numpy as np
from fischflow.core import config
from .common import parse_color_list, find_row_runs, merge_runs, _select_best_fish_run, _neutral_white_mask, create_multi_color_mask
from .standard import _detect_standard_bar, _detect_standard_fish

# =============================================================================
# Algoritma & Helper Khusus Pinions Aria (FischFlow)
# =============================================================================

def note_hold_zone(run_width):
    """
    Sesuai NoteHoldZone(w) di FischFlow:
    z := w * 0.20
    if (z < 10) z := 10
    return z
    """
    return max(10.0, float(run_width) * 0.20)


def read_pinion_progress(frame_rgb, bar_offset_y=18, bar_height=28, window_height=1080):
    """
    Implementasi PinProgress() dari FischFlow:
    Membaca persentase tangkapan (0.0 .. 1.0) dari progress bar yang terletak di bawah fish bar.
    Menggunakan pencocokan warna segmen putih terisi (0xDEE4FA, tol 28, mode 2)
    dan ungu tersisa (0x998FE4, tol 30, mode 0).
    Mengembalikan nilai float 0.0 .. 1.0, atau -1.0 jika tidak terbaca.
    """
    if frame_rgb is None or not hasattr(frame_rgb, 'shape') or len(frame_rgb.shape) < 3:
        return -1.0
    h, w, _ = frame_rgb.shape
    if w < 40:
        return -1.0

    fish_bar_top = round(window_height / 1.1871)
    pn_prog_row = round(window_height * 0.9111) - fish_bar_top
    target_row = bar_offset_y + pn_prog_row
    if target_row < 4 or target_row + 4 >= h:
        return -1.0

    best = -1.0
    best_n = 0
    best_has_purple = False

    for r in range(target_row - 4, target_row + 5, 2):
        if r < 0 or r >= h:
            continue
        row = frame_rgb[r]
        r_ch = row[:, 0].astype(int)
        g_ch = row[:, 1].astype(int)
        b_ch = row[:, 2].astype(int)

        # Mode 2 White Match (0xDEE4FA, tol 28 atau terang seragam)
        match_w1 = (np.abs(r_ch - 222) <= 28) & (np.abs(g_ch - 228) <= 28) & (np.abs(b_ch - 250) <= 28)
        max_ch = np.maximum(np.maximum(r_ch, g_ch), b_ch)
        min_ch = np.minimum(np.minimum(r_ch, g_ch), b_ch)
        match_w2 = (r_ch > 200) & (g_ch > 200) & (b_ch > 200) & ((max_ch - min_ch) < 32)
        mask_white = match_w1 | match_w2

        # Mode 0 Purple Match (0x998FE4, tol 30)
        mask_purple = (np.abs(r_ch - 153) <= 30) & (np.abs(g_ch - 143) <= 30) & (np.abs(b_ch - 228) <= 30)

        white_runs = find_row_runs(mask_white, gap=2)
        purple_runs = find_row_runs(mask_purple, gap=2)

        row_best_n = 0
        row_best = -1.0
        row_has_purple = False

        # Cari pasangan run putih (completed) yang diikuti run ungu (remaining)
        for ws, we in white_runs:
            ww = we - ws + 1
            pw = 0
            for ps, pe in purple_runs:
                if ps >= we and (ps - we - 1) <= 6:
                    pw = pe - ps + 1
                    break
            cand_n = ww + pw
            cand_p = ww / float(cand_n)
            cand_hp = pw > 0
            if (cand_hp and not row_has_purple) or (cand_hp == row_has_purple and cand_n > row_best_n):
                row_best_n = cand_n
                row_best = cand_p
                row_has_purple = cand_hp

        # Evaluasi run ungu murni (kasus progress 0% atau awal tangkapan)
        for ps, pe in purple_runs:
            pw = pe - ps + 1
            if (not row_has_purple and pw > 0) or (row_has_purple and pw > row_best_n):
                row_best_n = pw
                row_best = 0.0
                row_has_purple = True

        if (row_has_purple and not best_has_purple) or (row_has_purple == best_has_purple and row_best_n > best_n):
            best_n = row_best_n
            best = row_best
            best_has_purple = row_has_purple

    if best_n < w * 0.15:
        return -1.0
    return best


def pin_marker_x(frame_rgb, bar_offset_y=18, bar_height=28, window_height=1080):
    """
    Sesuai PinMarkerX(cx) di FischFlow:
    Mencari marker magenta (0xC580FC, tol 36) pada baris PinRowsM
    dan cyan (0x5AF7F9, tol 45) pada baris PinRowsC.
    Mengembalikan koordinat X marker (atau -1 jika tidak ditemukan).
    """
    if frame_rgb is None or not hasattr(frame_rgb, 'shape') or len(frame_rgb.shape) < 3:
        return -1
    h, w, _ = frame_rgb.shape
    if w < 40:
        return -1

    pin_rows_m = [
        round(window_height * 0.030),
        round(window_height * 0.034),
        round(window_height * 0.026),
        round(window_height * 0.038),
        round(window_height * 0.042)
    ]
    pin_rows_c = [
        -round(window_height * 0.009),
        -round(window_height * 0.006),
        -round(window_height * 0.012)
    ]

    # Cek Cyan di atas bar dulu (paling bersih terhadap gradien pink bar di bawah)
    # lalu Magenta di bawah bar sebagai cadangan.
    all_rows = [(rr, False) for rr in pin_rows_c] + [(rr, True) for rr in pin_rows_m]

    for rr, is_magenta in all_rows:
        row_y = bar_offset_y + rr
        if row_y < 0 or row_y >= h:
            continue
        row = frame_rgb[row_y]
        r_ch = row[:, 0].astype(int)
        g_ch = row[:, 1].astype(int)
        b_ch = row[:, 2].astype(int)

        if is_magenta:
            # Magenta 0xC580FC..0xCA9CFE (R: ~198, G: ~128..158, B: ~250)
            mask = (
                (np.abs(r_ch - 198) <= 36)
                & (np.abs(g_ch - 142) <= 28)
                & (np.abs(b_ch - 250) <= 34)
                & ((b_ch - g_ch) >= 65)
            )
        else:
            # Cyan 0x5AF7F9..0x5AE8FF (R: ~90, G: ~232..247, B: ~249..255)
            mask = (
                (np.abs(r_ch - 90) <= 45)
                & (np.abs(g_ch - 238) <= 45)
                & (np.abs(b_ch - 250) <= 45)
                & ((b_ch - r_ch) >= 90)
            )

        runs = find_row_runs(mask, gap=0)
        for s, e in runs:
            run_w = e - s + 1
            if 2 <= run_w <= 30:
                return (s + e) / 2.0
    return -1


def pinion_scan(frame_rgb, bar_offset_y=18, bar_height=28, fish_color=(67, 75, 91), fish_tol=15, note_color=(178, 207, 255), note_tol=15):
    """
    Sesuai PinionScan() di FischFlow:
    Memindai baris tengah bar untuk menemukan garis ikan (width 3..25) dan note (width 2..10).
    Mengembalikan (pin_fish_x, pin_note_x).
    """
    if frame_rgb is None or not hasattr(frame_rgb, 'shape') or len(frame_rgb.shape) < 3:
        return -1, -1
    h, w, _ = frame_rgb.shape
    row_y = bar_offset_y + (bar_height // 2)
    if row_y < 0 or row_y >= h:
        return -1, -1

    row = frame_rgb[row_y]
    r_ch = row[:, 0].astype(int)
    g_ch = row[:, 1].astype(int)
    b_ch = row[:, 2].astype(int)

    ftol = max(4, fish_tol)
    ntol = max(4, note_tol)

    fr, fg, fb = fish_color
    nr, ng, nb = note_color

    mask_f = (np.abs(r_ch - fr) <= ftol) & (np.abs(g_ch - fg) <= ftol) & (np.abs(b_ch - fb) <= ftol)
    mask_n = (np.abs(r_ch - nr) <= ntol) & (np.abs(g_ch - ng) <= ntol) & (np.abs(b_ch - nb) <= ntol)

    pin_fish_x = -1.0
    pin_note_x = -1.0

    best_w = 0
    runs_f = find_row_runs(mask_f, gap=0)
    for s, e in runs_f:
        rw = e - s + 1
        if 3 <= rw <= 25 and rw > best_w:
            best_w = rw
            pin_fish_x = (s + e) / 2.0

    runs_n = find_row_runs(mask_n, gap=0)
    for s, e in runs_n:
        rw = e - s + 1
        if 2 <= rw <= 10 and pin_note_x < 0:
            pin_note_x = (s + e) / 2.0
            break

    return pin_fish_x, pin_note_x


class NoteScanner:
    """
    Implementasi NoteScanAll() dan NoteScan(refX) dari FischFlow:
    Mendeteksi falling notes dari bawah ke atas pada area di atas bar.
    Mendukung hand-off resonance ke note berikutnya dan peredam smoothing lock X.
    """
    def __init__(self):
        self.note_lock_x = -1.0
        self.note_lock_y = -1.0
        self.note_lock_n = 0
        self.note_next_x = -1.0
        self.note_next_y = -1.0
        self.last_note_x = -1.0
        self.note_miss_at = None
        self.note_all = []  # list of (cx, y)
        self.note_fresh = False

    def reset(self):
        self.note_lock_x = -1.0
        self.note_lock_y = -1.0
        self.note_lock_n = 0
        self.note_next_x = -1.0
        self.note_next_y = -1.0
        self.last_note_x = -1.0
        self.note_miss_at = None
        self.note_all = []
        self.note_fresh = False

    def scan_all(self, note_frame_rgb, note_colors, note_tol):
        """
        Sesuai NoteScanAll() di FischFlow:
        Memindai frame note_region dari bawah (y = note_h - 13) ke atas (step -16).
        Mencari segmen horizontal piksel dengan run >= 8, menggabungkan jarak <= 45px.
        Menghasilkan daftar note [(cx, y), ...] maksimal 2 note terendah.
        """
        self.note_all = []
        if note_frame_rgb is None or not hasattr(note_frame_rgb, 'shape') or len(note_frame_rgb.shape) < 3:
            return 0
        h, w, _ = note_frame_rgb.shape
        if h < 20 or w < 20:
            return 0

        tol = max(6, min(25, int(note_tol)))
        if not note_colors:
            return 0

        note_all_x = []
        note_all_y = []
        sum_x = []
        cnt_x = []

        start_y = h - 13
        strips = note_frame_rgb[start_y::-16]
        if strips.size == 0:
            return 0
        mask_strips = create_multi_color_mask(strips, note_colors, tol)

        for idx in range(mask_strips.shape[0]):
            mask = mask_strips[idx]
            if not np.any(mask):
                continue
            y = start_y - (idx * 16)
            runs = find_row_runs(mask > 0, gap=0)
            # Gabungkan segmen yang berdekatan dengan gap <= 45 px (per AHK)
            # Tidak membuang segmen < 8 px sebelum merge agar note multi-part atau sub-8px tetap terdeteksi
            merged_runs = merge_runs(runs, gap=45)

            for gl, gr in merged_runs:
                rw = gr - gl + 1
                if 6 <= rw <= 120:
                    cx = gl + (rw / 2.0)
                    dup = False
                    for di in range(len(note_all_x)):
                        if abs(cx - note_all_x[di]) <= 55 and (note_all_y[di] - y) <= 120:
                            sum_x[di] += cx
                            cnt_x[di] += 1
                            note_all_x[di] = sum_x[di] / float(cnt_x[di])
                            dup = True
                            break
                    if not dup and len(note_all_x) < 2:
                        note_all_x.append(cx)
                        note_all_y.append(float(y))
                        sum_x.append(cx)
                        cnt_x.append(1)

            if len(note_all_x) >= 2:
                break

        self.note_all = list(zip(note_all_x, note_all_y))
        return len(self.note_all)

    def scan(self, note_frame_rgb, note_origin_x, bar_left, bar_right,
             note_colors, note_tol, note_handoff=50, note_fresh=True, now=None):
        """
        Sesuai NoteScan(refX) di FischFlow.
        Mengembalikan note_lock_x dalam koordinat yang sama dengan bar_left / bar_right.
        Mendukung cache hit saat note_fresh=False untuk efisiensi CPU dan stabilitas time-to-impact.
        """
        if now is None:
            now = time.perf_counter()

        self.note_fresh = note_fresh
        if not note_fresh and self.note_lock_x >= 0:
            self.last_note_x = self.note_lock_x
            return self.note_lock_x

        self.last_note_x = -1.0
        self.note_next_x = -1.0
        self.note_next_y = -1.0

        n_found = self.scan_all(note_frame_rgb, note_colors, note_tol)
        if n_found < 1:
            if self.note_miss_at is None:
                self.note_miss_at = now
            if self.note_lock_x >= 0 and (now - self.note_miss_at) <= 0.260:
                self.last_note_x = self.note_lock_x
                return self.note_lock_x
            self.note_lock_x = -1.0
            self.note_lock_n = 0
            self.note_lock_y = -1.0
            self.note_miss_at = None
            return -1.0

        self.note_miss_at = None
        sel = 0
        matched = False

        if self.note_lock_x >= 0:
            for i, (nx, ny) in enumerate(self.note_all):
                cand_x = note_origin_x + nx
                cand_cmp = cand_x
                if bar_left >= 0 and cand_cmp < bar_left:
                    cand_cmp = float(bar_left)
                elif bar_right >= 0 and cand_cmp > bar_right:
                    cand_cmp = float(bar_right)
                if abs(cand_cmp - self.note_lock_x) <= 55 and (self.note_lock_y < 0 or ny <= self.note_lock_y + 100):
                    sel = i
                    matched = True
                    break

        hoff = max(0, min(200, int(note_handoff)))
        h = note_frame_rgb.shape[0] if note_frame_rgb is not None else 640
        if len(self.note_all) > (sel + 1) and hoff > 0 and self.note_all[sel][1] > (h - 13 - hoff):
            sel += 1
            matched = False

        new_x = note_origin_x + self.note_all[sel][0]
        if bar_left >= 0 and new_x < bar_left:
            new_x = float(bar_left)
        if bar_right >= 0 and new_x > bar_right:
            new_x = float(bar_right)

        if not matched:
            self.note_lock_x = new_x
            self.note_lock_n = 1
        else:
            self.note_lock_n += 1
            n_avg = min(self.note_lock_n, 8)
            self.note_lock_x += (new_x - self.note_lock_x) / float(n_avg)

        self.note_lock_y = self.note_all[sel][1]
        self.last_note_x = self.note_lock_x

        if len(self.note_all) > (sel + 1):
            next_x = note_origin_x + self.note_all[sel + 1][0]
            if bar_left >= 0 and next_x < bar_left:
                next_x = float(bar_left)
            if bar_right >= 0 and next_x > bar_right:
                next_x = float(bar_right)
            self.note_next_x = next_x
            self.note_next_y = self.note_all[sel + 1][1]

        return self.note_lock_x


class PinionPlanner:
    """
    Implementasi PinionPlan(fishX, noteX, ByRef isNote) dari FischFlow:
    - Melacak state glue & sweep ikan untuk mendeteksi mode Resonance
    - Menghitung kecepatan jatuh note (PnFall)
    - Memprediksi Time-To-Impact (tti)
    - Mengambil keputusan apakah aman meninggalkan ikan untuk mengambil note (berdasarkan PnProg dan NoteBias)
    - Resonance State: bar langsung mengambil note beruntun dengan hand-off.
    """
    def __init__(self, window_width=1920, window_height=1080, perfect_catch=None):
        self.window_width = float(window_width)
        self.window_height = float(window_height)
        self._perfect_catch_override = perfect_catch
        self.pn_prog = -1.0
        self.pn_why = "no note"
        self.pn_state = 0
        self.pn_res = 0
        self.pn_impact_at = 0.0
        self.pn_cover_x = -1.0
        self.pn_note_x = -1.0
        self.pn_fall = 0.0
        self.pn_fall_n = 0
        self.pn_prev_y = -1.0
        self.pn_prev_t = 0.0
        self.pn_prev_x = -1.0
        self.pn_glue_at = 0.0
        self.pn_glue_lo = 0.0
        self.pn_glue_hi = 0.0
        self.pn_away_at = 0.0
        self.pn_two_n = 0
        self.pn_res_block_until = 0.0
        self.pn_seen_y = -1.0
        self.pn_seen_at = 0.0
        self.pn_land_at = 0.0
        self.pn_leave_at = 0.0
        self.pn_gone = False
        self.bar_widths = []
        self.last_bar_l = None
        self.last_bar_r = None
        self._fish_vel = 0.0
        self._prev_fish_x = -1.0
        self._prev_fish_t = 0.0
        self._narrow_streak = 0
        self._no_ui_streak = 0

    def reset(self):
        self.pn_prog = -1.0
        self.pn_why = "no note"
        self.pn_state = 0
        self.pn_res = 0
        self.pn_impact_at = 0.0
        self.pn_cover_x = -1.0
        self.pn_note_x = -1.0
        self.pn_fall = 0.0
        self.pn_fall_n = 0
        self.pn_prev_y = -1.0
        self.pn_prev_t = 0.0
        self.pn_prev_x = -1.0
        self.pn_glue_at = 0.0
        self.pn_glue_lo = 0.0
        self.pn_glue_hi = 0.0
        self.pn_away_at = 0.0
        self.pn_two_n = 0
        self.pn_res_block_until = 0.0
        self.pn_seen_y = -1.0
        self.pn_seen_at = 0.0
        self.pn_land_at = 0.0
        self.pn_leave_at = 0.0
        self.pn_gone = False
        self.bar_widths = []
        self.last_bar_l = None
        self.last_bar_r = None
        self._fish_vel = 0.0
        self._prev_fish_x = -1.0
        self._prev_fish_t = 0.0
        self._narrow_streak = 0
        self._no_ui_streak = 0

    def set_progress(self, p):
        if p >= 0:
            self.pn_prog = float(p)

    def plan(self, fish_x, note_x, bar_center, run_width, note_fresh=True,
             note_lock_y=-1.0, note_all=None, note_origin_x=0.0, note_h=640.0,
             note_bias=100, note_miss_at=False, now=None):
        """
        Menghasilkan (target_x, is_note) sesuai algoritma PinionPlan AHK.
        """
        if now is None:
            now = time.perf_counter()
        if note_all is None:
            note_all = []

        is_note = False
        if run_width <= 0:
            return fish_x, False

        half_w = run_width / 2.0
        bar_c = bar_center
        margin = max(14.0, run_width * 0.30)
        reach = max(4.0, half_w - margin)

        # 1. Melacak glue (ikan terkunci pada bar), away (ikan menjauh), & kecepatan ikan
        if fish_x >= 0:
            if self._prev_fish_t > 0.0:
                dt_f = now - self._prev_fish_t
                if 0.008 <= dt_f <= 0.15:
                    raw_fv = max(-1800.0, min(1800.0, (fish_x - self._prev_fish_x) / dt_f))
                    self._fish_vel = 0.35 * self._fish_vel + 0.65 * raw_fv
                elif dt_f > 0.15:
                    self._fish_vel = 0.0
            self._prev_fish_x = float(fish_x)
            self._prev_fish_t = now

            if abs(fish_x - bar_c) <= self.window_width * 0.010:
                if not self.pn_glue_at:
                    self.pn_glue_at = now
                    self.pn_glue_lo = bar_c
                    self.pn_glue_hi = bar_c
                if bar_c < self.pn_glue_lo:
                    self.pn_glue_lo = bar_c
                if bar_c > self.pn_glue_hi:
                    self.pn_glue_hi = bar_c
            else:
                self.pn_glue_at = 0.0

            if abs(fish_x - bar_c) > self.window_width * 0.06:
                if not self.pn_away_at:
                    self.pn_away_at = now
            else:
                self.pn_away_at = 0.0
        elif self.pn_res:
            # Jika ikan/bar hilang saat Resonance aktif (mis. minigame baru saja selesai), segera izinkan keluar
            if not self.pn_away_at:
                self.pn_away_at = now
        else:
            self.pn_glue_at = 0.0

        # 2. Dua note beruntun (two-note condition) & update tracking note aktif
        v_drop = self.pn_fall if (self.pn_fall_n >= 3 and self.pn_fall > 0) else (self.window_height * 0.60)
        if note_fresh:
            two_ok = (len(note_all) >= 2)
            if two_ok and fish_x >= 0:
                for nx, ny in note_all:
                    if ny >= (note_h - self.window_height * 0.07) and abs((note_origin_x + nx) - fish_x) <= self.window_width * 0.02:
                        two_ok = False
            self.pn_two_n = (self.pn_two_n + 1) if two_ok else 0

            if (self.pn_state == 1 or self.pn_res) and self.pn_note_x >= 0:
                if (not note_miss_at and note_lock_y >= 0 and note_x >= 0 and
                        abs(note_x - self.pn_note_x) <= 60 and note_lock_y > self.pn_seen_y):
                    self.pn_gone = False
                    self.pn_note_x = note_x
                    self.pn_seen_y = note_lock_y
                    self.pn_seen_at = now
                    self.pn_prev_y = note_lock_y
                    self.pn_prev_t = now
                    self.pn_prev_x = note_x
                    self.pn_land_at = now + ((note_h - note_lock_y) / v_drop)
                    self.pn_leave_at = self.pn_land_at + 0.16
                    land_at = self.pn_land_at + 0.24
                    if land_at > self.pn_impact_at:
                        self.pn_impact_at = land_at
                elif (note_miss_at or note_x < 0 or abs(note_x - self.pn_note_x) > 60 or
                      note_lock_y < self.pn_seen_y or (now - self.pn_seen_at) >= 0.15):
                    # Jangan tandai hilang sebelum waktunya saat note memang sudah menyentuh tepi bawah NOTE_REGION
                    near_bottom = self.pn_seen_y >= (note_h - max(65.0, self.window_height * 0.06))
                    if not (near_bottom and note_miss_at and now < self.pn_leave_at):
                        self.pn_gone = True

        # 3. Transisi masuk & keluar Resonance State
        if not self.pn_res:
            if self.pn_glue_at and (now - self.pn_glue_at) >= 0.30 and (self.pn_glue_hi - self.pn_glue_lo) >= self.window_width * 0.08:
                self.pn_res = 1
            elif self.pn_two_n >= 3 and fish_x >= 0 and abs(fish_x - bar_c) <= self.window_width * 0.03 and now >= self.pn_res_block_until:
                self.pn_res = 1

            if self.pn_res:
                self.pn_state = 0
                self.pn_note_x = -1.0
                self.pn_gone = False
        elif self.pn_away_at and (now - self.pn_away_at) >= 0.25:
            self.pn_res = 0
            self.pn_glue_at = 0.0
            self.pn_two_n = 0
            self.pn_note_x = -1.0
            self.pn_gone = False
            self.pn_res_block_until = now + 1.5

        # 4. Mode Resonance Aktif: kejar setiap note (hanya saat tidak mengunci Perfect Catch agar tidak whipsaw)
        perfect_mode = (
            bool(self._perfect_catch_override)
            if self._perfect_catch_override is not None
            else bool(getattr(config, "PINION_PERFECT_CATCH", True))
        )
        # Cushion ekstra ketat (38% lebar bar, min 54px) menjaga ikan jauh dari tepi bar
        # terhadap inersia/overshoot maupun gerakan mendadak ikan.
        fish_pad = max(54.0, run_width * 0.38)
        safe_shift = max(0.0, half_w - fish_pad)
        reach_with_fish = safe_shift + max(0.0, half_w - 14.0)
        edge_danger = max(12.0, half_w * 0.28)
        pred_fish = (fish_x + self._fish_vel * 0.10) if fish_x >= 0 else -1.0

        def _perfect_cover_for(nx_target):
            if not perfect_mode or fish_x < 0:
                return nx_target, True
            if (abs(fish_x - bar_c) > edge_danger
                    or abs(pred_fish - bar_c) > edge_danger * 1.10
                    or abs(self._fish_vel) > 190.0):
                return fish_x, False
            if abs(nx_target - fish_x) <= reach_with_fish:
                cov = max(fish_x - safe_shift, min(fish_x + safe_shift, nx_target))
                if abs(pred_fish - cov) > max(14.0, half_w - fish_pad * 0.85):
                    return fish_x, False
                return cov, True
            return fish_x, False

        def _perfect_is_note(cov_x, zone):
            if not perfect_mode:
                return (cov_x != fish_x and abs(bar_c - cov_x) <= zone)
            # Pada Perfect Catch Lock, pertahankan is_note=False agar ReelController selalu membaca fish_vel
            return False

        if self.pn_res and not perfect_mode:
            if note_x >= 0:
                if (note_fresh and not note_miss_at and note_lock_y >= 0 and
                        (self.pn_note_x < 0 or abs(note_x - self.pn_note_x) > 60 or note_lock_y < self.pn_seen_y)):
                    self.pn_note_x = note_x
                    self.pn_seen_y = note_lock_y
                    self.pn_seen_at = now
                    self.pn_land_at = now + ((note_h - note_lock_y) / v_drop)
                    self.pn_leave_at = self.pn_land_at + 0.16
                    self.pn_gone = False
                if not self.pn_gone or now < self.pn_leave_at:
                    cov, can_catch = _perfect_cover_for(note_x)
                    if can_catch:
                        self.pn_why = "resonance: note"
                        hold_zone = max(note_hold_zone(run_width), safe_shift + 24.0) if perfect_mode else note_hold_zone(run_width)
                        return cov, (_perfect_is_note(cov, hold_zone) if perfect_mode else True)
                    self.pn_why = "resonance: keep perfect"
                    return fish_x, False
                self.pn_why = "resonance: no note"
                return (fish_x if fish_x >= 0 else bar_c), False
            self.pn_note_x = -1.0
            self.pn_gone = False
            self.pn_why = "resonance: no note"
            return (fish_x if fish_x >= 0 else bar_c), False

        # 5. Holding State (PnState = 1): menahan bar di posisi note sampai jatuh
        if self.pn_state == 1:
            if now >= self.pn_impact_at or (self.pn_gone and now >= self.pn_leave_at):
                self.pn_state = 0
            else:
                if fish_x >= 0:
                    if perfect_mode:
                        cov, can_catch = _perfect_cover_for(self.pn_note_x)
                        if not can_catch:
                            self.pn_state = 0
                            self.pn_why = "skip: keep perfect"
                            return fish_x, False
                        self.pn_cover_x = cov
                    elif (self.pn_note_x - reach) <= fish_x <= (self.pn_note_x + reach):
                        self.pn_cover_x = fish_x
                    else:
                        self.pn_cover_x = self.pn_note_x
                hold_zone = max(note_hold_zone(run_width), safe_shift + 24.0) if perfect_mode else note_hold_zone(run_width)
                is_note = _perfect_is_note(self.pn_cover_x, hold_zone)
                self.pn_why = "hold"
                return self.pn_cover_x, is_note

        # 6. Tidak ada note atau NoteBias <= 0
        if note_x < 0 or note_bias <= 0:
            self.pn_why = "no note"
            return fish_x, False

        # 7. Estimasi kecepatan jatuh note (PnFall)
        if note_fresh and note_lock_y >= 0 and not (note_miss_at and abs(note_x - self.pn_note_x) <= 60 and now >= self.pn_leave_at):
            if self.pn_prev_t > 0 and abs(note_x - self.pn_prev_x) <= 60 and note_lock_y > self.pn_prev_y:
                dt_s = now - self.pn_prev_t
                if dt_s >= 0.02:
                    if dt_s < 0.40:
                        v = (note_lock_y - self.pn_prev_y) / dt_s
                        v = max(self.window_height * 0.45, min(self.window_height * 0.80, v))
                        self.pn_fall = (self.pn_fall * 0.8 + v * 0.2) if self.pn_fall > 0 else v
                        self.pn_fall_n += 1
                    self.pn_prev_y = note_lock_y
                    self.pn_prev_t = now
                    self.pn_prev_x = note_x
            elif self.pn_prev_t <= 0 or abs(note_x - self.pn_prev_x) > 60 or note_lock_y < self.pn_prev_y:
                self.pn_prev_y = note_lock_y
                self.pn_prev_t = now
                self.pn_prev_x = note_x

        if note_lock_y < 0 or self.pn_prev_t <= 0:
            return fish_x, False

        v_fall = self.pn_fall if (self.pn_fall_n >= 3 and self.pn_fall > 0) else (self.window_height * 0.60)
        tti = (note_h - note_lock_y) / v_fall - (now - self.pn_prev_t)
        if tti < -0.05:
            self.pn_why = "no note"
            return fish_x, False

        # Cek apakah bar bisa menjangkau ikan dan note sekaligus
        if perfect_mode and fish_x >= 0:
            cover, can_catch = _perfect_cover_for(note_x)
            if not can_catch:
                self.pn_why = "skip: keep perfect"
                return fish_x, False
        elif fish_x >= 0 and (note_x - reach <= fish_x <= note_x + reach):
            cover = fish_x
        else:
            cover = note_x

        v_bar = self.window_width * 0.30
        t_go = abs(cover - bar_c) / v_bar
        if t_go + 0.15 > tti + 0.05:
            self.pn_why = "skip: too far"
            return fish_x, False

        t_travel = t_go + 1.05
        if fish_x >= 0 and cover != fish_x:
            t_off = tti + abs(cover - fish_x) / v_bar + 0.10
            floor = 0.12 + (100 - note_bias) * 0.005
            if self.pn_prog >= 0:
                if self.pn_prog - 0.092 * t_off < floor:
                    self.pn_why = f"skip: progress {round(self.pn_prog * 100)}%"
                    return fish_x, False
            elif t_off > 1.6:
                self.pn_why = "skip: progress unknown"
                return fish_x, False

        if tti > t_travel + 0.10:
            self.pn_why = f"wait {round(tti - t_travel, 1)}s"
            return fish_x, False

        # Keputusan: GO!
        self.pn_state = 1
        self.pn_note_x = note_x
        self.pn_cover_x = cover
        self.pn_seen_y = note_lock_y
        self.pn_seen_at = self.pn_prev_t
        self.pn_gone = False
        self.pn_land_at = now + tti
        self.pn_leave_at = self.pn_land_at + 0.16
        self.pn_impact_at = self.pn_land_at + 0.24
        hold_zone = max(note_hold_zone(run_width), safe_shift + 24.0) if perfect_mode else note_hold_zone(run_width)
        is_note = _perfect_is_note(cover, hold_zone)
        self.pn_why = f"go {round(abs(cover - bar_c))}px"
        return cover, is_note


def _detect_pinion_bar(bar_frame, w, min_bar_w=20, allow_translucent=True, med_w=0, last_l=None, last_r=None, fish_x_hint=-1):
    """
    Mendeteksi bar pemain Pinions Aria pada 3 kondisi:
    1. Gradien pastel aktif biru-sian -> lavender/pink (B >= 234, chroma biru kuat).
    2. Translucent outside-bar mauve/crimson saat ikan berada di luar bar (gated pastel track).
    3. Fallback bar putih standar untuk kompatibilitas mundur / skin standar.
    Mengembalikan tuple (run: (l, r) | None, is_confident_primary: bool).
    """
    if bar_frame is None or bar_frame.size == 0:
        return None, False
    bh = bar_frame.shape[0]
    r = bar_frame[:, :, 0].astype(np.int16)
    g = bar_frame[:, :, 1].astype(np.int16)
    b = bar_frame[:, :, 2].astype(np.int16)
    cmin = np.minimum(np.minimum(r, g), b)
    min_h = max(4, bh // 2)
    max_bar_w = max(100, int(w * 0.46))

    # 1. Gradien aktif sian -> lavender (ikan di dalam bar); gap=14 mencegah split oleh marker ikan
    m_hi = (b >= 234) & ((b - cmin) >= 24) & (r >= 115) & (g >= 115)
    col_hi = np.sum(m_hi, axis=0)
    raw_hi = [
        (s, e) for s, e in find_row_runs(col_hi >= min_h, gap=14)
        if (e - s + 1) >= 18
    ]
    merged_hi = []
    for seg in raw_hi:
        if merged_hi:
            ps, pe = merged_hi[-1]
            gap_len = seg[0] - pe - 1
            span = seg[1] - ps + 1
            fx_between = (fish_x_hint >= 0 and (pe - 6) <= fish_x_hint <= (seg[0] + 6))
            med_ok = (med_w >= 60 and span <= med_w * 1.15)
            if gap_len <= 22 and span <= max_bar_w and (fx_between or med_ok):
                merged_hi[-1] = (ps, seg[1])
                continue
        merged_hi.append(seg)
    runs_hi = [
        (s, e) for s, e in merged_hi
        if max(40, min_bar_w) <= (e - s + 1) <= max_bar_w
    ]
    if runs_hi:
        prev_c = ((last_l + last_r) / 2.0) if (last_l is not None and last_r is not None) else None
        prev_w = (last_r - last_l + 1) if (last_l is not None and last_r is not None) else 0

        def _score_hi(item):
            s, e = item
            sc = float(np.sum(col_hi[s:e + 1]))
            if fish_x_hint >= 0 and (s - 12) <= fish_x_hint <= (e + 12):
                sc += 5000.0
            if prev_c is not None:
                sc -= abs((s + e) / 2.0 - prev_c) * 4.0
            return sc

        best = max(runs_hi, key=_score_hi)
        cand_c = (best[0] + best[1]) / 2.0
        far_from_prev = (prev_c is not None and abs(cand_c - prev_c) > max(120.0, prev_w * 0.55))
        fx_outside = (fish_x_hint >= 0 and not ((best[0] - 16) <= fish_x_hint <= (best[1] + 16)))
        if not (far_from_prev and fx_outside):
            return best, True
        detached_hi = best
    else:
        detached_hi = None

    # 2. Fallback bar putih netral standar
    std_run, _ = _detect_standard_bar(bar_frame, w, min_bar_w=min_bar_w)
    if std_run is not None:
        return std_run, True

    # 3. Translucent outside-bar (mauve/slate/crimson saat ikan di luar bar, tervalidasi UI aktif)
    if allow_translucent:
        trk_cols = int(np.sum(np.sum((b >= 175) & (b <= 232) & (g >= 155), axis=0) >= min_h))
        if trk_cols >= max(80, int(w * 0.15)):
            mean_r = np.mean(r, axis=0)
            mean_g = np.mean(g, axis=0)
            mean_b = np.mean(b, axis=0)
            mauve_col = (
                (mean_r >= 105) & (mean_g <= 176) & (mean_b >= 115) & (mean_b <= 233)
                & (
                    ((mean_r >= mean_g + 4) & (mean_b <= 198))
                    | (mean_r >= mean_g + 12)
                    | ((mean_b <= 198) & ((mean_b - mean_g) >= 30))
                )
            )
            crimson_col = (
                (mean_r >= 165) & (mean_g <= 155) & (mean_b <= 185)
                & ((mean_r - mean_g) >= 30) & ((mean_r - mean_b) >= 20)
            )
            outside_col = mauve_col | crimson_col
            runs_out = [
                (s, e) for s, e in find_row_runs(outside_col, gap=16)
                if max(36, min_bar_w) <= (e - s + 1) <= max_bar_w
            ]
            if runs_out:
                if last_l is not None and last_r is not None:
                    prev_c = (last_l + last_r) / 2.0
                    l, rr = max(runs_out, key=lambda item: (item[1] - item[0] + 1) - abs((item[0] + item[1]) / 2.0 - prev_c) * 1.5)
                else:
                    l, rr = max(runs_out, key=lambda item: item[1] - item[0] + 1)
                rw = rr - l + 1
                if med_w >= 60 and rw < med_w * 0.78:
                    # Gunakan border vertikal terang (B >= 225) sambil abaikan marker ikan
                    edge_cols = np.sum((b >= 225) & ((b - cmin) >= 22), axis=0) >= max(8, bh // 2)
                    if fish_x_hint >= 0:
                        fx_i = int(round(fish_x_hint))
                        edge_cols[max(0, fx_i - 12):min(w, fx_i + 13)] = False
                    has_l_edge = bool(np.any(edge_cols[max(0, l - 4):min(w, l + 5)]))
                    has_r_edge = bool(np.any(edge_cols[max(0, rr - 4):min(w, rr + 5)]))
                    if has_r_edge and not has_l_edge:
                        l = max(0, rr - med_w + 1)
                    elif has_l_edge and not has_r_edge:
                        rr = min(w - 1, l + med_w - 1)
                    elif l <= 4:
                        rr = min(w - 1, l + med_w - 1)
                    elif rr >= w - 5:
                        l = max(0, rr - med_w + 1)
                    else:
                        cx = (l + rr) // 2
                        l = max(0, cx - med_w // 2)
                        rr = min(w - 1, l + med_w - 1)
                return (l, rr), False

    return None, False


def detect_pinions(frame_rgb, note_frame_rgb=None, note_scanner=None, pinion_planner=None,
                   bar_offset_y=18, bar_height=28, window_width=1920, window_height=1080,
                   note_colors=None, note_tol=15, note_bias=100, note_handoff=50,
                   note_fresh=True, fish_bar_left=None, fish_bar_right=None, now=None):
    """
    Pemindaian lengkap Pinions Aria:
    1. Deteksi posisi bar pemain.
    2. Deteksi ikan menggunakan marker khusus PinionMarkerX / PinionScan / fish color.
    3. Membaca progress bar minigame (PinProgress).
    4. Mendeteksi note jatuh pada note_frame_rgb (NoteScan).
    5. Menghitung rencana target pergerakan bar (PinionPlan).
    """
    if now is None:
        now = time.perf_counter()

    if frame_rgb is None or not hasattr(frame_rgb, 'shape') or len(frame_rgb.shape) < 3:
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
            "note_next_x": -1,
            "pn_prog": -1.0,
            "pn_why": "no frame",
            "is_resonance": False,
            "frame_width": 0,
            "special_rod": "Pinions Aria"
        }

    h, w, _ = frame_rgb.shape
    if fish_bar_left is None:
        fish_bar_left = getattr(config, 'BAR_LEFT', 579)
    if fish_bar_right is None:
        fish_bar_right = getattr(config, 'BAR_RIGHT', 1341)

    # 1. Baca marker ikan & progress lebih dulu sebagai sinyal aktivitas UI yang aman
    pre_fcx = pin_marker_x(frame_rgb, bar_offset_y, bar_height, window_height)
    prog = read_pinion_progress(frame_rgb, bar_offset_y, bar_height, window_height)
    if pinion_planner is not None and prog >= 0:
        pinion_planner.set_progress(prog)

    med_w = 0
    last_l, last_r = None, None
    if pinion_planner is not None:
        if getattr(pinion_planner, "bar_widths", None):
            med_w = int(round(float(np.median(pinion_planner.bar_widths))))
        last_l = getattr(pinion_planner, "last_bar_l", None)
        last_r = getattr(pinion_planner, "last_bar_r", None)

    # 2. Deteksi Bar Pemain (gradien aktif / standar / translusen ter-validasi UI aktif)
    if h >= bar_offset_y + bar_height:
        bar_frame = frame_rgb[bar_offset_y:bar_offset_y + bar_height]
    else:
        bar_frame = frame_rgb

    allow_translucent = bool(pre_fcx >= 0 or prog >= 0)
    best_bar_run, is_primary_bar = _detect_pinion_bar(
        bar_frame,
        w,
        min_bar_w=20,
        allow_translucent=allow_translucent,
        med_w=med_w,
        last_l=last_l,
        last_r=last_r,
        fish_x_hint=pre_fcx,
    )
    bar_found = False
    bar_left = -1
    bar_right = -1
    bar_center = -1
    if best_bar_run is not None:
        bar_left, bar_right = best_bar_run
        bw = bar_right - bar_left + 1
        bar_found = True
        if pinion_planner is not None:
            # Redam kedipan 1-3 frame yang membuat salah satu tepi bar menyusut >= 9% mendadak
            if med_w >= 80 and bw < med_w * 0.91:
                pinion_planner._narrow_streak += 1
                if pinion_planner._narrow_streak < 4 and last_l is not None and last_r is not None:
                    dl = abs(bar_left - last_l)
                    dr = abs(bar_right - last_r)
                    if bar_left <= 4:
                        bar_right = min(w - 1, bar_left + med_w - 1)
                    elif bar_right >= w - 5:
                        bar_left = max(0, bar_right - med_w + 1)
                    elif dr < dl:
                        bar_left = max(0, bar_right - med_w + 1)
                    elif dl < dr:
                        bar_right = min(w - 1, bar_left + med_w - 1)
                    else:
                        cx = (bar_left + bar_right) // 2
                        bar_left = max(0, cx - med_w // 2)
                        bar_right = min(w - 1, bar_left + med_w - 1)
                    bw = bar_right - bar_left + 1
            else:
                pinion_planner._narrow_streak = 0

            pinion_planner.last_bar_l = bar_left
            pinion_planner.last_bar_r = bar_right
            if (is_primary_bar or pinion_planner._narrow_streak >= 4) and bw >= 40:
                if med_w < 80 or bw >= med_w * 0.91 or pinion_planner._narrow_streak >= 4:
                    pinion_planner.bar_widths.append(bw)
                    if len(pinion_planner.bar_widths) > 5:
                        pinion_planner.bar_widths.pop(0)
                    if pinion_planner._narrow_streak >= 4:
                        pinion_planner._narrow_streak = 0
        bar_center = (bar_left + bar_right) // 2

    # 3. Deteksi Ikan (Marker cyan/magenta -> PinionScan -> run-based standar)
    fish_x = -1
    if bar_found:
        if pre_fcx >= 0:
            fish_x = int(round(pre_fcx))
        else:
            p_fish, _ = pinion_scan(frame_rgb, bar_offset_y, bar_height, config.COLOR_FISH, config.COLOR_FISH_TOLERANCE)
            if p_fish >= 0:
                fish_x = int(round(p_fish))
            else:
                _, fish_x = _detect_standard_fish(bar_frame, w, last_fish_x=-1)

    fish_found = (fish_x >= 0)

    # 4. Memindai Falling Note
    note_x = -1.0
    note_next_x = -1.0
    note_all_rel = []
    note_h = 640.0
    note_lock_y = -1.0
    note_miss_at = False

    if note_colors is None:
        note_colors = parse_color_list(getattr(config, 'NOTE_COLOR', '0xB2CFFF'))
    if not note_colors:
        note_colors = [(178, 207, 255)]

    if note_frame_rgb is not None and note_scanner is not None:
        note_h = float(note_frame_rgb.shape[0])
        # Hitung offset horizontal note_origin terhadap bar_left (0..w)
        note_left_screen = getattr(config, 'NOTE_LEFT', int(window_width * 0.21))
        rel_note_origin_x = float(note_left_screen - fish_bar_left)

        note_x = note_scanner.scan(
            note_frame_rgb,
            note_origin_x=rel_note_origin_x,
            bar_left=0,
            bar_right=w,
            note_colors=note_colors,
            note_tol=note_tol,
            note_handoff=note_handoff,
            note_fresh=note_fresh,
            now=now
        )
        note_next_x = note_scanner.note_next_x
        note_lock_y = note_scanner.note_lock_y
        note_fresh = note_scanner.note_fresh
        note_miss_at = (note_scanner.note_miss_at is not None)
        note_all_rel = [(rel_note_origin_x + pt[0], pt[1]) for pt in note_scanner.note_all]

    # 5. Decision Planning (PinionPlan)
    run_width = (bar_right - bar_left + 1) if bar_found else 60
    bar_c = bar_center if bar_found else (w // 2)

    if pinion_planner is not None:
        target_x, is_note = pinion_planner.plan(
            fish_x=fish_x,
            note_x=note_x,
            bar_center=bar_c,
            run_width=run_width,
            note_fresh=note_fresh,
            note_lock_y=note_lock_y,
            note_all=note_all_rel,
            note_origin_x=0.0,
            note_h=note_h,
            note_bias=note_bias,
            note_miss_at=note_miss_at,
            now=now
        )
        pn_prog = pinion_planner.pn_prog
        pn_why = pinion_planner.pn_why
        is_res = bool(pinion_planner.pn_res)
    else:
        target_x, is_note = fish_x, False
        pn_prog = prog
        pn_why = "no planner"
        is_res = False

    minigame_active = bool(bar_found or is_res)

    return {
        "active": minigame_active,
        "bar_found": bar_found,
        "bar_center": bar_center,
        "bar_left": bar_left,
        "bar_right": bar_right,
        "fish_found": fish_found,
        "fish_x": fish_x,
        "target_x": target_x if target_x >= 0 else fish_x,
        "is_note": is_note,
        "note_x": note_x,
        "note_next_x": note_next_x,
        "pn_prog": pn_prog,
        "pn_why": pn_why,
        "is_resonance": is_res,
        "frame_width": w,
        "special_rod": "Pinions Aria"
    }


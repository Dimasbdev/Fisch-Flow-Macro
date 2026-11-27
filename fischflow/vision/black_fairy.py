"""Knife needle, center star, and adaptive bar scanner for Black Fairy."""

import math
import time
import cv2
import numpy as np
from fischflow.core import config
from .common import find_row_runs, _select_best_fish_run, _neutral_white_mask
from .standard import _detect_standard_bar, _detect_standard_fish

# =============================================================================
# Algoritma & Helper Khusus Black Fairy (FischFlow)
# =============================================================================

class FairyScanner:
    """
    Stateful scanner untuk Black Fairy (Knife Needle & Center Star Detection).
    Porting presisi dari FairyStep(t), FairyHole, FairyWide, FairyRows, FairyCap,
    FairyCapAt, FairyObserve, FairyFit, FairyFire, dan FairyReset di FischFlow.
    """
    def __init__(self, screen_width=1920, screen_height=1080, key_ms=0, key=None, check_maroon=True):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.key_ms = key_ms
        self.key = key or getattr(config, 'FAIRY_KEY', 'shift')
        self.check_maroon = check_maroon
        self.reset()

    def reset(self):
        w = self.screen_width
        h = self.screen_height
        self.scale = w / 2560.0
        bar_top_local = int(round(h / 1.1871))
        self.fairy_ox = int(round(w / 3.3160))
        note_w = int(round(w / 1.4317)) - self.fairy_ox
        top_y = config.fairy_top_y(w, h)
        nh = int(np.ceil(bar_top_local - top_y)) + 4
        self.fairy_oy = max(0, bar_top_local - nh)
        note_full_h = nh + 48

        self.fairy_bx = (w / 2.0 - 0.5) - self.fairy_ox
        self.fairy_hx = int(np.floor(w / 2.0 - 0.5 + 4.0 * self.scale + 0.5)) - self.fairy_ox

        track_top = getattr(config, 'fairy_track_top', lambda sw, sh: 0.88251 * sh - 14.63 - 0.01548 * sw)(w, h)
        self.fairy_sy_e = track_top - 0.15041 * w - self.fairy_oy
        self.fairy_hy0 = int(round(self.fairy_sy_e - 0.03 * w - 25.0 * self.scale))
        self.fairy_hy1 = int(round(self.fairy_sy_e + 0.03 * w + 25.0 * self.scale))

        m = int(np.ceil(19.0 * self.scale)) + 1
        self.fairy_hy0 = max(m, self.fairy_hy0)
        self.fairy_hy1 = min(note_full_h - 1 - m, self.fairy_hy1)
        self.fairy_hst = max(1, int(round(2.0 * self.scale)))

        self.fairy_xa = max(1, int(round(self.fairy_bx - 345.0 * self.scale)))
        self.fairy_xb = min(note_w - 2, int(round(self.fairy_bx + 345.0 * self.scale)))

        self.ready = not (self.fairy_hx - m < 0 or self.fairy_hx + m > note_w - 1 or
                          self.fairy_hy1 - self.fairy_hy0 < 20 or self.fairy_xb - self.fairy_xa < 40)

        if not hasattr(self, 'gaps'):
            self.gaps = []
        if not hasattr(self, 'gap') or self.gap is None:
            self.gap = 1.0 / 60.0
        self.last_t = None
        self.first_t = None
        self.prev_hc = None
        self.on = False
        self.t0 = 0.0
        self.seen_t = None
        self.sy = None
        self.rows_y = None
        self.r1 = None
        self.r2 = None
        self.r3 = None
        self.core = []

        self.clear_obs()

    def clear_obs(self):
        """Mereset trajectory & status observasi needle (FairyObsClear di AHK)."""
        self.fd = self.gap
        self.ts = []
        self.xs = []
        self.v = None
        self.t_arr = None
        self.rej = 0
        self.last_x = None
        self.last_xt = None
        self.still_t = None
        self.obs_t = None
        self.plan_t = None
        self.done = 0
        self.press_t = None
        self.fire_space = False
        self.fire_key = False

    def rod_gap_add(self, d):
        """Menghitung rolling median interval antar frame (RodGapAdd di AHK)."""
        if 0.002 < d < 0.25:
            self.gaps.append(d)
            if len(self.gaps) > 9:
                self.gaps.pop(0)
        if not self.gaps:
            return 1.0 / 60.0
        s = sorted(self.gaps)
        g = s[len(s) // 2]
        return max(0.004, min(0.12, g))

    def rod_frame(self, ts, gap):
        """Menghitung median durasi frame lokal (RodFrame di AHK)."""
        n = len(ts)
        if n < 3:
            return gap
        diffs = []
        start_idx = n - 11 if n > 12 else 1
        for i in range(start_idx, n):
            diffs.append(ts[i] - ts[i - 1])
        s = sorted(diffs)
        f = s[len(s) // 2]
        return max(gap, min(0.12, f))

    def rod_key_lead(self, ms, gap, fd):
        """Lead time penekanan Space dalam detik (RodKeyLead di AHK)."""
        try:
            m = float(ms)
        except (ValueError, TypeError):
            m = 0.0
        m = max(-500.0, min(500.0, m))
        return 0.012 + 0.5 * gap + 0.5 * fd + (m / 1000.0)

    def fairy_hole(self, frame):
        """
        Memindai kolom FairyHx untuk mendeteksi segmen gelap center hole/star (FairyHole di AHK).
        Mengembalikan (found: bool, hc: float, hl: int).
        """
        h, w = frame.shape[:2]
        x = self.fairy_hx
        if x < 0 or x >= w:
            return False, -1.0, 0

        st = self.fairy_hst
        y0 = max(0, self.fairy_hy0)
        max_y = min(h - 1, self.fairy_hy1)
        if y0 > max_y:
            return False, -1.0, 0
        dark_max = getattr(config, 'FAIRY_STAR_WIDE_DARK_MAX', 20)

        col_slice = frame[y0:max_y + 1:st, x]
        dark_mask = (col_slice[:, 0] < dark_max) & (col_slice[:, 1] < dark_max) & (col_slice[:, 2] < dark_max)
        if not np.any(dark_mask):
            return False, -1.0, 0

        best = 0
        bs = -1
        for rs_idx, re_idx in find_row_runs(dark_mask, gap=0):
            span = (re_idx - rs_idx + 1) * st
            if span > best:
                best = span
                bs = y0 + rs_idx * st

        if best < 2 * st or bs < 0:
            return False, -1.0, 0

        # Refinement batas atas dan bawah dengan step 1
        top = bs
        be = min(h - 1, bs + best - st)
        lim_top = max(0, bs - st + 1)
        while top - 1 >= lim_top:
            px = frame[top - 1, x]
            if not (px[0] < dark_max and px[1] < dark_max and px[2] < dark_max):
                break
            top -= 1

        lim_be = min(h - 1, be + st - 1)
        while be + 1 <= lim_be:
            px = frame[be + 1, x]
            if not (px[0] < dark_max and px[1] < dark_max and px[2] < dark_max):
                break
            be += 1

        hl = be - top + 1
        hc = (top + be) / 2.0
        return True, hc, hl

    def has_maroon_border(self, frame, hc, hx=None):
        """
        Memeriksa keberadaan border kemerahan/maroon di sekeliling lubang bintang tengah.
        Border maroon memiliki karakteristik R > G dan R > B di antara lubang gelap
        dan bodi pisau metal.
        Mendukung toleransi adaptif untuk grafis rendah dan pencahayaan malam.
        """
        h, w = frame.shape[:2]
        x_c = self.fairy_hx if hx is None else hx
        y_c = int(round(hc))
        if y_c < 0 or y_c >= h or x_c < 0 or x_c >= w:
            return False
        scale = getattr(self, 'scale', 0.75)
        diff = getattr(config, 'FAIRY_STAR_MAROON_DIFF', 4)

        maroon_count = 0
        total_samples = 0
        sum_lum = 0.0

        # Cek zona border horizontal: dx antara 8*scale s/d 18*scale
        for sign in [-1, 1]:
            for dx in [8, 10, 12, 14, 16, 18]:
                col = int(round(x_c + sign * dx * scale))
                if 0 <= col < w and 0 <= y_c < h:
                    px = frame[y_c, col]
                    r, g, b = int(px[0]), int(px[1]), int(px[2])
                    total_samples += 1
                    sum_lum += (r + g + b) / 3.0
                    if ((r - g >= diff and r - b >= diff and 15 <= r <= 200) or
                            (r - g >= 1 and r - b >= 1 and 10 <= r <= 220)):
                        maroon_count += 1

        # Cek zona border vertikal: dy antara 12*scale s/d 24*scale
        for sign in [-1, 1]:
            for dy in [13, 15, 17, 19, 21, 23]:
                row = int(round(y_c + sign * dy * scale))
                if 0 <= row < h and 0 <= x_c < w:
                    px = frame[row, x_c]
                    r, g, b = int(px[0]), int(px[1]), int(px[2])
                    total_samples += 1
                    sum_lum += (r + g + b) / 3.0
                    if ((r - g >= diff and r - b >= diff and 15 <= r <= 200) or
                            (r - g >= 1 and r - b >= 1 and 10 <= r <= 220)):
                        maroon_count += 1

        if maroon_count >= 1:
            return True

        # Relaxasi adaptif untuk pencahayaan malam atau grafis rendah:
        # Jika luminansi rata-rata border redup (< 48) di malam hari
        if total_samples > 0 and (sum_lum / total_samples) < 48:
            return True

        return False

    def fairy_wide(self, frame, hc, check_maroon=None):
        """
        Memvalidasi ketebalan horizontal lubang/star (FairyWide di AHK).
        dx in [-8, -4, 4, 8]*scale harus gelap (< 20).
        dx in [-18, 18]*scale tidak boleh gelap (>= 50).
        Secara default juga memvalidasi keberadaan border maroon (check_maroon=True).
        """
        if check_maroon is None:
            check_maroon = getattr(self, 'check_maroon', True)

        h, w = frame.shape[:2]
        y = int(round(hc))
        if y < 0 or y >= h:
            return False
        scale = self.scale
        hx = self.fairy_hx
        dark_max = getattr(config, 'FAIRY_STAR_WIDE_DARK_MAX', 20)
        bright_min = getattr(config, 'FAIRY_STAR_WIDE_BRIGHT_MIN', 50)

        for dx in [-8, -4, 4, 8]:
            col = int(round(hx + dx * scale))
            if col < 0 or col >= w:
                return False
            px = frame[y, col]
            if not (px[0] < dark_max and px[1] < dark_max and px[2] < dark_max):
                return False

        for dx in [-18, 18]:
            col = int(round(hx + dx * scale))
            if col < 0 or col >= w:
                return False
            px = frame[y, col]
            if px[0] < bright_min and px[1] < bright_min and px[2] < bright_min:
                return False

        if check_maroon and not self.has_maroon_border(frame, hc):
            return False

        return True

    def fairy_rows(self, sy, h):
        """
        Menyiapkan offset baris pemindaian green cap dan core knife (FairyRows di AHK).
        """
        y = int(round(sy))
        if self.rows_y == y:
            return True
        self.rows_y = None
        scale = self.scale
        r1 = int(round(sy - 68.0 * scale))
        r2 = int(round(sy - 64.0 * scale))
        r3 = int(round(sy - 60.0 * scale))
        if r1 < 0 or r3 >= h:
            return False
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        core = []
        for dy in [-34, -24, -14, -4, 6, 16]:
            cy = int(round(sy + dy * scale))
            if cy < 0 or cy >= h:
                return False
            core.append(cy)
        self.core = core
        self.rows_y = y
        return True

    def fairy_cap_at(self, frame, lo, hi):
        """
        Mengukur centroid dan massa green cap pada baris r1, r2, r3 serta memverifikasi
        kegelapan core blade di bawah cap (FairyCapAt di AHK).
        """
        h, w = frame.shape[:2]
        lo = max(0, lo)
        hi = min(w - 1, hi)
        if hi < lo or self.r1 is None or self.r3 is None:
            return False, 0.0, 0
        scale = self.scale

        gb_diff = getattr(config, 'FAIRY_NEEDLE_GREEN_GB_DIFF', 28)
        gr_diff = getattr(config, 'FAIRY_NEEDLE_GREEN_GR_DIFF', 8)
        core_max = getattr(config, 'FAIRY_KNIFE_CORE_MAX', 75)

        rows_3 = frame[[self.r1, self.r2, self.r3], lo:hi + 1].astype(np.int16)
        grn_mask = ((rows_3[:, :, 1] - rows_3[:, :, 2]) >= gb_diff) & ((rows_3[:, :, 1] - rows_3[:, :, 0]) >= gr_diff)
        col_counts = np.sum(grn_mask, axis=0)
        width_cnt = int(np.sum(col_counts > 0))
        sm = int(np.sum(col_counts))

        if sm < 9.0 * scale or width_cnt < 3.0 * scale or width_cnt > 22.0 * scale:
            return False, 0.0, 0

        xs = np.arange(lo, hi + 1, dtype=np.float64)
        cx = float(np.dot(col_counts, xs) / sm)
        mass = sm
        col = int(round(cx))
        if col < 0 or col >= w:
            return False, 0.0, 0

        # Verifikasi kegelapan core knife (FairyCore)
        core_ys = [cy for cy in self.core if 0 <= cy < h]
        if not core_ys:
            return False, 0.0, 0
        core_px = frame[core_ys, col]
        dk = int(np.sum(np.max(core_px, axis=1) < core_max))

        if dk < 4:
            return False, 0.0, 0

        return True, cx, mass

    def fairy_cap(self, frame, xa, xb, pred=None):
        """
        Memindai rentang kolom [xa, xb] pada baris r2 untuk mencari green cap needle (FairyCap di AHK).
        """
        if self.r2 is None or self.r2 >= frame.shape[0]:
            return False, None
        st = self.fairy_hst
        scale = self.scale
        w = frame.shape[1]
        xa_c = max(0, xa)
        xb_c = min(w - 1, xb)
        if xb_c < xa_c:
            return False, None

        gb_diff = getattr(config, 'FAIRY_NEEDLE_GREEN_GB_DIFF', 28)
        gr_diff = getattr(config, 'FAIRY_NEEDLE_GREEN_GR_DIFF', 8)

        row_slice = frame[self.r2, xa_c:xb_c + 1:st].astype(np.int16)
        grn_mask = ((row_slice[:, 1] - row_slice[:, 2]) >= gb_diff) & ((row_slice[:, 1] - row_slice[:, 0]) >= gr_diff)
        if not np.any(grn_mask):
            return False, None

        best = None
        bd = 0.0
        pad = int(np.ceil(3.0 * scale))
        for rs_idx, re_idx in find_row_runs(grn_mask, gap=0):
            rs = xa_c + rs_idx * st
            x_end = xa_c + (re_idx + 1) * st
            lo = rs - st - pad
            hi = x_end + pad
            ok, c, mass = self.fairy_cap_at(frame, lo, hi)
            if ok:
                d = -float(mass) if pred is None else abs(c - pred)
                if best is None or d < bd:
                    best = c
                    bd = d

        if best is None:
            return False, None
        return True, best

    def observe(self, t, x):
        """
        Merekam observasi needle pada waktu t dan posisi x (FairyObserve di AHK).
        """
        self.obs_t = t
        scale = self.scale
        bx = self.fairy_bx

        # Deteksi apakah needle berhenti bergerak (stasioner)
        if self.last_x is not None and abs(x - self.last_x) < 0.4 * scale:
            if self.still_t is None:
                self.still_t = self.last_xt
            sd = max(0.15, 2.5 * self.fd)
            if self.v is not None and self.still_t is not None and (t - self.still_t >= sd) and (abs(self.v) * (t - self.still_t) >= 6.0 * scale):
                self.done = 2
            return

        self.still_t = None
        n = len(self.ts)

        # Penolakan outlier terhadap model lintasan kecepatan
        if self.v is not None and n >= 3:
            gt = 443.0 * scale * self.fd
            max_dev = max(18.0 * scale, gt)
            expected = bx + self.v * (t - self.t_arr)
            if abs(x - expected) > max_dev:
                self.rej += 1
                if self.rej >= 3:
                    self.ts.clear()
                    self.xs.clear()
                    self.v = None
                    self.t_arr = None
                    self.rej = 0
                    self.last_x = None
                    self.last_xt = None
                return
        elif n > 0:
            dt = t - self.ts[-1]
            d = x - self.xs[-1]
            if dt <= 0 or abs(d) > (1500.0 * scale * dt + 12.0 * scale) or (d * (bx - self.xs[-1]) <= 0):
                self.ts.clear()
                self.xs.clear()
                self.v = None
                self.t_arr = None

        self.rej = 0
        self.last_x = x
        self.last_xt = t
        self.ts.append(t)
        self.xs.append(x)
        if len(self.ts) > 40:
            self.ts.pop(0)
            self.xs.pop(0)

        self.fd = self.rod_frame(self.ts, self.gap)
        self.fit()

    def fit(self):
        """
        Menghitung kecepatan k dan waktu kedatangan needle t_arr menggunakan
        regresi linier & snap ke kecepatan nominal (FairyFit di AHK).
        Mendukung estimasi dari 2 frame untuk framerate rendah (30-40 FPS).
        """
        n = len(self.ts)
        if n < 2 or (self.ts[-1] - self.ts[0]) < 0.02:
            self.v = None
            self.t_arr = None
            return

        scale = self.scale
        bx = self.fairy_bx

        if n == 2:
            t0 = self.ts[0]
            dt = self.ts[1] - t0
            if dt <= 0:
                return
            dx = self.xs[1] - self.xs[0]
            k = dx / dt
            sp = abs(k)
            if k * (bx - self.xs[-1]) <= 0:
                return
            nom = (443.0 if sp > 313.0 * scale else 221.5) * scale
            tol = min(0.35, 0.20 + 1.5 * self.fd / dt)
            if abs(sp - nom) > tol * nom:
                return
            k = nom if k > 0 else -nom
            self.v = k
            self.t_arr = self.ts[-1] + (bx - self.xs[-1]) / k
            return

        t0 = self.ts[0]
        st = sum(self.ts[i] - t0 for i in range(n))
        sx = sum(self.xs[i] for i in range(n))
        stt = sum((self.ts[i] - t0) ** 2 for i in range(n))
        stx = sum((self.ts[i] - t0) * self.xs[i] for i in range(n))

        den = n * stt - st * st
        if den <= 0:
            return

        k = (n * stx - st * sx) / den
        c = (sx - k * st) / n

        worst = 0.0
        wi = 0
        for i in range(n):
            e = abs(self.xs[i] - (c + k * (self.ts[i] - t0)))
            if e > worst:
                worst = e
                wi = i

        if worst > 7.0 * scale and worst > 0.6 * 443.0 * scale * self.fd:
            self.ts.pop(wi)
            self.xs.pop(wi)
            self.v = None
            self.t_arr = None
            return

        sp = abs(k)
        self.v = None
        self.t_arr = None

        if k * (bx - self.xs[-1]) <= 0:
            return

        nom = (443.0 if sp > 313.0 * scale else 221.5) * scale
        span = self.ts[-1] - self.ts[0]
        tol = 0.15 + 1.5 * self.fd / (span if span > 0 else 0.06)
        tol = min(0.3, tol)

        if abs(sp - nom) > tol * nom:
            return

        k = nom if k > 0 else -nom
        sa = sum(self.ts[i] - (self.xs[i] - bx) / k for i in range(n))
        self.v = k
        self.t_arr = sa / n

    def fire(self, t, key_ms=None, now=None):
        """
        Memeriksa apakah sudah saatnya menembak tombol kemampuan (FairyFire di AHK).
        Mengizinkan aktuasi jika len(self.ts) >= 2 atau 3 untuk loop framerate rendah.
        """
        if self.done or self.v is None or len(self.ts) < 2 or (t - self.t0) < 0.04:
            return
        ms = self.key_ms if key_ms is None else key_ms
        lead = self.rod_key_lead(ms, self.gap, self.fd)
        T = self.t_arr - lead
        self.plan_t = T
        curr = now if now is not None else (time.perf_counter() if t is None else t)
        if curr > T + max(0.06, 2.0 * self.gap):
            self.done = 3  # Missed window
            return
        if T - curr > self.gap:
            return
        max_obs_staleness = max(0.35, 6.0 * self.gap)
        if self.obs_t is not None and (curr - self.obs_t) > max_obs_staleness:
            return
        if T > curr:
            diff = T - curr
            if diff <= self.gap:
                time.sleep(diff)
        self.fire_space = True
        self.fire_key = True
        self.press_t = time.perf_counter()
        self.done = 1

    def step(self, frame, t=None, key_ms=None):
        """
        Menjalankan 1 siklus pemindaian needle & star Black Fairy (FairyStep di AHK).
        """
        fairy_k = getattr(self, 'key', None) or getattr(config, 'FAIRY_KEY', 'shift')
        if not self.ready or frame is None or not hasattr(frame, "shape") or frame.size == 0 or len(frame.shape) < 2:
            return {
                "active": False,
                "needle_x": None,
                "star_x": self.fairy_bx,
                "star_y": None,
                "velocity": None,
                "t_arr": None,
                "done": 0,
                "fire_space": False,
                "fire_key": False,
                "fairy_key": fairy_k,
                "plan_t": None,
                "press_t": None,
                "gap": getattr(self, 'gap', 1.0 / 60.0),
                "fd": getattr(self, 'fd', 1.0 / 60.0),
                "obs_t": None
            }
        if t is None:
            t = time.perf_counter()
        if self.last_t is not None:
            self.gap = self.rod_gap_add(t - self.last_t)
        self.last_t = t
        self.fire_space = False
        self.fire_key = False

        found, hc, hl = self.fairy_hole(frame)
        scale = self.scale
        ok = False
        stable = False

        if found and hl >= 10.0 * scale:
            if self.first_t is None:
                self.first_t = t
            ok = (30.0 * scale <= hl <= 44.0 * scale and self.fairy_wide(frame, hc))
            stable = (ok and self.prev_hc is not None and abs(hc - self.prev_hc) <= scale + 0.5)
            self.prev_hc = hc if ok else None
        else:
            self.first_t = None
            self.prev_hc = None

        if not self.on:
            if stable and self.first_t is not None and (t - self.first_t) >= 0.2:
                if self.seen_t is None or (t - self.seen_t) >= 1.0 or not self.done:
                    self.clear_obs()
                    self.on = True
                    self.t0 = t
                    self.sy = hc
                self.seen_t = t
            if not self.on:
                return {
                    "active": False,
                    "needle_x": self.last_x,
                    "star_x": self.fairy_bx,
                    "star_y": self.sy,
                    "velocity": self.v,
                    "t_arr": self.t_arr,
                    "done": self.done,
                    "fire_space": False,
                    "fire_key": False,
                    "fairy_key": fairy_k,
                    "plan_t": self.plan_t,
                    "press_t": self.press_t,
                    "gap": self.gap,
                    "fd": self.fd,
                    "obs_t": self.obs_t
                }
        elif ok:
            if abs(hc - self.sy) <= 2.5 * scale + 0.5:
                self.sy += 0.2 * (hc - self.sy)
                self.seen_t = t
            elif stable:
                self.clear_obs()
                self.sy = hc
                self.t0 = t
                self.seen_t = t

        if (self.seen_t is not None and (t - self.seen_t) > 0.35) or (self.t0 is not None and (t - self.t0) > 2.5):
            self.on = False
            return {
                "active": False,
                "needle_x": self.last_x,
                "star_x": self.fairy_bx,
                "star_y": self.sy,
                "velocity": self.v,
                "t_arr": self.t_arr,
                "done": self.done,
                "fire_space": False,
                "fire_key": False,
                "fairy_key": fairy_k,
                "plan_t": self.plan_t,
                "press_t": self.press_t,
                "gap": self.gap,
                "fd": self.fd,
                "obs_t": self.obs_t
            }

        if self.done or not self.fairy_rows(self.sy, frame.shape[0]):
            return {
                "active": self.on,
                "needle_x": self.last_x,
                "star_x": self.fairy_bx,
                "star_y": self.sy,
                "velocity": self.v,
                "t_arr": self.t_arr,
                "done": self.done,
                "fire_space": False,
                "fire_key": False,
                "fairy_key": fairy_k,
                "plan_t": self.plan_t,
                "press_t": self.press_t,
                "gap": self.gap,
                "fd": self.fd,
                "obs_t": self.obs_t
            }

        pred = None
        got = False
        cx = None

        if self.last_x is not None and self.last_xt is not None:
            dt = t - self.last_xt
            dir_x = 1.0 if self.last_x < self.fairy_bx else -1.0
            v = self.v if self.v is not None else dir_x * 443.0 * scale
            pred = self.last_x + v * dt
            w = 24.0 * scale + (0.2 if self.v is not None else 0.8) * 443.0 * scale * dt
            xa = max(self.fairy_xa, int(round(pred - w)))
            xb = min(self.fairy_xb, int(round(pred + w)))
            if xb > xa:
                got, cx = self.fairy_cap(frame, xa, xb, pred)

        if not got:
            got, cx = self.fairy_cap(frame, self.fairy_xa, self.fairy_xb, pred)

        if got:
            self.observe(t, cx)

        self.fire(t, key_ms=key_ms, now=t)

        return {
            "active": self.on,
            "needle_x": self.last_x,
            "star_x": self.fairy_bx,
            "star_y": self.sy,
            "velocity": self.v,
            "t_arr": self.t_arr,
            "done": self.done,
            "fire_space": self.fire_space,
            "fire_key": self.fire_key,
            "fairy_key": fairy_k,
            "plan_t": self.plan_t,
            "press_t": self.press_t,
            "gap": self.gap,
            "fd": self.fd,
            "obs_t": self.obs_t
        }


def fairy_cross_at(c, sc, bar_frame):
    """
    Memeriksa keberadaan cross marker di tengah bar Black Fairy (FairyCrossAt di AHK).
    Mendukung variasi pencahayaan siang/malam Roblox dan shader air.
    """
    h, w = bar_frame.shape[:2]
    hw = int(round(36 * sc))
    st = max(1, int(round(2 * sc)))
    x0 = max(0, int(round(c - hw)))
    x1 = min(w - 1, int(round(c + hw)))
    if x1 - x0 < 4:
        return False

    ys = [min(h - 1, int(round(f * h))) for f in (0.35, 0.5, 0.65, 0.8)]
    sub = bar_frame[ys, x0:x1 + 1:st].astype(np.int16)
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    ok_px = (
        ((g - b) >= 5) & ((r - b) >= 5) & (np.abs(r - g) <= 12) &
        (r <= 80) & (g <= 80) & ((b * 10) <= (r * 7)) & ((b * 10) <= (g * 7))
    )
    col_hits = np.sum(ok_px, axis=0) >= 2
    n_cols = int(np.sum(col_hits))
    if n_cols == 0:
        return False
    n = n_cols * st
    if n < 10 * sc:
        return False
    xs = np.arange(x0, x1 + 1, st, dtype=np.float64)[col_hits]
    mean_x = float(np.mean(xs))
    return abs(mean_x - c) <= 16 * sc


# Buffer histori lebar bar adaptif Black Fairy (FairyLw di AHK)
_fairy_lw_history = []

def fairy_lw_push(w):
    """Menyimpan lebar bar Black Fairy terkonfirmasi ke dalam history buffer adaptif (FairyLwPush di AHK)."""
    global _fairy_lw_history
    # Hanya menerima lebar yang masuk akal (>= 80 px) agar tidak diracuni oleh dagger ~25-35px
    if w is not None and 80 <= w <= 550:
        _fairy_lw_history.append(float(w))
        if len(_fairy_lw_history) > 10:
            _fairy_lw_history.pop(0)

def fairy_lw_get(fallback=None):
    """Mengembalikan median lebar bar yang telah dipelajari, atau fallback jika buffer masih kosong."""
    global _fairy_lw_history
    if _fairy_lw_history:
        return float(np.median(_fairy_lw_history))
    return fallback

def fairy_lw_clear():
    """Mereset history buffer lebar bar adaptif."""
    global _fairy_lw_history
    _fairy_lw_history.clear()


def fairy_lines(bar_frame, prev_bar_l=None, prev_bar_w=None, prev_fish_x=None, screen_width=None, prev_bar_age=None):
    """
    Deteksi bar dan fish marker untuk Black Fairy menggunakan edge profiling (FairyLines di AHK).
    Mendukung adaptive bar width learning (FairyLwPush), Mode 2 candidate acceptance,
    dan tracking proximity dengan penalti jarak pc.
    """
    if bar_frame is None or not hasattr(bar_frame, "shape") or bar_frame.size == 0 or len(bar_frame.shape) < 2:
        return {"bar_found": False, "bar_left": -1, "bar_right": -1, "bar_center": -1, "fish_found": False, "fish_x": -1, "has_cross": False}

    h, w = bar_frame.shape[:2]
    sc = w / 1016.0
    norm_scale = sc / 0.75

    # Menentukan fallback lebar bar Black Fairy (~372 px pada 1920p, ~403 px toleransi lama)
    base_372 = 372.0 * norm_scale
    base_403 = 402.816 * norm_scale

    learned_w = fairy_lw_get()
    if prev_bar_w is not None and prev_bar_w >= 80:
        sw = float(prev_bar_w)
    elif learned_w is not None and learned_w >= 80:
        sw = float(learned_w)
    else:
        sw = base_372

    effective_age = 0 if (prev_bar_age is None and prev_bar_l is not None and prev_bar_l >= 0) else prev_bar_age
    is_tracking = (
        prev_bar_l is not None and prev_bar_l >= 0 and
        effective_age is not None and effective_age <= 12
    )

    # Hitung LineHits: selisih intensitas vertikal antar kolom bersebelahan
    gray = bar_frame[0:h:3, :, :].astype(np.int32).sum(axis=2)
    diff = np.abs(np.diff(gray, axis=1))
    hits = np.sum(diff > 54, axis=0)
    rows = gray.shape[0]
    need = max(2, int(round(rows * 0.5)))

    hit_cols = np.where(hits >= need)[0] + 1
    line_list = []
    if len(hit_cols) > 0:
        s = hit_cols[0]
        p = hit_cols[0]
        for col in hit_cols[1:]:
            if col - p <= 3:
                p = col
            else:
                line_list.append((s + p) // 2)
                s = col
                p = col
        line_list.append((s + p) // 2)

    edges = [x for x in line_list if 2 <= x <= w - 3]
    m = len(edges)
    bar_found = False
    has_cross = False
    lo = -1
    hi = -1

    if m >= 2 and sw > 0:
        candidates = []
        for a in range(m - 1):
            for b in range(a + 1, m):
                width_cand = edges[b] - edges[a]
                if w * 0.25 <= width_cand <= w * 0.88:
                    if prev_bar_w is not None and prev_bar_w >= 80:
                        d = abs(width_cand - sw)
                        sw_ref = sw
                    elif learned_w is not None and learned_w >= 80:
                        d = min(abs(width_cand - learned_w), max(0.0, base_372 - width_cand, width_cand - base_403))
                        sw_ref = learned_w
                    else:
                        d = max(0.0, base_372 - width_cand, width_cand - base_403)
                        sw_ref = base_372 if abs(width_cand - base_372) <= abs(width_cand - base_403) else base_403
                    tol = max(sw_ref * 0.05 + 4, 20.0)
                    s_score = (0 if d <= tol else 1000) + d

                    # Penalti jarak pc terhadap bar posisi frame sebelumnya agar tracking mengunci bar bergerak
                    if is_tracking and prev_bar_l is not None and prev_bar_l >= 0:
                        pc = prev_bar_l + (prev_bar_w if prev_bar_w and prev_bar_w >= 80 else sw) / 2.0
                        cand_c = (edges[a] + edges[b]) / 2.0
                        s_score += abs(cand_c - pc)

                    candidates.append((s_score, edges[a], edges[b], d))

        candidates.sort(key=lambda item: item[0])
        track_cand = None
        proximity_limit = max(25, int(round(35 * sc)))

        for i, cd in enumerate(candidates[:16]):
            if cd[3] > sw * 0.35 + 3:
                continue

            if is_tracking and cd[0] < 1000:
                if abs(cd[1] - prev_bar_l) <= proximity_limit:
                    if track_cand is None or abs(cd[1] - prev_bar_l) < abs(track_cand[1] - prev_bar_l):
                        track_cand = cd

            if fairy_cross_at((cd[1] + cd[2]) / 2.0 + 13 * sc, sc, bar_frame):
                lo = cd[1]
                hi = cd[2]
                bar_found = True
                has_cross = True
                fairy_lw_push(hi - lo)
                break

        # Upstream AHK Mode 2: menerima kandidat tracking tanpa konfirmasi cross marker
        # jika cross tertutup sementara oleh ikan atau animasi air
        if not bar_found and track_cand is not None:
            lo = track_cand[1]
            hi = track_cand[2]
            bar_found = True
            has_cross = False

    # Single-edge check jika bar menyentuh batas kiri/kanan layar (FairyPick di AHK)
    if not bar_found and edges:
        for x in edges:
            if x + sw > w - 3 and fairy_cross_at(x + sw / 2.0 + 13 * sc, sc, bar_frame):
                lo = x
                hi = int(round(x + sw))
                bar_found = True
                has_cross = True
                fairy_lw_push(hi - lo)
                break
            if x - sw < 2 and fairy_cross_at(x - sw / 2.0 + 13 * sc, sc, bar_frame):
                lo = int(round(x - sw))
                hi = x
                bar_found = True
                has_cross = True
                fairy_lw_push(hi - lo)
                break

    # Tracking posisi bar dari frame sebelumnya jika hanya 1 edge terdeteksi
    if not bar_found and edges and is_tracking:
        pL = prev_bar_l
        pR = prev_bar_l + (prev_bar_w if prev_bar_w is not None and prev_bar_w > 0 else sw) - 1
        best_dist = 999999.0
        side = "L"
        ed = -1
        for x in edges:
            dist_l = abs(x - pL)
            if dist_l < best_dist:
                best_dist = dist_l
                side = "L"
                ed = x
            dist_r = abs(x - pR)
            if dist_r < best_dist:
                best_dist = dist_r
                side = "R"
                ed = x
        proximity_limit = max(25, int(round(35 * sc)))
        if best_dist <= proximity_limit and ed >= 0:
            cand_lo = ed if side == "L" else int(round(ed - sw))
            cand_hi = int(round(ed + sw)) if side == "L" else ed
            if fairy_cross_at((cand_lo + cand_hi) / 2.0 + 13 * sc, sc, bar_frame):
                lo = cand_lo
                hi = cand_hi
                bar_found = True
                has_cross = True
                fairy_lw_push(hi - lo)

    if not bar_found:
        lo = -1
        hi = -1
    else:
        lo = max(0, lo)
        hi = min(w - 1, hi)

    fish_found = False
    fish_x = -1
    b_ok = bar_found and lo >= 0 and hi > lo
    if line_list and b_ok:
        n_lines = len(line_list)
        bl = lo
        br = hi
        bc = (lo + hi) / 2.0
        nr = max(8.0, 14.0 * sc)

        cs = []
        for j, x in enumerate(line_list):
            cs.append((float(x), 15.0 * sc, 1))
            if j + 1 < n_lines:
                diff_x = line_list[j + 1] - x
                if 4 <= diff_x <= 20:
                    cs.append(((x + line_list[j + 1]) / 2.0, 0.0, 0))

        best = None
        best_score = float('inf')
        alt = None
        best_score_alt = float('inf')

        for c, base_cost, is_single in cs:
            trk = prev_fish_x is not None and prev_fish_x >= 0 and abs(c - prev_fish_x) <= (12.0 * sc + 2.0)
            ed = (abs(c - bl) <= nr or abs(c - br) <= nr)
            if ed and not trk:
                continue
            s = base_cost + (abs(c - prev_fish_x) if (prev_fish_x is not None and prev_fish_x >= 0) else abs(c - bc))
            if ed:
                s += 150.0 * sc
            if c < bl or c > br:
                s += 30.0 * sc
            if is_single and abs(c - (bc - 8.0 * sc)) <= (5.0 * sc + 1.0):
                if trk and s < best_score_alt:
                    best_score_alt = s
                    alt = c
                continue
            if s < best_score:
                best_score = s
                best = c

        if best is None:
            best = alt
        if best is not None:
            fish_x = int(round(best))
            fish_found = True
        elif line_list:
            interior_lines = [x for x in line_list if abs(x - bl) > nr and abs(x - br) > nr]
            if interior_lines:
                best_diff = float('inf')
                for x in interior_lines:
                    diff_val = abs(x - prev_fish_x) if prev_fish_x is not None and prev_fish_x >= 0 else abs(x - bc)
                    if diff_val < best_diff:
                        best_diff = diff_val
                        fish_x = x
                        fish_found = True

    bar_center = (lo + hi) // 2 if bar_found else -1
    return {
        "bar_found": bar_found,
        "bar_left": lo,
        "bar_right": hi,
        "bar_center": bar_center,
        "fish_found": fish_found,
        "fish_x": fish_x,
        "has_cross": has_cross
    }


def detect_black_fairy(frame_rgb, note_frame_rgb=None, fairy_scanner=None, key_ms=None, t=None,
                       bar_offset_y=18, bar_height=28, prev_bar_l=None, prev_bar_w=None, prev_fish_x=None,
                       prev_bar_age=None):
    """
    Pemindaian lengkap joran Black Fairy:
    1. Pemindaian bar dan fish pada frame pancingan (FairyLines / standard fallback).
    2. Pemindaian pergerakan needle pisau & star pada area di atas bar (FairyStep).
    """
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.size == 0 or len(frame_rgb.shape) < 2:
        return {
            "active": False,
            "bar_found": False,
            "bar_center": -1,
            "bar_left": -1,
            "bar_right": -1,
            "fish_found": False,
            "fish_x": -1,
            "target_x": -1,
            "frame_width": 0,
            "special_rod": "Black Fairy",
            "fairy_active": False,
            "needle_x": None,
            "star_x": None,
            "star_y": None,
            "fairy_velocity": None,
            "t_arr": None,
            "fairy_done": 0,
            "fire_space": False,
            "fire_key": False,
            "fairy_key": getattr(config, 'FAIRY_KEY', 'shift'),
            "gap": 1.0 / 60.0,
            "fd": 1.0 / 60.0,
            "obs_t": None
        }

    h, w = frame_rgb.shape[:2]
    config_bar_h = getattr(config, 'BAR_HEIGHT', bar_height)
    config_top_extra = getattr(config, 'BAR_TOP_EXTRA', bar_offset_y)

    # Pisahkan strip bar jika frame mencakup padding
    if h >= config_bar_h + config_top_extra - 2:
        bar_frame = frame_rgb[config_top_extra:config_top_extra + config_bar_h]
    else:
        bar_frame = frame_rgb

    # 1. Deteksi Bar & Fish menggunakan FairyLines
    lines_res = fairy_lines(
        bar_frame,
        prev_bar_l=prev_bar_l,
        prev_bar_w=prev_bar_w,
        prev_fish_x=prev_fish_x,
        screen_width=getattr(config, 'SCREEN_WIDTH', 1920),
        prev_bar_age=prev_bar_age
    )
    bar_found = lines_res["bar_found"]
    has_cross = lines_res.get("has_cross", False)
    bar_left = lines_res["bar_left"]
    bar_right = lines_res["bar_right"]
    bar_center = lines_res["bar_center"]
    fish_found = lines_res["fish_found"]
    fish_x = lines_res["fish_x"]

    # Fallback ke deteksi warna standar (run-based) jika FairyLines belum mengunci bar
    if not bar_found:
        best_fb, _ = _detect_standard_bar(bar_frame, w, min_bar_w=80)
        if best_fb is not None:
            bar_left, bar_right = best_fb
            bar_w = bar_right - bar_left
            if bar_w >= 80:
                bar_center = bar_left + (bar_w // 2)
                bar_found = True
                has_cross = True
                # Fallback warna ikan HANYA diizinkan jika bar ditemukan lewat fallback warna sintetis
                if not fish_found:
                    fish_found, fish_x = _detect_standard_fish(
                        bar_frame, w, last_fish_x=prev_fish_x if prev_fish_x is not None else -1
                    )

    # 2. Pemindaian Fairy Knife & Star di area note
    fairy_info = {
        "active": False,
        "needle_x": None,
        "star_x": None,
        "star_y": None,
        "velocity": None,
        "t_arr": None,
        "done": 0,
        "fire_space": False,
        "plan_t": None,
        "press_t": None,
        "gap": 1.0 / 60.0,
        "fd": 1.0 / 60.0,
        "obs_t": None
    }

    scan_target_frame = note_frame_rgb
    if scan_target_frame is None and h > 100:
        # Jika satu frame besar vertikal diberikan
        scan_target_frame = frame_rgb

    if scan_target_frame is not None and fairy_scanner is not None:
        fairy_info = fairy_scanner.step(scan_target_frame, t=t, key_ms=key_ms)

    minigame_active = bar_found or fairy_info.get("active", False)
    if not minigame_active:
        bar_found = False
        has_cross = False
        bar_center = -1
        bar_left = -1
        bar_right = -1
        fish_found = False
        fish_x = -1

    return {
        "active": minigame_active,
        "bar_found": bar_found,
        "has_cross": has_cross,
        "bar_center": bar_center,
        "bar_left": bar_left,
        "bar_right": bar_right,
        "fish_found": fish_found,
        "fish_x": fish_x,
        "target_x": fish_x,
        "frame_width": w,
        "special_rod": "Black Fairy",
        "fairy_active": fairy_info.get("active", False),
        "needle_x": fairy_info.get("needle_x"),
        "star_x": fairy_info.get("star_x"),
        "star_y": fairy_info.get("star_y"),
        "fairy_velocity": fairy_info.get("velocity"),
        "t_arr": fairy_info.get("t_arr"),
        "fairy_done": fairy_info.get("done", 0),
        "fire_space": fairy_info.get("fire_space", False),
        "fire_key": fairy_info.get("fire_key", fairy_info.get("fire_space", False)),
        "fairy_key": fairy_info.get("fairy_key", getattr(config, 'FAIRY_KEY', 'shift')),
        "plan_t": fairy_info.get("plan_t"),
        "press_t": fairy_info.get("press_t"),
        "gap": fairy_info.get("gap", 1.0 / 60.0),
        "fd": fairy_info.get("fd", 1.0 / 60.0),
        "obs_t": fairy_info.get("obs_t")
    }


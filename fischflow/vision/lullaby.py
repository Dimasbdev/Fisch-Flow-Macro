"""
Lullaby rod vision detection and Metronome calibration / crossing scanner.

Detects:
  1. Pastel rainbow (peach -> cream -> cyan) and dimmed olive catching bar
     (`bar_left`, `bar_right`, `bar_center`), rejecting snowy backgrounds.
  2. Tall dark vertical fish line (`fish_x`), ignoring the shorter hollow
     center star emblem.
  3. Overhead Metronome semicircle arc around `(bx, by, radius)`:
     - Calibrates arc radius and bright hit-sector intervals across all 6 modes
       (Prismatic Sinfonia, Serene Hymn, Resistant Composition, Strengthening
       Melody, Quickening Symphony, Fortuitous Harmony).
     - Tracks the pendulum arm angle continuously while ignoring Moonlight Ray
       vertical beams and red miss flashes.
     - Emits `lullaby_hit=True` once per armed sector entry/crossing.
"""

from __future__ import annotations

import math
import time
import numpy as np

from fischflow.core import config
from fischflow.vision.common import find_row_runs

# 91 angular bins across upper semicircle [180°, 360°] at 2° resolution
_ARC_ANGLES_DEG = np.arange(180, 361, 2, dtype=np.int32)
_ARC_ANGLES_RAD = np.deg2rad(_ARC_ANGLES_DEG.astype(np.float32))
_ARC_COS = np.cos(_ARC_ANGLES_RAD)
_ARC_SIN = np.sin(_ARC_ANGLES_RAD)
_N_ARC_BINS = int(_ARC_ANGLES_DEG.size)

# Fine 1° grid & outer spearhead-rim sampling ratios used inside glowing wide bright sectors
_ARC1_ANGLES_DEG = np.arange(180, 361, 1, dtype=np.int32)
_ARC1_ANGLES_RAD = np.deg2rad(_ARC1_ANGLES_DEG.astype(np.float32))
_ARC1_COS = np.cos(_ARC1_ANGLES_RAD)
_ARC1_SIN = np.sin(_ARC1_ANGLES_RAD)
_DARK_RIM_RATIOS = (0.82, 0.88, 0.94, 1.00, 1.06)


# Multi-radius sampling fractions relative to calibrated outer Metronome ring `R`
_BLADE_RING_RATIOS = (0.68, 0.78, 0.88, 0.98)


def _lullaby_bar_mask(frame_rgb: np.ndarray):
    """Return `(bar_mask, chroma_mask, warm_mask)` boolean arrays for Lullaby's catching bar."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)

    # Normal pastel rainbow fill (peach -> cream -> cyan); reject white/blue-white snow & low-B yellow bait text
    pastel = (
        ((r >= 225) & (b >= 175) & ((r - b) >= 18))
        | ((b >= 222) & (g >= 220) & (minc >= 180) & ((b - r) >= 16))
        | ((g >= 228) & (r >= 216) & (b >= 200) & ((g - minc) >= 12))
    )
    warm = (r >= 215) & (b >= 170) & ((r - b) >= 18) & (minc >= 165)
    cool = (b >= 222) & (g >= 220) & ((b - r) >= 16) & (minc >= 180)
    # Dimmed / translucent warm-olive state during miss/cooldown ticks (also over bright snow)
    olive = (
        (r >= 72)
        & (r <= 170)
        & (g >= 70)
        & (g <= 166)
        & (b >= 38)
        & (b <= 146)
        & ((r - b) >= 12)
        & ((g - b) >= 9)
    )
    warm_mask = warm | olive
    chroma = warm_mask | cool
    bar_mask = pastel | olive
    return bar_mask, chroma, warm_mask


def _lullaby_dimmed_track_mask(frame_rgb: np.ndarray) -> np.ndarray:
    """Broad translucent-bar mask over dark/blue water, night slate, or cool snow during active tracking."""
    r = frame_rgb[:, :, 0].astype(np.int16)
    g = frame_rgb[:, :, 1].astype(np.int16)
    b = frame_rgb[:, :, 2].astype(np.int16)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    # Translucent dimmed bar sits visibly brighter than dark track (rgb < 65) and avoids pure black/red flash
    return (
        (maxc >= 92)
        & (minc >= 58)
        & (maxc <= 246)
        & ((r - b) <= 65)
        & ((b - r) <= 55)
    )


class LullabyScanner:
    """Temporal state and Metronome sector/pendulum tracker for Lullaby rod."""

    def __init__(self, sector_focus: str | None = None):
        self.sector_focus = str(sector_focus or getattr(config, "LULLABY_SECTOR_FOCUS", "sides")).strip().lower()
        self.reset()

    def reset(self):
        self.last_bar_l = None
        self.last_bar_r = None
        self.bar_widths = []
        self.bar_age = 0
        self.last_bar_top = None
        self.last_bar_bottom = None
        self.last_fish_x = -1
        self.fish_age = 0

        # Metronome state
        self.radius = 0
        self.arc_min_lum = None  # rolling minimum brightness per 2° bin (shape _N_ARC_BINS)
        self.arc_max_lum = None  # rolling maximum brightness per 2° bin (shape _N_ARC_BINS)
        self.sectors = []        # all calibrated bright (deg_start, deg_end) intervals
        self.active_sector_idx = None  # locked single sector index when sector_focus == "single"
        self.frame_count = 0
        self.prev_pend_deg = None
        self.pend_deg = None
        self.pend_vel_deg = 0.0
        self.dark_track_streak = 0
        self.away_streak = 0
        self._last_dark_t = 0.0
        self._prev_cols_lum = None
        self.miss_frames = 0
        self.sector_armed = {}   # idx -> bool (True once pendulum visited outside sector)
        self.last_hit_sector = None
        self.last_hit_frame = -100
        self.hit_count = 0
        self.stable_bt_count = 0
        self._settled_frames = 0
        self._settled_t0 = None
        self._last_scan_bt = None
        self.arc_med_lum = None
        self._stuck_deg_val = None
        self._stuck_deg_streak = 0
        self._ring_maxc_1 = None
        self._dark_min_1 = None

        # Multi-radius blade background & observed angular sweep range [deg_lo, deg_hi]
        self._rings_buf = []              # startup buffer (first 5 frames)
        self._rings_bg = None             # fast selective EMA background (4, 91, 3) float32
        self._last_rings_snap = None
        self._obs_min_deg = None
        self._obs_max_deg = None

        # Predictive Phase-Locked Oscillator (PLL) state
        self._pll_raw_samples = []        # list of (t, deg) fresh clean blade frames
        self._pll_unwrapped = []          # list of (t, phi_unwrapped)
        self._pll_omega = None            # rad/s (2*pi / T_est)
        self._pll_period_s = None         # T_est in seconds
        self._pll_out_of_lock = 0
        self._pll_scheduled_sector = None
        self._pll_scheduled_target_t = None
        self._pll_scheduled_fire_t = None
        self._pll_consumed_targets = {}   # sector_idx -> last fired target_t
        self._pll_consumed_roles = {}     # role ('L','R','C',...) -> last fired target_t
        self._last_hit_t = -99.0
        self._last_clean_t = 0.0

    def _sweep_bounds(self) -> tuple[float, float]:
        """Return symmetric pendulum apex span without frame-to-frame jitter."""
        if self._pll_raw_samples and (self._pll_raw_samples[-1][0] - self._pll_raw_samples[0][0]) >= 1.6:
            cutoff = self._pll_raw_samples[-1][0] - 2.5
            rec_degs = [d for t, d in self._pll_raw_samples if t >= cutoff]
            lefts = [d for d in rec_degs if d <= 196.0]
            rights = [d for d in rec_degs if d >= 344.0]
            if lefts and rights:
                d_lo = float(np.clip(np.percentile(lefts, 10), 180.0, 190.0))
                d_hi = float(np.clip(np.percentile(rights, 90), 350.0, 360.0))
                if (d_hi - d_lo) >= 150.0:
                    return d_lo, d_hi
        return 185.0, 355.0

    def _deg_to_u(self, deg: float) -> float:
        d_lo, d_hi = self._sweep_bounds()
        return float(np.clip((float(deg) - d_lo) / max(100.0, d_hi - d_lo), 0.0, 1.0))

    def _sector_target_phases(self, sec: tuple[int, int]) -> list[float]:
        """Return continuous phase targets phi in [0, 2*pi) centered in `sec`."""
        s0, s1 = int(sec[0]), int(sec[1])
        d_lo, d_hi = self._sweep_bounds()
        if s0 <= max(184, int(math.ceil(d_lo)) + 1):
            return [0.0]                  # Left turnaround apex (centered inside left sector)
        if s1 >= min(356, int(math.floor(d_hi)) - 1):
            return [float(np.pi)]         # Right turnaround apex (centered inside right sector)
        # Isolated narrow middle sector around 270 deg: lock to true 270 apex so aurora bleed doesn't skew edge
        if s0 > 212 and s1 < 328 and s0 <= 274 <= s1 and (s1 - s0) <= 44:
            mid = 270.0
        else:
            mid = float(np.clip(0.5 * (s0 + s1), d_lo + 2.0, d_hi - 2.0))
        u_mid = self._deg_to_u(mid)
        phi_right = float(np.pi) * u_mid
        phi_left = float(np.pi) * (2.0 - u_mid)
        return [phi_right, phi_left]

    @staticmethod
    def _sector_role(sec: tuple[int, int]) -> str:
        """Stable semantic role ('L', 'R', 'C', 'W') independent of list index shifts."""
        a, b = int(sec[0]), int(sec[1])
        mid = 0.5 * (a + b)
        if (b - a) > 48:
            return "WL" if mid < 270.0 else "WR"
        if a <= 212 and mid < 235.0:
            return "L"
        if b >= 328 and mid > 305.0:
            return "R"
        return "C"

    def mark_hit_consumed(self, sector_idx: int | None, target_t: float | None):
        """Synchronize sub-frame controller firing so the same beat is never fired twice."""
        if sector_idx is not None and target_t is not None:
            s_idx = int(sector_idx)
            self._pll_consumed_targets[s_idx] = float(target_t)
            if 0 <= s_idx < len(self.sectors):
                self._pll_consumed_roles[self._sector_role(self.sectors[s_idx])] = float(target_t)
            self._last_hit_t = float(target_t)
            self.sector_armed[s_idx] = False
            self.last_hit_sector = s_idx
            self.last_hit_frame = self.frame_count
            self.hit_count += 1
        self._pll_scheduled_fire_t = None
        self._pll_scheduled_target_t = None
        self._pll_scheduled_sector = None

    def _reset_pll(self):
        self._pll_raw_samples = []
        self._pll_unwrapped = []
        self._pll_omega = None
        self._pll_period_s = None
        self._pll_out_of_lock = 0
        self._pll_scheduled_sector = None
        self._pll_scheduled_target_t = None
        self._pll_scheduled_fire_t = None
        self._obs_min_deg = None
        self._obs_max_deg = None

    def _predict_phi(self, now_t: float) -> float | None:
        """
        Predict current continuous phase using the latest <=0.16s (or 0.28s for 0.5x) window
        for crisp instantaneous alignment without dragging in stale pre-hitch samples.
        """
        if self._pll_omega is None or not self._pll_unwrapped:
            return None
        omega = self._pll_omega
        pts = self._pll_unwrapped
        is_slow = (self._pll_period_s is not None and self._pll_period_s >= 1.30)
        win_s = 0.28 if is_slow else 0.16
        tail = [p for p in pts[-6:] if (now_t - p[0]) <= win_s]
        if len(tail) < 2:
            tail = pts[-2:]
        if is_slow:
            pi = float(np.pi)
            mid_tail = [p for p in tail if abs((p[1] % pi) - 0.5 * pi) <= 1.15]
            if len(mid_tail) >= 3:
                tail = mid_tail
        return float(np.median([phi_i + omega * (now_t - t_i) for t_i, phi_i in tail]))

    def _record_pll_sample(self, now_t: float, deg: float) -> None:
        """Ingest one fresh pendulum blade sample across [180..360] and update the PLL."""
        two_pi = 2.0 * float(np.pi)
        if self._pll_period_s is not None and self._pll_period_s >= 1.30:
            cutoff = now_t - 3.25
        elif self._pll_omega is not None:
            cutoff = now_t - 2.8
        else:
            cutoff = now_t - 1.8
        self._pll_raw_samples = [s for s in self._pll_raw_samples if s[0] >= cutoff]
        self._pll_unwrapped = [p for p in self._pll_unwrapped if p[0] >= cutoff]

        if self._pll_raw_samples:
            t_p, d_p = self._pll_raw_samples[-1]
            dt = now_t - t_p
            if dt <= 0.0:
                return
            if dt <= 0.14 and abs(deg - d_p) > (24.0 + 1350.0 * dt):
                return
            # Ignore frozen/stale blade plateaus so flat (t, phi) repeats do not bias omega downward
            if abs(deg - d_p) < 1.0 and dt < 0.25:
                return

        self._pll_raw_samples.append((now_t, float(deg)))

        # Avoid direction-reversal ambiguity at turnaround plateaus (outer 10 deg near apices);
        # keep all clean traveling observations across [194..346] for crisp velocity fitting!
        d_lo, d_hi = self._sweep_bounds()
        if deg < max(190.0, d_lo + 8.0) or deg > min(350.0, d_hi - 8.0):
            return

        dir_sign = 0
        t_scan = now_t
        for t_k, d_k in reversed(self._pll_raw_samples[:-1]):
            if (t_scan - t_k) > 0.14 or (now_t - t_k) > 0.22:
                break
            t_scan = t_k
            if abs(deg - d_k) >= 3.0:
                dir_sign = 1 if (deg > d_k) else -1
                break
        if dir_sign == 0:
            return

        u_lin = self._deg_to_u(deg)
        phi_w = (float(np.pi) * u_lin) if dir_sign > 0 else (float(np.pi) * (2.0 - u_lin))
        phi_w = phi_w % two_pi

        if self._pll_omega is not None and self._pll_unwrapped:
            phi_pred = self._predict_phi(now_t)
            pred_mod = phi_pred % two_pi
            if 0.25 <= pred_mod <= (float(np.pi) - 0.25) and dir_sign < 0:
                return
            if (float(np.pi) + 0.25) <= pred_mod <= (two_pi - 0.25) and dir_sign > 0:
                return
            err = ((phi_w - pred_mod + float(np.pi)) % two_pi) - float(np.pi)
            span_now = (self._pll_unwrapped[-1][0] - self._pll_unwrapped[0][0]) if len(self._pll_unwrapped) >= 2 else 0.0
            err_tol = 0.72 if span_now < 1.35 else 0.50
            if abs(err) <= err_tol:
                self._pll_out_of_lock = 0
                self._pll_unwrapped.append((now_t, phi_pred + err))
            else:
                self._pll_out_of_lock += 1
                if self._pll_out_of_lock >= 2:
                    # Keep recent raw samples so re-lock happens immediately on current sweep
                    kept_raw = [s for s in self._pll_raw_samples if (now_t - s[0]) <= 0.35]
                    self._reset_pll()
                    self._pll_raw_samples = kept_raw
                    self._pll_unwrapped.append((now_t, phi_w))
                return
        elif self._pll_unwrapped:
            t_last, phi_last = self._pll_unwrapped[-1]
            gap = now_t - t_last
            if gap > 1.35:
                self._pll_unwrapped = [(now_t, phi_w)]
            else:
                dphi = ((phi_w - (phi_last % two_pi) + 0.30) % two_pi) - 0.30
                max_step_phi = max(0.35, 13.5 * max(0.0, gap))
                if dphi < -0.25 or dphi > max_step_phi or (gap >= 0.035 and (dphi / gap) < 1.4):
                    if gap > 0.65:
                        self._pll_unwrapped = [(now_t, phi_w)]
                    return
                self._pll_unwrapped.append((now_t, phi_last + dphi))
        else:
            self._pll_unwrapped.append((now_t, phi_w))

        self._fit_pll_frequency()

    @staticmethod
    def _is_valid_lullaby_period(period_s: float) -> bool:
        """Accept only Fisch Lullaby 1.0x (~0.72..0.92s) and 0.5x (~1.45..1.72s) cadence bands."""
        return (0.72 <= period_s <= 1.05) or (1.30 <= period_s <= 1.85)

    def _fit_pll_frequency(self) -> None:
        """Fit linear unwrapped phase rate omega = 2*pi / T across valid observations."""
        def _try_fit(pts_slice):
            if len(pts_slice) < 6:
                return None
            dt_span = pts_slice[-1][0] - pts_slice[0][0]
            dphi_span = pts_slice[-1][1] - pts_slice[0][1]
            if dt_span < 0.22 or dphi_span < 1.50:
                return None

            pi = float(np.pi)
            two_pi = 2.0 * pi
            # Once >=1.8s of both travel directions span >1 full cycle, absorb left/right apex
            # asymmetry via 3-parameter mid-arc OLS (phi ~ phi0 + delta_L * is_L + omega * dt)
            # without letting short <1-cycle intervals conflate direction offset with frequency.
            pts_mid = [p for p in pts_slice if abs((p[1] % pi) - 0.5 * pi) <= 1.15]
            is_l_mid = np.array([1.0 if (p[1] % two_pi) > pi else 0.0 for p in pts_mid], dtype=np.float64)
            if (
                len(pts_mid) >= 16
                and (pts_mid[-1][0] - pts_mid[0][0]) >= 1.80
                and int(np.sum(is_l_mid == 0.0)) >= 7
                and int(np.sum(is_l_mid == 1.0)) >= 7
            ):
                ts_m = np.array([p[0] for p in pts_mid], dtype=np.float64)
                phis_m = np.array([p[1] for p in pts_mid], dtype=np.float64)
                dt_m = ts_m - float(np.mean(ts_m))
                X_m = np.column_stack([np.ones_like(ts_m), is_l_mid, dt_m])
                beta, _, _, _ = np.linalg.lstsq(X_m, phis_m, rcond=None)
                phi0, delta_l, omega_3 = float(beta[0]), float(beta[1]), float(beta[2])
                if omega_3 > 0.0 and abs(delta_l) <= 0.28:
                    period_3 = two_pi / omega_3
                    valid_slow = (period_3 < 1.30) or (dt_span >= 0.45 and len(pts_slice) >= 8)
                    if self._is_valid_lullaby_period(period_3) and valid_slow:
                        res_3 = np.abs(phis_m - (phi0 + delta_l * is_l_mid + omega_3 * dt_m))
                        if float(np.median(res_3)) <= 0.16 and float(np.sqrt(np.mean(res_3 * res_3))) <= 0.24:
                            return omega_3, period_3

            ts = np.array([p[0] for p in pts_slice], dtype=np.float64)
            phis = np.array([p[1] for p in pts_slice], dtype=np.float64)
            t_mean = float(np.mean(ts))
            phi_mean = float(np.mean(phis))
            dt_vec = ts - t_mean
            denom = float(np.dot(dt_vec, dt_vec))
            if denom <= 1e-9:
                return None
            omega_fit = float(np.dot(dt_vec, phis - phi_mean) / denom)
            if omega_fit <= 0.0:
                return None
            period_fit = (2.0 * float(np.pi)) / omega_fit
            if not self._is_valid_lullaby_period(period_fit):
                return None
            # Slow 0.5x cadence (T >= 1.30s) needs a slightly wider initial span so Beat #1 does not
            # lock onto a noisy +/-0.2s estimate from a short 0.22s sliver.
            if period_fit >= 1.30 and (dt_span < 0.45 or len(pts_slice) < 8):
                return None
            residuals = np.abs(phis - (phi_mean + omega_fit * dt_vec))
            rms_res = float(np.sqrt(np.mean(residuals * residuals)))
            med_res = float(np.median(residuals))
            if med_res <= 0.16 and rms_res <= 0.24:
                return omega_fit, period_fit
            return None

        fit = _try_fit(self._pll_unwrapped)
        if fit is None and len(self._pll_unwrapped) >= 8:
            t_cut = self._pll_unwrapped[-1][0] - 0.90
            tail = [p for p in self._pll_unwrapped if p[0] >= t_cut]
            fit = _try_fit(tail)
            if fit is not None:
                self._pll_unwrapped = tail
        if fit is not None:
            self._pll_omega, self._pll_period_s = fit

    def _calibrate_radius(self, frame_rgb: np.ndarray, bx: float, by: float, w: int, h: int) -> int:
        min_r = max(24, int(round(w * 0.140)))
        max_r = min(int(by) - 4, int(round(w * 0.220)))
        if max_r <= min_r + 4:
            return 0

        # Score candidate radii along upper arc [192°, 348°] excluding center aurora sliver [255..285°]
        cal_mask = (_ARC_ANGLES_DEG >= 192) & (_ARC_ANGLES_DEG <= 348)
        cos_u = _ARC_COS[cal_mask]
        sin_u = _ARC_SIN[cal_mask]

        best_dark = 0
        scores = []
        step = 2 if (max_r - min_r) > 24 else 1
        for r_cand in range(min_r, max_r + 1, step):
            xs = np.clip(np.rint(bx + r_cand * cos_u).astype(np.int32), 0, w - 1)
            ys = np.clip(np.rint(by + r_cand * sin_u).astype(np.int32), 0, h - 1)
            cols = frame_rgb[ys, xs]
            dark_cnt = int(np.sum(np.max(cols, axis=1) < 55))
            scores.append((r_cand, dark_cnt))
            if dark_cnt > best_dark:
                best_dark = dark_cnt

        if best_dark < 28:
            return 0

        # Take the radial midpoint across candidates >= 88% of peak black-arc count
        # so sampling hits the dead center of the thick ring rather than either rim.
        thresh = max(28, int(round(best_dark * 0.88)))
        top_rs = [rc for rc, dc in scores if dc >= thresh]
        if not top_rs:
            return 0
        return int(round(float(np.median(top_rs))))

    def _compute_sectors(self) -> list[tuple[int, int]]:
        if self.arc_min_lum is None:
            return []
        # Exclude extreme bottom 180..184 & 356..360 horizon edges during baseline run extraction,
        # then extend valid edge sectors all the way out to 180 / 360.
        core = (_ARC_ANGLES_DEG >= 186) & (_ARC_ANGLES_DEG <= 354) & (self.arc_min_lum >= 85.0)
        runs = find_row_runs(core, gap=2)
        merged = []
        for s_i, e_i in runs:
            if merged:
                prev_s, prev_e = merged[-1]
                gap_deg = int(_ARC_ANGLES_DEG[s_i] - _ARC_ANGLES_DEG[prev_e])
                gap_slice = self.arc_min_lum[prev_e + 1:s_i]
                # Merge if separated by tiny outline/pendulum artifact (< 14 deg) or gap never became dark black
                if gap_deg <= 14 or (gap_slice.size > 0 and float(np.min(gap_slice)) >= 48.0):
                    merged[-1] = (prev_s, e_i)
                    continue
            merged.append((s_i, e_i))

        sectors = []
        for s_i, e_i in merged:
            a0 = int(_ARC_ANGLES_DEG[s_i])
            a1 = int(_ARC_ANGLES_DEG[e_i])
            if (a1 - a0) < 6:
                continue
            if a0 <= 190:
                a0 = 180
            if a1 >= 350:
                a1 = 360
            sectors.append((a0, a1))

        # Reconcile arming state cleanly when sectors list updates
        new_armed = {}
        for idx, _sec in enumerate(sectors):
            new_armed[idx] = self.sector_armed.get(idx, True)
        self.sector_armed = new_armed
        return sectors

    @staticmethod
    def _angle_in_sector(deg: float, sec: tuple[int, int], pad: float = 4.0) -> bool:
        return (sec[0] - pad) <= deg <= (sec[1] + pad)

    def _detect_bright_sector_blade(
        self,
        frame_rgb: np.ndarray,
        bx: float,
        by: float,
        w: int,
        h: int,
        frame_changed: bool,
    ) -> float | None:
        """
        Detect the dark spearhead rim over glowing wide bright sectors (e.g. Quickening
        `[180°, 272°]` or Fortuitous `[268°, 360°]`) where white sector glow saturates the
        RGB background subtraction, plus white-on-black outside calibrated sectors.
        """
        if self.radius <= 0:
            return None

        stk = []
        for mult in _DARK_RIM_RATIOS:
            rr = float(self.radius) * float(mult)
            xs = np.clip(np.rint(bx + rr * _ARC1_COS).astype(np.int32), 0, w - 1)
            ys = np.clip(np.rint(by + rr * _ARC1_SIN).astype(np.int32), 0, h - 1)
            stk.append(frame_rgb[ys, xs].astype(np.float32))
        stk_arr = np.stack(stk, axis=0)
        maxc = np.max(stk_arr, axis=2)
        spread = maxc - np.min(stk_arr, axis=2)
        if self._ring_maxc_1 is None:
            self._ring_maxc_1 = maxc.copy()
        elif frame_changed:
            self._ring_maxc_1 = np.maximum(self._ring_maxc_1 - 0.4, maxc)

        r_xs = np.clip(np.rint(bx + float(self.radius) * _ARC1_COS).astype(np.int32), 0, w - 1)
        r_ys = np.clip(np.rint(by + float(self.radius) * _ARC1_SIN).astype(np.int32), 0, h - 1)
        cols_r = frame_rgb[r_ys, r_xs].astype(np.float32)
        lum_r = np.mean(cols_r, axis=1)
        maxc_r = np.max(cols_r, axis=1)
        minc_r = np.min(cols_r, axis=1)
        if self._dark_min_1 is None:
            self._dark_min_1 = lum_r.copy()
        elif frame_changed:
            self._dark_min_1 = np.minimum(self._dark_min_1 + 0.5, lum_r)

        if not self.sectors:
            return None

        in_sec = np.zeros(_ARC1_ANGLES_DEG.size, dtype=bool)
        for a, b in self.sectors:
            if (b - a) >= 24:
                in_sec |= (_ARC1_ANGLES_DEG >= max(184, a + 2)) & (_ARC1_ANGLES_DEG <= min(354, b - 2))
        if not np.any(in_sec):
            return None

        in_black = (self._dark_min_1 < 72.0) & (_ARC1_ANGLES_DEG >= 186) & (_ARC1_ANGLES_DEG <= 354)
        for a, b in self.sectors:
            in_black &= (_ARC1_ANGLES_DEG < (a - 2)) | (_ARC1_ANGLES_DEG > (b + 2))

        dark_rim_cnt = np.sum((self._ring_maxc_1 >= 175.0) & (maxc < 145.0) & (spread < 45.0), axis=0)
        l_cand = in_sec & (dark_rim_cnt >= 2)
        r_cand = (
            in_black
            & (maxc_r >= 205.0)
            & (minc_r >= 165.0)
            & ((lum_r - self._dark_min_1) >= 100.0)
            & ((cols_r[:, 0] - cols_r[:, 1]) < 35.0)
        )
        runs = find_row_runs(l_cand | r_cand, gap=14)
        valid = []
        for s_i, e_i in runs:
            span = int(_ARC1_ANGLES_DEG[e_i] - _ARC1_ANGLES_DEG[s_i])
            if 2 <= span <= 34:
                valid.append((float(_ARC1_ANGLES_DEG[s_i] + _ARC1_ANGLES_DEG[e_i]) * 0.5, span))
        if not valid:
            return None
        if self.pend_deg is not None and len(valid) > 1:
            pred = self.pend_deg + self.pend_vel_deg
            return min(valid, key=lambda c: abs(c[0] - pred))[0]
        return max(valid, key=lambda c: c[1])[0]

    def _detect_pendulum_angle(
        self,
        cols: np.ndarray,
        lum: np.ndarray,
        cur_rings: np.ndarray | None = None,
        dark_deg: float | None = None,
    ) -> float | None:
        """
        Estimate current pendulum blade angle in [180..360] using multi-radius
        blade motion consensus (0.68R..0.98R), bright-sector dark-rim fallback,
        and outer-ring bright fallback on cold start.
        """
        if cur_rings is not None and self._rings_bg is not None:
            diff_norm = np.linalg.norm(cur_rings - self._rings_bg, axis=2)  # (4, 91)
            sorted_rings = np.sort(diff_norm, axis=0)
            consensus = sorted_rings[1]  # 2nd smallest out of 4 (requires >=3/4 rings)
            pk = float(np.max(consensus))
            if pk >= 28.0:
                thr = max(24.0, pk * 0.36)
                cand_mr = consensus >= thr
                runs_mr = find_row_runs(cand_mr, gap=2)
                valid_mr = []
                for s_i, e_i in runs_mr:
                    span_deg = int(_ARC_ANGLES_DEG[e_i] - _ARC_ANGLES_DEG[s_i])
                    if span_deg <= 34:
                        sc_mr = float(np.sum(consensus[s_i:e_i + 1]))
                        valid_mr.append((s_i, e_i, sc_mr))
                if valid_mr:
                    if self.pend_deg is not None and len(valid_mr) > 1:
                        pred = self.pend_deg + self.pend_vel_deg
                        best = min(
                            valid_mr,
                            key=lambda tup: abs(0.5 * (_ARC_ANGLES_DEG[tup[0]] + _ARC_ANGLES_DEG[tup[1]]) - pred) - tup[2] * 0.03,
                        )
                    else:
                        best = max(valid_mr, key=lambda tup: tup[2])
                    s_i, e_i, _ = best
                    weights = np.maximum(1.0, consensus[s_i:e_i + 1])
                    return float(np.sum(_ARC_ANGLES_DEG[s_i:e_i + 1] * weights) / np.sum(weights))

        if dark_deg is not None:
            return dark_deg

        if self.arc_min_lum is None:
            return None

        r = cols[:, 0].astype(np.int16)
        g = cols[:, 1].astype(np.int16)
        b = cols[:, 2].astype(np.int16)
        maxc = np.maximum(np.maximum(r, g), b)
        minc = np.minimum(np.minimum(r, g), b)

        is_dark_base = self.arc_min_lum < 72.0
        for s0, s1 in self.sectors:
            is_dark_base = is_dark_base & ((_ARC_ANGLES_DEG < (s0 - 2)) | (_ARC_ANGLES_DEG > (s1 + 2)))
        jump = lum - self.arc_min_lum
        is_white = (maxc >= 205) & (minc >= 165) & ((r - g) < 35)
        cand = is_dark_base & is_white & (jump >= 100.0)

        runs = find_row_runs(cand, gap=1)
        if not runs:
            return None

        valid_runs = []
        for s_i, e_i in runs:
            span_deg = int(_ARC_ANGLES_DEG[e_i] - _ARC_ANGLES_DEG[s_i])
            if span_deg <= 32:
                score = float(np.sum(jump[s_i:e_i + 1]))
                valid_runs.append((s_i, e_i, score))

        if not valid_runs:
            return None

        if self.pend_deg is not None and len(valid_runs) > 1:
            pred = self.pend_deg + self.pend_vel_deg
            best = min(
                valid_runs,
                key=lambda tup: abs(0.5 * (_ARC_ANGLES_DEG[tup[0]] + _ARC_ANGLES_DEG[tup[1]]) - pred) - tup[2] * 0.02,
            )
        else:
            best = max(valid_runs, key=lambda tup: tup[2])

        s_i, e_i, _ = best
        weights = np.maximum(1.0, jump[s_i:e_i + 1])
        return float(np.sum(_ARC_ANGLES_DEG[s_i:e_i + 1] * weights) / np.sum(weights))

    def _eligible_sector_indices(self, now_t: float | None = None) -> list[int]:
        """Return sector indices eligible under current `sector_focus` setting."""
        if not self.sectors:
            return []
        focus = str(self.sector_focus or getattr(config, "LULLABY_SECTOR_FOCUS", "sides")).strip().lower()
        n = len(self.sectors)
        if focus in ("all", "both", "any"):
            return list(range(n))

        def _is_left_side(a, b):
            return a <= 212 and (a + b) * 0.5 < 235.0

        def _is_right_side(a, b):
            return b >= 328 and (a + b) * 0.5 > 305.0

        def _is_wide(a, b):
            return (b - a) > 38

        if focus in ("sides", "edges", "outer", "left_right", "lr"):
            picked = [i for i, (a, b) in enumerate(self.sectors) if _is_left_side(a, b) or _is_right_side(a, b) or _is_wide(a, b)]
        elif focus in ("left", "left_only", "kiri"):
            picked = [i for i, (a, b) in enumerate(self.sectors) if _is_left_side(a, b) or (_is_wide(a, b) and (a + b) * 0.5 < 270.0)]
        elif focus in ("right", "right_only", "kanan"):
            picked = [i for i, (a, b) in enumerate(self.sectors) if _is_right_side(a, b) or (_is_wide(a, b) and (a + b) * 0.5 > 270.0)]
        else:
            # "single": focus on one active sector per catch (pick widest/leftmost cleanly)
            if self.active_sector_idx is not None and 0 <= self.active_sector_idx < n:
                return [self.active_sector_idx]
            best_i = max(range(n), key=lambda i: (self.sectors[i][1] - self.sectors[i][0], -self.sectors[i][0]))
            self.active_sector_idx = best_i
            return [best_i]

        if picked:
            return picked
        # During cold-start (~0.25s), wait for side/wide sectors to settle before falling back to narrow center (270 deg)
        elapsed_settled = (float(now_t) - float(self._settled_t0)) if (now_t is not None and self._settled_t0 is not None) else 0.0
        if self._settled_frames < 8 or (now_t is not None and elapsed_settled < 0.25):
            return []
        return list(range(n))

    def scan(self, frame_rgb: np.ndarray, bar_top: int, track_w: int | None = None, now: float | None = None) -> dict:
        """
        Inspect overhead Metronome arc and predict/trigger sector hits via sinusoidal PLL.
        """
        now_t = time.perf_counter() if now is None else float(now)
        h, w = frame_rgb.shape[:2]
        eff_w = int(track_w) if track_w is not None and track_w > 0 else w
        bx = w * 0.5
        by = float(bar_top) - max(2.0, 4.0 * (eff_w / 762.0))

        # Check if captured region actually covers the Metronome arc above bar_top
        min_arc_clearance = max(48, int(round(eff_w * 0.140)) + 4)
        if bar_top < min_arc_clearance:
            return {
                "lullaby_calibrated": False,
                "lullaby_sectors": [],
                "lullaby_angle": None,
                "lullaby_hit": False,
                "lullaby_flash": False,
                "lullaby_beam": False,
                "lullaby_next_hit_in": None,
                "lullaby_period_s": self._pll_period_s,
                "radius": 0,
            }

        self.frame_count += 1
        # Wait for full minigame fade-in/slide-up animation to settle; keep radius & PLL intact
        # across minor <=16px hotbar shifts so calibration is never wiped mid-catch.
        if self._last_scan_bt is not None and abs(bar_top - self._last_scan_bt) <= 2:
            self.stable_bt_count += 1
        else:
            if (
                self._settled_frames >= 3
                and self._last_scan_bt is not None
                and abs(bar_top - self._last_scan_bt) > 18
            ):
                self.radius = 0
                self.arc_min_lum = None
                self.arc_max_lum = None
                self.arc_med_lum = None
                self._rings_buf = []
                self._ring_maxc_1 = None
                self._dark_min_1 = None
                self._reset_pll()
            if self._settled_frames < 3 or self.radius <= 0:
                self.stable_bt_count = 0
        self._last_scan_bt = bar_top

        if self.stable_bt_count < 2 and (self._settled_frames < 3 or self.radius <= 0):
            return {
                "lullaby_calibrated": False,
                "lullaby_sectors": [],
                "lullaby_angle": None,
                "lullaby_hit": False,
                "lullaby_flash": False,
                "lullaby_beam": False,
                "lullaby_next_hit_in": None,
                "lullaby_period_s": self._pll_period_s,
                "radius": 0,
            }
        self._settled_frames += 1

        if self.radius <= 0:
            self.radius = self._calibrate_radius(frame_rgb, bx, by, w, h)
            if self.radius <= 0:
                return {
                    "lullaby_calibrated": False,
                    "lullaby_sectors": [],
                    "lullaby_angle": None,
                    "lullaby_hit": False,
                    "lullaby_flash": False,
                    "lullaby_beam": False,
                    "lullaby_next_hit_in": None,
                    "lullaby_period_s": self._pll_period_s,
                    "radius": 0,
                }
            if self._settled_t0 is None:
                self._settled_t0 = now_t
        elif self._settled_t0 is None:
            self._settled_t0 = now_t

        xs = np.clip(np.rint(bx + self.radius * _ARC_COS).astype(np.int32), 0, w - 1)
        ys = np.clip(np.rint(by + self.radius * _ARC_SIN).astype(np.int32), 0, h - 1)
        cols = frame_rgb[ys, xs]
        r = cols[:, 0].astype(np.int16)
        g = cols[:, 1].astype(np.int16)
        lum = np.mean(cols.astype(np.float32), axis=1)

        # Sample 4 concentric rings (0.68R..0.98R) for multi-radius blade tracking
        ring_samples = []
        for mult in _BLADE_RING_RATIOS:
            rr = float(self.radius) * mult
            rxs = np.clip(np.rint(bx + rr * _ARC_COS).astype(np.int32), 0, w - 1)
            rys = np.clip(np.rint(by + rr * _ARC_SIN).astype(np.int32), 0, h - 1)
            ring_samples.append(frame_rgb[rys, rxs].astype(np.float32))
        cur_rings = np.stack(ring_samples, axis=0)  # (4, 91, 3)

        frame_changed = (
            self._prev_cols_lum is None
            or float(np.mean(np.abs(lum - self._prev_cols_lum))) >= 0.8
            or (self._last_rings_snap is not None and float(np.mean(np.abs(cur_rings - self._last_rings_snap))) >= 1.5)
        )
        self._prev_cols_lum = lum.copy()
        self._last_rings_snap = cur_rings

        # Red miss-flash detection across upper ring (196..344 deg) AND inner moon disc (r*0.52).
        # Require >=24 ring bins or >=24 inner moon bins so localized ~10-bin orange progress sparks
        # do not false-trigger a red miss flash and starve PLL tracking.
        upper = (_ARC_ANGLES_DEG >= 196) & (_ARC_ANGLES_DEG <= 344)
        r_u = r[upper]
        g_u = g[upper]
        b_u = cols[upper, 2].astype(np.int16)
        rg_diff = r_u - g_u
        red_bins = int(np.sum((rg_diff >= 20) & ((r_u - b_u) >= 18) & (r_u >= 110)))

        r_moon = max(10, int(round(self.radius * 0.52)))
        mx = np.clip(np.rint(bx + r_moon * _ARC_COS[upper]).astype(np.int32), 0, w - 1)
        my = np.clip(np.rint(by + r_moon * _ARC_SIN[upper]).astype(np.int32), 0, h - 1)
        m_cols = frame_rgb[my, mx].astype(np.int16)
        m_red = int(np.sum((m_cols[:, 0] >= 140) & ((m_cols[:, 0] - m_cols[:, 1]) >= 40) & ((m_cols[:, 0] - m_cols[:, 2]) >= 40)))

        # Require crimson confirmation across inner moon disc or wide upper arc so localized
        # orange progress-bar sparks + warm peach wide sectors never false-trigger miss flashes.
        is_flash = (
            (m_red >= 24)
            or (red_bins >= 42)
            or (red_bins >= 30 and m_red >= 12)
            or (float(np.mean(r_u)) >= 105.0 and float(np.mean(rg_diff)) >= 28.0 and m_red >= 16)
        )
        if is_flash:
            self.miss_frames += 1
            return {
                "lullaby_calibrated": bool(self.sectors),
                "lullaby_sectors": list(self.sectors),
                "lullaby_angle": self.pend_deg,
                "lullaby_hit": False,
                "lullaby_flash": True,
                "lullaby_beam": False,
                "lullaby_next_hit_in": None,
                "lullaby_fire_at": None,
                "lullaby_period_s": self._pll_period_s,
                "radius": self.radius,
            }

        # Check Moonlight Ray wide beam (>= 36 deg bright jump across upper black arc)
        is_beam = False
        if self.arc_min_lum is not None:
            beam_cand = upper & (self.arc_min_lum < 72.0) & ((lum - self.arc_min_lum) >= 85.0)
            for b_s, b_e in find_row_runs(beam_cand, gap=2):
                if int(_ARC_ANGLES_DEG[b_e] - _ARC_ANGLES_DEG[b_s]) >= 34:
                    is_beam = True
                    break

        # Update rolling ring baseline & O(1) masked multi-radius static background
        if not is_beam:
            if self._rings_bg is None:
                if frame_changed or len(self._rings_buf) == 0:
                    self._rings_buf.append(cur_rings.copy())
                    if len(self._rings_buf) >= 5:
                        self._rings_bg = np.median(self._rings_buf, axis=0).astype(np.float32)
            # Down-weight fiery orange progress embers (B < 95, R - B >= 65) when learning sector brightness
            b_chan = cols[:, 2].astype(np.int16)
            sector_lum = np.where((b_chan < 95) & ((r - b_chan) >= 65), np.minimum(lum, 25.0), lum)
            if self.arc_min_lum is None:
                self.arc_min_lum = sector_lum.copy()
                self.arc_max_lum = lum.copy()
                self.arc_med_lum = lum.copy()
            elif frame_changed:
                # Recover dark needle dips over bright static sectors quickly when away from black arc (lum stays <=30 on black)
                self.arc_min_lum = np.minimum(self.arc_min_lum + 1.2, sector_lum)
                self.arc_max_lum = np.maximum(self.arc_max_lum - 0.35, lum)
                self.arc_med_lum = 0.90 * self.arc_med_lum + 0.10 * lum
            if self._settled_frames >= 2:
                self.sectors = self._compute_sectors()

        dark_deg = None
        if (not is_flash) and (not is_beam) and self.sectors:
            dark_deg = self._detect_bright_sector_blade(frame_rgb, bx, by, w, h, frame_changed)

        new_deg = self._detect_pendulum_angle(cols, lum, cur_rings=cur_rings, dark_deg=dark_deg)
        if frame_changed and new_deg is not None:
            if self._stuck_deg_val is not None and abs(new_deg - self._stuck_deg_val) < 2.5:
                self._stuck_deg_streak += 1
            else:
                self._stuck_deg_val = new_deg
                self._stuck_deg_streak = 0
            stuck_limit = 6 if (195.0 <= new_deg <= 345.0) else 12
            if self._stuck_deg_streak >= stuck_limit:
                if (not is_beam) and (self._rings_bg is not None):
                    self._rings_bg = 0.60 * self._rings_bg + 0.40 * cur_rings
                new_deg = None
        elif frame_changed:
            self._stuck_deg_streak = 0

        if not is_beam and self._rings_bg is not None and frame_changed:
            # Update background EMA everywhere outside current blade window (zero sort overhead!)
            if new_deg is not None:
                bg_update = np.abs(_ARC_ANGLES_DEG - new_deg) > 22.0
                self._rings_bg[:, bg_update, :] = (
                    0.92 * self._rings_bg[:, bg_update, :] + 0.08 * cur_rings[:, bg_update, :]
                )
            else:
                self._rings_bg = 0.94 * self._rings_bg + 0.06 * cur_rings
        self.prev_pend_deg = self.pend_deg
        if new_deg is not None:
            if self.pend_deg is not None:
                dv = new_deg - self.pend_deg
                # Only update angular velocity when angle actually changes (ignore duplicate 60Hz frames!)
                if abs(dv) >= 0.5 and abs(dv) <= 55.0:
                    self.pend_vel_deg = 0.60 * dv + 0.40 * self.pend_vel_deg
            self.pend_deg = new_deg
            self.dark_track_streak += 1
            self.away_streak = 0
            self._last_dark_t = now_t
            if not is_beam:
                self._last_clean_t = now_t
                if frame_changed:
                    self._record_pll_sample(now_t, new_deg)
        else:
            self.dark_track_streak = 0
            if frame_changed:
                self.away_streak += 1

        # Re-arm sectors after pendulum exits clearly into the black arc
        if new_deg is not None:
            for s_idx, sec in enumerate(self.sectors):
                rearm_pad = 6.0 if (sec[1] - sec[0]) <= 34 else 12.0
                if not self._angle_in_sector(new_deg, sec, pad=rearm_pad):
                    self.sector_armed[s_idx] = True

        lullaby_hit = False
        next_hit_in = None
        eligible = self._eligible_sector_indices(now_t=now_t)
        if eligible and (self._settled_frames >= 3):
            hit_idx = None
            has_narrow = any((self.sectors[i][1] - self.sectors[i][0]) <= 34 for i in eligible)

            # Primary path: Predictive Sinusoidal PLL scheduling & firing
            if self._pll_omega is not None and self._pll_period_s is not None:
                lead_s = max(0.0, min(0.060, float(getattr(config, "LULLABY_LEAD_S", 0.032))))
                phi_now = self._predict_phi(now_t)
                two_pi = 2.0 * float(np.pi)
                best_cand = None  # (t_fire, t_target, s_idx)

                if phi_now is not None and (now_t - self._last_clean_t) <= 0.42:
                    for s_idx in eligible:
                        if not self.sector_armed.get(s_idx, False):
                            continue
                        role = self._sector_role(self.sectors[s_idx])
                        last_t = self._pll_consumed_roles.get(role) or self._pll_consumed_targets.get(s_idx)
                        for phi_t in self._sector_target_phases(self.sectors[s_idx]):
                            dphi = ((phi_t - (phi_now % two_pi) + 0.18) % two_pi) - 0.18
                            t_target = now_t + (dphi / self._pll_omega)
                            if last_t is not None and abs(t_target - last_t) < 0.32 * self._pll_period_s:
                                continue
                            if abs(t_target - self._last_hit_t) < 0.22 * self._pll_period_s:
                                continue
                            t_fire = t_target - lead_s
                            if best_cand is None or t_fire < best_cand[0]:
                                best_cand = (t_fire, t_target, s_idx)

                if best_cand is not None:
                    t_fire, t_target, s_idx = best_cand
                    approach_win = min(0.28, 0.38 * self._pll_period_s)
                    if (t_target - now_t) <= approach_win:
                        # Update or arm scheduled trigger if not yet consumed
                        self._pll_scheduled_fire_t = t_fire
                        self._pll_scheduled_target_t = t_target
                        self._pll_scheduled_sector = s_idx
                    next_hit_in = max(0.0, t_fire - now_t)

                # Check if an armed PLL shot has reached t_fire
                if (
                    self._pll_scheduled_fire_t is not None
                    and self._pll_scheduled_sector in eligible
                    and self.sector_armed.get(self._pll_scheduled_sector, False)
                    and now_t >= self._pll_scheduled_fire_t
                ):
                    in_window = now_t <= (self._pll_scheduled_target_t + 0.024)
                    fresh_sight = (not is_beam) and ((now_t - self._last_clean_t) <= 0.22)
                    if in_window and fresh_sight:
                        hit_idx = self._pll_scheduled_sector
                        self._pll_consumed_targets[hit_idx] = self._pll_scheduled_target_t
                        if 0 <= hit_idx < len(self.sectors):
                            self._pll_consumed_roles[self._sector_role(self.sectors[hit_idx])] = self._pll_scheduled_target_t
                        self._last_hit_t = float(self._pll_scheduled_target_t)
                    self._pll_scheduled_fire_t = None
                    self._pll_scheduled_target_t = None
                    self._pll_scheduled_sector = None

            # Fallback before initial PLL lock ONLY on wide sectors (150-420ms dwell window)
            if hit_idx is None and (self._pll_omega is None) and (not has_narrow):
                if new_deg is not None:
                    for s_idx in eligible:
                        sec = self.sectors[s_idx]
                        if (sec[1] - sec[0]) > 34 and self.sector_armed.get(s_idx, False):
                            lo_safe = sec[0] - 1.0 if sec[0] <= 185 else sec[0] + (16.0 if self.pend_vel_deg >= -1.0 else 28.0)
                            hi_safe = sec[1] + 1.0 if sec[1] >= 355 else sec[1] - (16.0 if self.pend_vel_deg <= 1.0 else 28.0)
                            if lo_safe <= new_deg <= hi_safe:
                                hit_idx = s_idx
                                break
                elif self.prev_pend_deg is not None and not is_beam:
                    for s_idx in eligible:
                        sec = self.sectors[s_idx]
                        if (sec[1] - sec[0]) <= 34 or not self.sector_armed.get(s_idx, False):
                            continue
                        if self.prev_pend_deg < sec[0]:
                            dist = sec[0] - self.prev_pend_deg
                            moving_toward = self.pend_vel_deg >= 1.5
                            crossed = (self.prev_pend_deg + self.pend_vel_deg) >= (sec[0] - 1.5)
                        elif self.prev_pend_deg > sec[1]:
                            dist = self.prev_pend_deg - sec[1]
                            moving_toward = self.pend_vel_deg <= -1.5
                            crossed = (self.prev_pend_deg + self.pend_vel_deg) <= (sec[1] + 1.5)
                        else:
                            dist, moving_toward, crossed = 0.0, True, True
                        if moving_toward and dist <= 8.5 and crossed:
                            hit_idx = s_idx
                            break

            if hit_idx is not None and (self.frame_count - self.last_hit_frame) >= 3:
                self.sector_armed[hit_idx] = False
                self.last_hit_sector = hit_idx
                self.last_hit_frame = self.frame_count
                self.hit_count += 1
                lullaby_hit = True
                next_hit_in = 0.0

        fire_at_out = None
        fire_consume = None
        if (
            self._pll_scheduled_fire_t is not None
            and self._pll_scheduled_sector in eligible
            and self.sector_armed.get(self._pll_scheduled_sector, False)
            and (not is_beam)
        ):
            fire_at_out = self._pll_scheduled_fire_t
            s_cap = int(self._pll_scheduled_sector)
            t_cap = float(self._pll_scheduled_target_t)
            fire_consume = lambda s=s_cap, tt=t_cap: self.mark_hit_consumed(s, tt)

        return {
            "lullaby_calibrated": bool(self.sectors),
            "lullaby_sectors": list(self.sectors),
            "lullaby_angle": self.pend_deg,
            "lullaby_hit": lullaby_hit,
            "lullaby_flash": False,
            "lullaby_beam": is_beam,
            "lullaby_next_hit_in": next_hit_in,
            "lullaby_fire_at": fire_at_out,
            "lullaby_consume_cb": fire_consume,
            "lullaby_period_s": self._pll_period_s,
            "radius": self.radius,
        }


def _detect_lullaby_bar(frame_rgb: np.ndarray, scanner: LullabyScanner | None = None):
    """Locate Lullaby bar `[bar_top..bar_bottom, bar_left..bar_right]` cleanly, rejecting snow."""
    h, w = frame_rgb.shape[:2]
    bar_mask, chroma_mask, warm_mask = _lullaby_bar_mask(frame_rgb)
    config_bar_h = getattr(config, "BAR_HEIGHT", 28)

    y_lo = int(h * 0.48) if h > 140 else 0
    win_h = max(10, min(28, config_bar_h))
    if (h - y_lo) < win_h:
        y_lo = max(0, h - win_h)

    row_c = np.sum(chroma_mask, axis=1)
    row_w = np.sum(warm_mask, axis=1)
    min_chroma_row = max(35, int(round(w * 0.06)))
    min_warm_row = max(14, int(round(w * 0.025)))
    best_y, best_sc = -1, -1
    for y in range(y_lo, h - win_h + 1):
        c_sum = int(np.sum(row_c[y:y + win_h]))
        w_sum = int(np.sum(row_w[y:y + win_h]))
        if c_sum >= win_h * min_chroma_row and w_sum >= win_h * min_warm_row and c_sum > best_sc:
            best_sc = c_sum
            best_y = y

    if best_y < 0:
        # Active catch fallback: if fish exited bar over cool/blue water or red flash, recover translucent dimmed bar
        # strictly framed by the track's bright top/bottom border lines so idle backgrounds never trigger.
        if scanner is None or scanner.last_bar_l is None or scanner.last_bar_top is None:
            return False, -1, -1, -1, -1, -1
        lt = max(y_lo, int(scanner.last_bar_top) - 10)
        lb = min(h - 1, int(scanner.last_bar_bottom or (scanner.last_bar_top + win_h)) + 10)
        if (lb - lt) < max(10, win_h // 2):
            return False, -1, -1, -1, -1, -1
        r_f = frame_rgb[:, :, 0].astype(np.int16)
        g_f = frame_rgb[:, :, 1].astype(np.int16)
        b_f = frame_rgb[:, :, 2].astype(np.int16)
        is_white = (r_f >= 195) & (g_f >= 195) & (b_f >= 195) & ((np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)) <= 45)
        top_b = max(0, lt - 4)
        bot_b = min(h, lb + 5)
        has_top_border = float(np.max(np.mean(is_white[top_b:lt + 4], axis=1))) >= 0.42 if (lt + 4) > top_b else False
        has_bot_border = float(np.max(np.mean(is_white[max(0, lb - 3):bot_b], axis=1))) >= 0.42 if bot_b > max(0, lb - 3) else False
        if not (has_top_border or has_bot_border):
            return False, -1, -1, -1, -1, -1

        dim_mask = bar_mask | _lullaby_dimmed_track_mask(frame_rgb)
        row_d = np.sum(dim_mask, axis=1)
        best_dy, best_dc = -1, -1
        for y in range(lt, max(lt + 1, lb - win_h + 2)):
            if y + win_h > h:
                break
            d_sum = int(np.sum(row_d[y:y + win_h]))
            if d_sum >= win_h * max(32, int(round(w * 0.055))) and d_sum > best_dc:
                best_dc = d_sum
                best_dy = y
        if best_dy < 0:
            return False, -1, -1, -1, -1, -1
        band_dim = dim_mask[best_dy:min(h, best_dy + win_h)]
        col_dim = np.mean(band_dim, axis=0) >= 0.45
        idx_d = np.where(col_dim)[0]
        if idx_d.size == 0:
            return False, -1, -1, -1, -1, -1
        gap_d = max(30, int(round(w * 0.05)))
        runs_d = []
        s_d = p_d = int(idx_d[0])
        for xd in idx_d[1:]:
            xd = int(xd)
            if xd <= p_d + gap_d:
                p_d = xd
            else:
                runs_d.append((s_d, p_d))
                s_d = p_d = xd
        runs_d.append((s_d, p_d))
        min_bw = max(85, int(round(w * 0.11)))
        max_bw = int(round(w * 0.94))
        runs_d = [rt for rt in runs_d if min_bw <= (rt[1] - rt[0] + 1) <= max_bw]
        if not runs_d:
            return False, -1, -1, -1, -1, -1
        med_wd = int(round(float(np.median(scanner.bar_widths)))) if scanner.bar_widths else (scanner.last_bar_r - scanner.last_bar_l + 1)
        bl_d, br_d = min(runs_d, key=lambda ab: abs(ab[0] - scanner.last_bar_l) + abs((ab[1] - ab[0] + 1) - med_wd))
        raw_wd = br_d - bl_d + 1
        if float(np.mean(col_dim[bl_d:br_d + 1])) < 0.55:
            return False, -1, -1, -1, -1, -1
        # Do not accept full-width bright snowwash across the entire strip unless bar actually spans that width
        if raw_wd > max(int(round(w * 0.88)), int(round(med_wd * 1.45))):
            return False, -1, -1, -1, -1, -1
        if med_wd >= min_bw and raw_wd < med_wd * 0.72 and raw_wd >= max(24, int(med_wd * 0.25)):
            cx_d = (bl_d + br_d) // 2
            bl_d = max(0, cx_d - med_wd // 2)
            br_d = min(w - 1, bl_d + med_wd - 1)
        return True, bl_d, br_d, (bl_d + br_d) // 2, best_dy, min(h - 1, best_dy + win_h - 1)

    med_c = float(np.median(row_c[best_y:best_y + win_h]))
    thr = max(float(min_chroma_row), med_c * 0.55)
    bt = best_y
    bb = best_y + win_h - 1
    max_expand_bot = min(h - 1, best_y + win_h + max(14, win_h // 2))
    while bt > y_lo and row_c[bt - 1] >= thr:
        bt -= 1
    while bb < max_expand_bot and row_c[bb + 1] >= thr:
        bb += 1

    band_c = chroma_mask[bt:bb + 1]
    band_w = warm_mask[bt:bb + 1]
    band_bm = bar_mask[bt:bb + 1]
    col_c = np.mean(band_c, axis=0) >= 0.25
    col_w = np.mean(band_w, axis=0) >= 0.25
    col_bm = np.mean(band_bm, axis=0) >= 0.45
    idx = np.where(col_bm)[0]
    if idx.size == 0:
        return False, -1, -1, -1, -1, -1

    gap = max(30, int(round(w * 0.05)))
    runs = []
    s = p = int(idx[0])
    for x in idx[1:]:
        x = int(x)
        if x <= p + gap:
            p = x
        else:
            runs.append((s, p))
            s = p = x
    runs.append((s, p))

    min_bar_w = max(85, int(round(w * 0.11)))
    max_bar_w = int(round(w * 0.94))
    runs = [r_tup for r_tup in runs if min_bar_w <= (r_tup[1] - r_tup[0] + 1) <= max_bar_w]
    if not runs:
        return False, -1, -1, -1, -1, -1

    med_w = 0
    if scanner is not None and scanner.bar_widths:
        med_w = int(round(float(np.median(scanner.bar_widths))))

    def _run_score(ab):
        a, b_x = ab
        rw = b_x - a + 1
        c_cnt = float(np.sum(col_c[a:b_x + 1]))
        w_cnt = float(np.sum(col_w[a:b_x + 1]))
        sc = c_cnt + w_cnt * 0.5 + rw * 0.25
        if scanner is not None and scanner.last_bar_l is not None and med_w >= min_bar_w:
            sc -= abs(a - scanner.last_bar_l) * 0.25 + abs(rw - med_w) * 0.35
        return sc

    best_run = max(runs, key=_run_score)
    bl, br = best_run
    raw_w = br - bl + 1

    # Reject cool blue snowbanks & fragmented text: Lullaby bar MUST have warm peach/olive + solid density
    # (allow slightly lower density during active catch when fish + center star + Moonlight beam overlap bar)
    interior_density = float(np.mean(col_bm[bl:br + 1]))
    warm_cols = int(np.sum(col_w[bl:br + 1]))
    is_tracked = scanner is not None and scanner.last_bar_l is not None and abs(bl - scanner.last_bar_l) <= max(90, int(w * 0.14))
    min_dens = 0.52 if is_tracked else 0.70
    if (
        interior_density < min_dens
        or int(np.sum(col_c[bl:br + 1])) < max(30, int(round(raw_w * 0.15)))
        or warm_cols < max(16, int(round(raw_w * 0.15)))
    ):
        return False, -1, -1, -1, -1, -1

    # Refine vertical top/bottom tightly over the solid bar interior [bl..br]
    bar_slice = bar_mask[:, bl:br + 1]
    row_cov = np.mean(bar_slice, axis=1)
    while bt < bb and row_cov[bt] < 0.65:
        bt += 1
    while bb > bt and row_cov[bb] < 0.65:
        bb -= 1
    bar_h_px = bb - bt + 1
    max_bar_h = max(48, int(round(win_h * 1.75)))
    if bar_h_px < max(14, win_h // 2) or bar_h_px > max_bar_h:
        return False, -1, -1, -1, -1, -1

    # Occlusion guard: if width temporarily halved by overlay glow, keep known bar width
    if (
        scanner is not None
        and med_w >= min_bar_w
        and raw_w < med_w * 0.72
        and raw_w >= max(24, int(med_w * 0.25))
    ):
        cx = (bl + br) // 2
        bl = max(0, cx - med_w // 2)
        br = min(w - 1, bl + med_w - 1)
    elif scanner is not None and not (
        len(scanner.bar_widths) >= 4 and med_w >= min_bar_w and raw_w > med_w * 1.25
    ):
        scanner.bar_widths.append(raw_w)
        if len(scanner.bar_widths) > 10:
            scanner.bar_widths.pop(0)

    bc = (bl + br) // 2
    return True, bl, br, bc, bt, bb


def _detect_lullaby_fish(
    frame_rgb: np.ndarray,
    w: int,
    bar_left: int,
    bar_right: int,
    bar_top: int,
    bar_bottom: int,
    last_fish_x: int = -1,
):
    """
    Detect Lullaby's tall dark vertical fish line (`>= 72%` of interior rows + protrusion),
    ignoring the shorter/hollow center star emblem (`~50%` height around `bar_center`).
    """
    h = frame_rgb.shape[0]
    bar_center = (bar_left + bar_right) // 2
    pad_y = max(2, int(round((bar_bottom - bar_top + 1) * 0.12)))
    y0 = max(0, bar_top - pad_y)
    y1 = min(h, bar_bottom + pad_y + 1)
    band = frame_rgb[y0:y1]
    if band.shape[0] < 8:
        return False, -1

    is_dark = (band[:, :, 0] < 80) & (band[:, :, 1] < 80) & (band[:, :, 2] < 88)
    inner_s = max(0, bar_top + 1 - y0)
    inner_e = min(band.shape[0], bar_bottom - y0)
    inner_h = max(4, inner_e - inner_s)
    inner_cnt = np.sum(is_dark[inner_s:inner_e], axis=0)
    total_cnt = np.sum(is_dark, axis=0)

    # Top/bottom protrusion check rejects the center star emblem (~21px hollow center)
    top_edge = np.sum(is_dark[:max(2, inner_s + 2)], axis=0)
    bot_edge = np.sum(is_dark[max(inner_e - 2, 0):], axis=0)
    protrudes = (top_edge >= 1) | (bot_edge >= 1)

    in_bar_mask = np.zeros(w, dtype=bool)
    in_bar_mask[max(0, bar_left):min(w, bar_right + 1)] = True

    star_half_w = max(14, int(round(w * 0.030)))
    near_center = np.abs(np.arange(w) - bar_center) <= star_half_w

    # Inside bar: tall dark column across >= 70% of bar height (or >= 78% + protrusion near star)
    inside_cand = in_bar_mask & (
        ((~near_center) & (inner_cnt >= max(4, int(round(inner_h * 0.70)))))
        | (near_center & (inner_cnt >= max(5, int(round(inner_h * 0.78)))) & protrudes)
    )
    # Outside bar (over dark track): must protrude cleanly past top/bottom border OR match near edge
    outside_cand = (~in_bar_mask) & (
        total_cnt >= max(6, int(round(inner_h * 0.92)))
    ) & (top_edge >= 2) & (bot_edge >= 2)

    fish_cols = inside_cand | outside_cand
    xs = np.where(fish_cols)[0]
    if xs.size == 0:
        return False, -1

    # Merge tiny 1-2px gaps into needle runs
    runs = []
    s = p = int(xs[0])
    for x in xs[1:]:
        x = int(x)
        if x <= p + 2:
            p = x
        else:
            runs.append((s, p))
            s = p = x
    runs.append((s, p))

    max_needle_w = max(16, int(round(w * 0.025)))
    narrow_runs = [r_tup for r_tup in runs if 2 <= (r_tup[1] - r_tup[0] + 1) <= max_needle_w]
    if not narrow_runs:
        return False, -1

    def _fish_score(ab):
        a, b_x = ab
        cx = (a + b_x) // 2
        sc = float(np.max(total_cnt[a:b_x + 1])) * 10.0 + float(np.sum(total_cnt[a:b_x + 1])) * 0.5
        if in_bar_mask[cx]:
            sc += 40.0
        if last_fish_x >= 0:
            sc -= abs(cx - last_fish_x) * 0.25
        return sc

    best_l, best_r = max(narrow_runs, key=_fish_score)
    return True, (best_l + best_r) // 2


def detect_lullaby(frame_rgb: np.ndarray, scanner: LullabyScanner | None = None, now: float | None = None) -> dict:
    """
    Detect Lullaby catching bar, tall dark fish needle, and Metronome hit-sector crossings.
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
            "frame_width": 0,
            "lullaby_hit": False,
            "lullaby_sectors": [],
            "lullaby_angle": None,
            "lullaby_calibrated": False,
            "special_rod": "Lullaby",
        }

    if scanner is None:
        scanner = LullabyScanner()

    h, w = frame_rgb.shape[:2]
    bar_found, bl, br, bc, bt, bb = _detect_lullaby_bar(frame_rgb, scanner=scanner)

    if bar_found:
        scanner.last_bar_l = bl
        scanner.last_bar_r = br
        scanner.last_bar_top = bt
        scanner.last_bar_bottom = bb
        scanner.bar_age = 0
    else:
        scanner.bar_age += 1
        if scanner.last_bar_l is not None and scanner.bar_age <= 16:
            bl, br = scanner.last_bar_l, scanner.last_bar_r
            bc = (bl + br) // 2
            bt = scanner.last_bar_top if scanner.last_bar_top is not None else max(0, h - 36)
            bb = scanner.last_bar_bottom if scanner.last_bar_bottom is not None else h - 4
            bar_found = True
        else:
            scanner.last_bar_l = None
            scanner.last_bar_r = None
            scanner.last_bar_top = None
            scanner.last_bar_bottom = None
            scanner.bar_age = 0
            scanner.stable_bt_count = 0
            scanner._settled_frames = 0
            scanner._ring_maxc_1 = None
            scanner._dark_min_1 = None
            scanner.last_fish_x = -1
            scanner.fish_age = 0

    fish_found, fish_x = False, -1
    metro = {
        "lullaby_calibrated": bool(scanner.sectors),
        "lullaby_sectors": list(scanner.sectors),
        "lullaby_angle": scanner.pend_deg,
        "lullaby_hit": False,
        "lullaby_flash": False,
        "lullaby_beam": False,
        "lullaby_next_hit_in": None,
        "lullaby_period_s": getattr(scanner, "_pll_period_s", None),
        "radius": scanner.radius,
    }

    if bar_found:
        max_jump = max(120, int(round(w * 0.16)))
        raw_ff, raw_fx = _detect_lullaby_fish(
            frame_rgb, w, bl, br, bt, bb, last_fish_x=scanner.last_fish_x
        )
        if raw_ff and scanner.last_fish_x >= 0 and abs(raw_fx - scanner.last_fish_x) > max_jump and scanner.fish_age < 5:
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

        metro = scanner.scan(frame_rgb, bt, track_w=w, now=now)

    return {
        "active": bool(bar_found),
        "bar_found": bool(bar_found),
        "bar_center": int(bc),
        "bar_left": int(bl),
        "bar_right": int(br),
        "fish_found": bool(fish_found),
        "fish_x": int(fish_x),
        "target_x": int(fish_x),
        "frame_width": int(w),
        "special_rod": "Lullaby",
        **metro,
    }

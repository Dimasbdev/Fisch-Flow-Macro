"""Progress bar reader and inversion state tracker for Dreambreaker."""

import numpy as np
from fischflow.core import config


def read_dreambreaker_progress(frame_rgb, bar_offset_y=None, window_height=None):
    """
    Read catch progress (0.0 .. 1.0) from the standard white-on-dark progress bar
    located below the fishing bar track inside `MONITOR_BAR_DREAMBREAKER`.

    Returns float in [0.0, 1.0], or -1.0 when the progress bar cannot be reliably read.
    """
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or len(frame_rgb.shape) < 3:
        return -1.0

    h, w, _ = frame_rgb.shape
    if w < 40 or h < 20:
        return -1.0

    win_h = int(window_height if window_height is not None else getattr(config, "SCREEN_HEIGHT", 1080))
    offset_y = int(bar_offset_y if bar_offset_y is not None else getattr(config, "BAR_TOP_EXTRA", 18))
    scale = max(0.35, win_h / 1080.0)

    fish_bar_top = int(round(win_h / 1.1871))
    prog_center_y = int(round(win_h * 0.9092))
    target_row = offset_y + (prog_center_y - fish_bar_top)

    half_band = max(2, int(round(3 * scale)))
    r0 = target_row - half_band
    r1 = target_row + half_band + 1
    if r0 < 0 or r1 > h:
        return -1.0

    # Progress bar spans ~22.6% .. 77.2% of BAR_WIDTH horizontally (54.6% centered)
    x0 = max(0, int(round(w * 0.226)))
    x1 = min(w, int(round(w * 0.772)))
    band = frame_rgb[r0:r1, x0:x1]
    span = band.shape[1]
    if band.size == 0 or span < 20:
        return -1.0

    r_ch = band[:, :, 0].astype(np.int16)
    g_ch = band[:, :, 1].astype(np.int16)
    b_ch = band[:, :, 2].astype(np.int16)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)

    neutral_white = (r_ch >= 170) & (g_ch >= 170) & (b_ch >= 170) & ((cmax - cmin) <= 35)
    dark_unfilled = cmax <= 95

    col_valid = np.mean(neutral_white | dark_unfilled, axis=0) >= 0.45
    if float(np.mean(col_valid)) < 0.60:
        return -1.0

    col_white = np.mean(neutral_white, axis=0) >= 0.45
    xs = np.where(col_white)[0]
    if len(xs) == 0:
        return 0.0

    start_tol = max(14, int(round(span * 0.05)))
    if int(xs[0]) > start_tol:
        return 0.0

    # Bridge diagonal sheen / particle sweeps cutting briefly across the white fill
    gap_tol = max(20, int(round(span * 0.07)))
    right = int(xs[0])
    for x in xs[1:]:
        xi = int(x)
        if xi - right <= gap_tol:
            right = xi
        else:
            break

    return min(1.0, (right + 1) / float(span))


class DreambreakerTracker:
    """
    Tracks Dreambreaker minigame progress and inverted-control state.

    Suppresses the brief 1-2 frame ~100% spawn flash at minigame start while allowing
    true high progress (up to 100%) to remain inverted cleanly until the catch finishes.
    """

    def __init__(self, invert_threshold=None):
        self._override_threshold = invert_threshold
        self.reset()

    def reset(self):
        self.flash_cleared = False
        self.high_streak = 0
        self.miss_streak = 0
        self.last_progress = -1.0
        self.inverted = False

    def _threshold(self) -> float:
        if self._override_threshold is not None:
            return float(self._override_threshold)
        return float(getattr(config, "DREAMBREAKER_INVERT_PROGRESS", 0.40))

    def update(self, frame_rgb, bar_found=True, bar_offset_y=None, window_height=None):
        if not bar_found:
            self.miss_streak += 1
            if self.miss_streak > 10:
                self.reset()
            return self.last_progress, self.inverted

        self.miss_streak = 0
        prog = read_dreambreaker_progress(
            frame_rgb,
            bar_offset_y=bar_offset_y,
            window_height=window_height,
        )
        thresh = self._threshold()

        if prog >= 0.0:
            self.last_progress = prog
            if not self.flash_cleared:
                # Spawn animation sweeps ~100% -> ~10% on startup; unlock once settled < thresh
                # (or after 15 sustained frames >= thresh if starting mid-minigame)
                if prog < thresh:
                    self.flash_cleared = True
                    self.high_streak = 0
                elif prog >= thresh:
                    self.high_streak += 1
                    if self.high_streak >= 15:
                        self.flash_cleared = True
            if self.flash_cleared:
                self.inverted = prog >= thresh

        return self.last_progress, self.inverted

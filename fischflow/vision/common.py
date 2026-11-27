"""Shared color-masking and 1D run-detection helpers for FischFlow vision."""

import re
import cv2
import numpy as np

def parse_color_list(color_str):
    """
    Mengonversi string daftar warna heksadesimal ke list tuple (R, G, B).
    Mendukung format AHK seperti '0x9E0406, 0x37080C' atau '#9E0406; #37080C',
    serta format tuple (R, G, B), integer 0x..., atau list of tuples.
    """
    if not color_str:
        return []
    if isinstance(color_str, (list, tuple)):
        if len(color_str) == 3 and all(isinstance(x, (int, float, np.integer)) for x in color_str):
            return [(int(color_str[0]), int(color_str[1]), int(color_str[2]))]
        result = []
        for item in color_str:
            if isinstance(item, (list, tuple)) and len(item) == 3 and all(isinstance(x, (int, float, np.integer)) for x in item):
                result.append((int(item[0]), int(item[1]), int(item[2])))
            elif isinstance(item, str):
                result.extend(parse_color_list(item))
            elif isinstance(item, (int, np.integer)):
                r = (int(item) >> 16) & 0xFF
                g = (int(item) >> 8) & 0xFF
                b = int(item) & 0xFF
                result.append((r, g, b))
        return result
    if isinstance(color_str, (int, np.integer)):
        r = (int(color_str) >> 16) & 0xFF
        g = (int(color_str) >> 8) & 0xFF
        b = int(color_str) & 0xFF
        return [(r, g, b)]

    colors = []
    tokens = re.split(r'[,;|\s]+', str(color_str).strip())
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token.lower().startswith("0x"):
            hex_str = token[2:]
        elif token.startswith("#"):
            hex_str = token[1:]
        else:
            hex_str = token
        try:
            val = int(hex_str, 16)
            r = (val >> 16) & 0xFF
            g = (val >> 8) & 0xFF
            b = val & 0xFF
            colors.append((r, g, b))
        except ValueError:
            continue
    return colors


def rod_cap(bar_rgb, track_rgbs, tol):
    """
    Adaptasi RodCap() dari FischFlow:
    Membatasi toleransi warna bar agar tidak tumpang tindih dengan warna track.
    """
    t = tol
    if not track_rgbs:
        return t
    for trk in track_rgbs:
        d = max(abs(bar_rgb[0] - trk[0]), abs(bar_rgb[1] - trk[1]), abs(bar_rgb[2] - trk[2]))
        c = -1 if d == 0 else (d - 1) // 2
        if c < t:
            t = c
    return max(0, t)


def find_row_runs(mask, gap=0):
    """
    Mencari segmen horizontal berurutan (runs) dari nilai True dalam array 1D boolean,
    menggabungkan segmen jika jarak False di antaranya <= gap.
    Sesuai dengan fungsi TryRowRuns() / PcFind() pada FischFlow.
    """
    runs = []
    n = len(mask)
    x = 0
    s0 = -1
    e0 = -1
    while x < n:
        while x < n and not mask[x]:
            x += 1
        if x >= n:
            break
        s = x
        while x < n and mask[x]:
            x += 1
        e = x - 1
        if s0 >= 0 and (s - e0 - 1) <= gap:
            e0 = e
        else:
            if s0 >= 0:
                runs.append((s0, e0))
            s0 = s
            e0 = e
        x = e + 1
    if s0 >= 0:
        runs.append((s0, e0))
    return runs


def merge_runs(runs, gap=0):
    """
    Menggabungkan segmen (runs) yang saling tumpang tindih atau berdekatan
    dengan selisih jarak non-matching <= gap.
    Sesuai fungsi TryRunsMerge() di FischFlow.
    """
    if not runs:
        return []
    sorted_runs = sorted(runs, key=lambda r: r[0])
    merged = [list(sorted_runs[0])]
    for s, e in sorted_runs[1:]:
        last_s, last_e = merged[-1]
        if s - last_e - 1 <= gap:
            if e > last_e:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(m[0], m[1]) for m in merged]


def _select_best_fish_run(col_mask, frame_width, last_fish_x=-1, min_col_h=2, gap=2, max_run_w=None):
    """
    Memilih run kolom ikan terbaik berdasarkan massa piksel vertikal dan kontinuitas
    terhadap last_fish_x, menghindari bug np.median() yang tertarik ke noise/phantom jauh.
    Mengembalikan koordinat X (int) atau -1 jika tidak ditemukan.
    """
    if col_mask is None or len(col_mask) == 0:
        return -1

    runs = find_row_runs(col_mask >= min_col_h, gap=gap)
    if not runs and min_col_h <= 4 and min_col_h > 2:
        runs = find_row_runs(col_mask >= 2, gap=gap)
    if not runs:
        return -1

    max_w = max_run_w if max_run_w is not None else max(24, int(round(frame_width * 0.035)))
    valid_runs = [r for r in runs if 1 <= (r[1] - r[0] + 1) <= max_w]
    if not valid_runs:
        return -1

    masses = [int(np.sum(col_mask[r[0]:r[1] + 1])) for r in valid_runs]
    max_mass = max(masses) if masses else 0
    min_mass = max(2, int(max_mass * 0.25))
    candidates = [r for r, m in zip(valid_runs, masses) if m >= min_mass]
    if not candidates:
        candidates = valid_runs

    if last_fish_x is not None and last_fish_x >= 0:
        jump_gate = max(120, int(frame_width * 0.22))
        nearby = [r for r in candidates if abs(((r[0] + r[1]) / 2.0) - last_fish_x) <= jump_gate]
        if nearby:
            best = min(nearby, key=lambda r: abs(((r[0] + r[1]) / 2.0) - last_fish_x))
        else:
            # Hanya izinkan lompatan jauh jika kandidat memiliki dukungan vertikal kuat
            strong = [
                r for r in candidates
                if int(np.max(col_mask[r[0]:r[1] + 1])) >= max(min_col_h, 6)
                and int(np.sum(col_mask[r[0]:r[1] + 1])) >= max(10, min_col_h * 2)
            ]
            if not strong:
                return -1
            best = min(strong, key=lambda r: abs(((r[0] + r[1]) / 2.0) - last_fish_x) - 0.15 * int(np.max(col_mask[r[0]:r[1] + 1])))
    else:
        center_x = frame_width / 2.0
        best = max(
            candidates,
            key=lambda r: (
                int(np.max(col_mask[r[0]:r[1] + 1])) * 4 + int(np.sum(col_mask[r[0]:r[1] + 1])),
                -abs(((r[0] + r[1]) / 2.0) - center_x)
            )
        )

    return int(round((best[0] + best[1]) / 2.0))


def _neutral_white_mask(frame_rgb, mask_bar, max_chroma=22):
    """Filter akromatik cepat berbasis OpenCV SIMD (~0.38ms vs ~7.5ms np.ptp)."""
    c0, c1, c2 = frame_rgb[:, :, 0], frame_rgb[:, :, 1], frame_rgb[:, :, 2]
    chroma = cv2.subtract(cv2.max(cv2.max(c0, c1), c2), cv2.min(cv2.min(c0, c1), c2))
    return cv2.bitwise_and(mask_bar, cv2.compare(chroma, max_chroma, cv2.CMP_LE))



def create_multi_color_mask(img_rgb, colors, tolerance):
    """
    Membuat binary mask untuk daftar warna RGB dengan toleransi per channel (Chebyshev distance).
    Sesuai ColorHitPx() di FischFlow: Abs(R1-R2) <= tol and Abs(G1-G2) <= tol and Abs(B1-B2) <= tol.
    """
    if img_rgb is None or not hasattr(img_rgb, 'shape') or img_rgb.size == 0 or len(img_rgb.shape) < 2:
        h = img_rgb.shape[0] if (img_rgb is not None and hasattr(img_rgb, 'shape') and len(img_rgb.shape) >= 2) else 0
        w = img_rgb.shape[1] if (img_rgb is not None and hasattr(img_rgb, 'shape') and len(img_rgb.shape) >= 2) else 0
        return np.zeros((h, w), dtype=np.uint8)

    h, w = img_rgb.shape[:2]
    colors_parsed = parse_color_list(colors) if not isinstance(colors, list) or not all(isinstance(c, tuple) and len(c) == 3 for c in colors) else colors
    if not colors_parsed:
        return np.zeros((h, w), dtype=np.uint8)

    combined_mask = None
    tol = int(tolerance)
    for col in colors_parsed:
        c = np.array(col, dtype=np.int16)
        lower = np.clip(c - tol, 0, 255).astype(np.uint8)
        upper = np.clip(c + tol, 0, 255).astype(np.uint8)
        mask = cv2.inRange(img_rgb, lower, upper)
        if combined_mask is None:
            combined_mask = mask
        else:
            combined_mask = cv2.bitwise_or(combined_mask, mask)
    return combined_mask if combined_mask is not None else np.zeros((h, w), dtype=np.uint8)


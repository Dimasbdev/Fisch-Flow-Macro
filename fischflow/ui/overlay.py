"""
FischFlow Overlay Module — Minimalist On-Screen HUD & Precision Bar Overlay.
Transparent, click-through PyQt5 overlays designed for Linux (X11) and Windows:
1. MiniHudOverlay: Compact 2-line floating glass pill showing FischFlow status,
   active rod profile, runtime stopwatch, and catch telemetry.
2. BarOverlay: Minimalist click-through tracking strip rendered strictly below
   the computer-vision capture band so MSS captures remain completely uncontaminated.
3. ScreenOverlayManager: Unified coordinator for HUD & BarOverlay visibility/state.
"""

import time
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, QTimer, QRectF, QPointF, QObject
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QFont, QPolygonF, QLinearGradient

from fischflow.core import config
from fischflow.core.controller import format_fairy_key
from fischflow.platform import apply_overlay_platform_hints
from fischflow.core.rods import get_rod_profile


class MiniHudOverlay(QWidget):
    """
    Minimalist translucent HUD pill floating at the top-left of the screen.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowStaysOnTopHint
            | Qt.FramelessWindowHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self.recalculate_geometry()

        self.profile_name = "Default"
        self.state_text = "Idle / Paused"
        self.state_color = "#8a8a8a"
        self.caught_count = 0
        self.lost_count = 0

        self.is_running = False
        self.elapsed_seconds = 0
        self.last_tick_time = None
        self.update_version = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(500)

    def showEvent(self, event):
        super().showEvent(event)
        apply_overlay_platform_hints(self)

    def recalculate_geometry(self):
        wx = getattr(config, "WINDOW_X", 0)
        wy = getattr(config, "WINDOW_Y", 0)
        x = wx + getattr(config, "OVERLAY_HUD_X", 18)
        y = wy + getattr(config, "OVERLAY_HUD_Y", 38)
        w = getattr(config, "OVERLAY_HUD_WIDTH", 240)
        h = getattr(config, "OVERLAY_HUD_HEIGHT", 56)
        self.setGeometry(x, y, w, h)

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)

    def close(self):
        self.timer.stop()
        return super().close()

    def set_running(self, running):
        self.is_running = running
        if running:
            if self.last_tick_time is None:
                self.last_tick_time = time.time()
        else:
            self.last_tick_time = None
        self.update()

    def _on_tick(self):
        if self.is_running:
            now = time.time()
            if self.last_tick_time is not None:
                dt = now - self.last_tick_time
                if dt >= 1.0:
                    self.elapsed_seconds += int(dt)
                    self.last_tick_time = now
                    self.update()
            else:
                self.last_tick_time = now

    def update_state(self, state_text):
        self.state_text = state_text
        st_low = state_text.lower()
        if "minigame" in st_low:
            self.state_color = "#3fb950"
        elif "bite" in st_low or "wait" in st_low or "cast" in st_low:
            self.state_color = "#e6e6e6"
        elif "shake" in st_low or "cooldown" in st_low:
            self.state_color = "#e0a030"
        elif "unstick" in st_low or "safety" in st_low or "equip" in st_low or "lost" in st_low or "closed" in st_low:
            self.state_color = "#e5534b"
        else:
            self.state_color = "#8a8a8a"
        self.update()

    def update_profile(self, rod_name):
        if not rod_name or str(rod_name).lower() in ("none", "standard"):
            self.profile_name = "Default"
        else:
            self.profile_name = str(rod_name)
        self.update()

    def update_stats(self, cycles, caught, lost):
        self.caught_count = caught
        self.lost_count = lost
        self.update()

    def reset_stats(self):
        self.caught_count = 0
        self.lost_count = 0
        self.elapsed_seconds = 0
        self.last_tick_time = time.time() if self.is_running else None
        self.update()

    def format_runtime(self):
        total_sec = int(self.elapsed_seconds)
        hours = total_sec // 3600
        mins = (total_sec % 3600) // 60
        secs = total_sec % 60
        return f"{hours}:{mins:02d}:{secs:02d}"

    def set_update_available(self, version_str):
        self.update_version = str(version_str).lstrip("vV") if version_str else None
        self.update()

    def _short_state(self):
        s = self.state_text.lower()
        if "minigame" in s:
            return "REELING"
        if "shake" in s:
            return "SHAKING"
        if "bite" in s or "wait" in s:
            return "WAITING"
        if "cast" in s:
            return "CASTING"
        if "unstick" in s:
            return "UNSTICK"
        if "focus" in s:
            return "FOCUS LOST"
        if "equip" in s:
            return "EQUIP ROD"
        if "cooldown" in s:
            return self.state_text.upper()
        if "safety" in s:
            return "SAFETY PAUSE"
        if "restart" in s:
            return "READY"
        return "PAUSED" if not self.is_running else self.state_text.upper()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()

        # Translucent neutral charcoal card
        painter.setBrush(QBrush(QColor(20, 20, 20, 218)))
        painter.setPen(QPen(QColor(52, 52, 52, 180), 1.0))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8, 8)

        # Minimalist status dot
        dot_color = QColor("#e0a030") if self.is_running else QColor(self.state_color)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(dot_color))
        painter.drawEllipse(QPointF(14, 17), 3.5, 3.5)

        # Row 1: FischFlow · Rod  |  State badge
        painter.setFont(QFont("Sans Serif", 9, QFont.Bold))
        painter.setPen(QColor("#e6e6e6"))
        painter.drawText(QRectF(23, 7, 70, 20), Qt.AlignLeft | Qt.AlignVCenter, "FischFlow")

        p_name = self.profile_name
        if len(p_name) > 13:
            p_name = p_name[:12] + "…"
        painter.setFont(QFont("Sans Serif", 8))
        painter.setPen(QColor("#8a8a8a"))
        painter.drawText(QRectF(86, 7, 86, 20), Qt.AlignLeft | Qt.AlignVCenter, f"· {p_name}")

        painter.setFont(QFont("Monospace", 7, QFont.Bold))
        if self.update_version and not self.is_running:
            painter.setPen(QColor("#e0a030"))
            painter.drawText(QRectF(w - 88, 7, 78, 20), Qt.AlignRight | Qt.AlignVCenter, f"UPD v{self.update_version}")
        else:
            painter.setPen(QColor(self.state_color))
            painter.drawText(QRectF(w - 88, 7, 78, 20), Qt.AlignRight | Qt.AlignVCenter, self._short_state())

        # Subtle hairline divider
        painter.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
        painter.drawLine(QPointF(11, 29), QPointF(w - 11, 29))

        # Row 2: Tabular telemetry (runtime | success | fails | rate)
        total = self.caught_count + self.lost_count
        rate_str = "--" if total == 0 else f"{int(round((self.caught_count / total) * 100))}%"

        painter.setFont(QFont("Monospace", 8, QFont.Bold))
        painter.setPen(QColor("#e6e6e6"))
        painter.drawText(QRectF(12, 31, 66, 20), Qt.AlignLeft | Qt.AlignVCenter, self.format_runtime())

        painter.setPen(QColor("#3fb950" if self.caught_count > 0 else "#8a8a8a"))
        painter.drawText(QRectF(78, 31, 52, 20), Qt.AlignLeft | Qt.AlignVCenter, f"{self.caught_count}✓")

        painter.setPen(QColor("#e5534b" if self.lost_count > 0 else "#8a8a8a"))
        painter.drawText(QRectF(132, 31, 46, 20), Qt.AlignLeft | Qt.AlignVCenter, f"{self.lost_count}✕")

        painter.setPen(QColor("#e6e6e6" if total > 0 else "#8a8a8a"))
        painter.drawText(QRectF(w - 56, 31, 46, 20), Qt.AlignRight | Qt.AlignVCenter, rate_str)


class BarOverlay(QWidget):
    """
    Minimalist direct in-game minigame bar overlay (100% transparent & click-through).
    Draws strictly below the CV capture strip to prevent feedback contamination.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowStaysOnTopHint
            | Qt.FramelessWindowHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self.info = {}
        self.special_rod = getattr(config, "SPECIAL_ROD", "None")
        self.fps = 60.0
        self.last_frame_time = time.time()
        self.last_paint_time = 0.0
        self._was_drawn = False
        self.frame_count = 0
        self.last_fps_update = time.time()

        self.recalculate_geometry()

    def showEvent(self, event):
        super().showEvent(event)
        apply_overlay_platform_hints(self)

    def recalculate_geometry(self):
        screen_w = getattr(config, "SCREEN_WIDTH", 1920)
        screen_h = getattr(config, "SCREEN_HEIGHT", 1080)
        profile = get_rod_profile(self.special_rod)
        if profile.is_bellona:
            bar_top = getattr(config, "BELLONA_BAR_TOP", getattr(config, "BAR_TOP", 910))
            self.bar_height = getattr(config, "BELLONA_BAR_HEIGHT", getattr(config, "BAR_HEIGHT", 28))
        else:
            bar_top = getattr(config, "BAR_TOP", 910)
            self.bar_height = getattr(config, "BAR_HEIGHT", 28)

        top_offset = 75
        window_x = getattr(config, "WINDOW_X", 0)
        base_wy = getattr(config, "WINDOW_Y", 0)
        window_y = max(base_wy, bar_top - top_offset)
        desired_h = 250
        max_h = max(120, (base_wy + screen_h) - window_y)
        window_h = min(desired_h, max_h)

        self.setGeometry(window_x, window_y, screen_w, window_h)
        self.bar_y_offset = bar_top - window_y

    def clear(self):
        had_info = bool(self.info) or self._was_drawn
        self.info = {}
        self._was_drawn = False
        if had_info:
            self.update()

    def set_special_rod(self, rod_name):
        self.special_rod = rod_name
        self.clear()
        self.recalculate_geometry()
        self.update()

    def update_vision(self, info):
        now = time.time()
        dt = now - self.last_frame_time
        self.last_frame_time = now

        self.info = info or {}
        if "fps" in self.info and self.info["fps"] and self.info["fps"] > 0:
            self.fps = float(self.info["fps"])
        elif 0.0001 < dt < 0.25:
            instant_fps = 1.0 / dt
            self.fps = 0.85 * self.fps + 0.15 * instant_fps

        if "special_rod" in self.info:
            self.special_rod = self.info["special_rod"]

        is_visible_state = bool(
            self.info.get("active", False)
            or self.info.get("bar_found", False)
            or self.info.get("fairy_active", False)
        )
        if not is_visible_state and not self._was_drawn:
            return

        if is_visible_state and self._was_drawn and (now - self.last_paint_time) < 0.033:
            return

        self.last_paint_time = now
        self._was_drawn = is_visible_state
        profile = get_rod_profile(self.special_rod)
        if profile.is_bellona or profile.is_stellarwave or not is_visible_state:
            self.update()
        else:
            win_x = getattr(config, "WINDOW_X", 0)
            track_l = getattr(config, "BAR_LEFT", 579) - win_x
            if profile.is_pinion:
                pin_left = getattr(config, "MONITOR_PINION", {}).get("left", config.BAR_LEFT) - win_x
                track_l = min(track_l, pin_left)
            elif profile.is_duskwire:
                dw_left = getattr(config, "MONITOR_DUSKWIRE", {}).get("left", config.BAR_LEFT) - win_x
                track_l = min(track_l, dw_left)
            bar_w = getattr(config, "BAR_WIDTH", 762)
            dirty_x = max(0, track_l - 80)
            dirty_w = min(self.width() - dirty_x, bar_w + 200)
            self.update(dirty_x, 0, dirty_w, self.height())

    def paintEvent(self, event):
        if not self.info:
            return

        is_active = self.info.get("active", False)
        if not is_active and not self.info.get("bar_found", False) and not self.info.get("fairy_active", False):
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        profile = get_rod_profile(self.special_rod)
        window_x = getattr(config, "WINDOW_X", 0)

        if profile.is_bellona:
            track_left = getattr(config, "BELLONA_BAR_LEFT", 96) - window_x
            track_right = getattr(config, "BELLONA_BAR_RIGHT", 1824) - window_x
            origin_x = track_left
        elif profile.is_stellarwave:
            track_left = getattr(config, "STELLARWAVE_BAR_LEFT", 422) - window_x
            track_right = getattr(config, "STELLARWAVE_BAR_RIGHT", 1498) - window_x
            origin_x = track_left
        else:
            track_left = getattr(config, "BAR_LEFT", 579) - window_x
            track_right = getattr(config, "BAR_RIGHT", 1341) - window_x
            if profile.is_pinion:
                origin_x = getattr(config, "MONITOR_PINION", {}).get("left", config.BAR_LEFT) - window_x
            elif profile.is_duskwire:
                origin_x = getattr(config, "MONITOR_DUSKWIRE", {}).get("left", config.BAR_LEFT) - window_x
            else:
                origin_x = track_left

        draw_track_left = track_left
        draw_track_right = track_right

        # Draw uniformly below the Roblox minigame & progress UI (and strictly outside CV capture strips)
        if profile.is_dreambreaker:
            extra_bottom = getattr(config, "BAR_BOTTOM_EXTRA", 65)
        elif profile.is_pinion:
            extra_bottom = getattr(config, "PINION_BAR_BOTTOM_EXTRA", 72)
        elif profile.is_duskwire:
            extra_bottom = getattr(config, "DUSKWIRE_BAR_BOTTOM_EXTRA", 70)
        elif profile.is_lullaby:
            extra_bottom = getattr(config, "LULLABY_BAR_BOTTOM_EXTRA", 90)
        elif profile.is_stellarwave:
            bar_top_val = getattr(config, "BAR_TOP", 910)
            cap_bot = getattr(config, "STELLARWAVE_CAPTURE_BOTTOM", bar_top_val + self.bar_height + 44)
            extra_bottom = max(getattr(config, "STANDARD_BAR_BOTTOM_EXTRA", 44), cap_bot - (bar_top_val + self.bar_height))
        elif profile.is_wishkeeper:
            extra_bottom = getattr(config, "STANDARD_BAR_BOTTOM_EXTRA", 44) + 12
        else:
            extra_bottom = getattr(config, "STANDARD_BAR_BOTTOM_EXTRA", 44)
        capture_bottom_y = self.bar_y_offset + self.bar_height + extra_bottom
        bar_y = capture_bottom_y + 6
        bar_h = 10
        self._hud_bar_y = bar_y
        self._hud_bar_h = bar_h

        # Minimalist track strip + clean end ticks
        painter.setBrush(QBrush(QColor(20, 20, 20, 195)))
        painter.setPen(QPen(QColor(255, 255, 255, 34), 1.0))
        painter.drawRoundedRect(QRectF(draw_track_left, bar_y, max(10, draw_track_right - draw_track_left), bar_h), 3, 3)

        tick_pen = QPen(QColor(230, 230, 230, 140), 1.4)
        painter.setPen(tick_pen)
        painter.drawLine(QPointF(draw_track_left, bar_y - 2), QPointF(draw_track_left, bar_y + bar_h + 2))
        painter.drawLine(QPointF(draw_track_right, bar_y - 2), QPointF(draw_track_right, bar_y + bar_h + 2))

        if profile.is_bellona:
            self._paint_bellona(painter, origin_x, bar_y, bar_h, draw_track_left, draw_track_right)
        else:
            self._paint_standard_and_specials(painter, origin_x, bar_y, bar_h, profile)

        self._paint_diagnostics(painter, draw_track_left, bar_y, bar_h, profile)

    def _paint_standard_and_specials(self, painter, origin_x, bar_y, bar_h, profile):
        bar_found = self.info.get("bar_found", False)
        bar_l = self.info.get("bar_left", -1)
        bar_r = self.info.get("bar_right", -1)
        fish_x = self.info.get("fish_x", -1)

        if bar_found and bar_l >= 0 and bar_r >= bar_l:
            bx = origin_x + bar_l
            bw = max(4, bar_r - bar_l)

            pen_hex = "#ff1744" if (profile.is_ruinous and self.info.get("ruinous_active", False)) else profile.accent_hex
            pen_color = QColor(pen_hex)
            if profile.gradient_stops:
                grad = QLinearGradient(bx, 0, bx + bw, 0)
                for pos, rgba in profile.gradient_stops:
                    grad.setColorAt(pos, QColor(*rgba))
                fill_brush = QBrush(grad)
            else:
                r, g, b, a = profile.fill_rgba
                fill_brush = QBrush(QColor(r, g, b, a))

            painter.setBrush(fill_brush)
            painter.setPen(QPen(pen_color, 1.8))
            painter.drawRoundedRect(QRectF(bx, bar_y - 1, bw, bar_h + 2), 3, 3)

            b_center = bx + bw / 2.0
            painter.setPen(QPen(QColor(255, 255, 255, 200), 1.3))
            painter.drawLine(QPointF(b_center, bar_y), QPointF(b_center, bar_y + bar_h))

        if profile.is_fairy:
            star_x = self.info.get("star_x")
            if star_x is not None and star_x >= 0:
                self._draw_target_marker(painter, origin_x + star_x, bar_y, QColor("#ffd54f"), dashed=True)
            needle_x = self.info.get("needle_x")
            if needle_x is not None and needle_x >= 0:
                self._draw_target_marker(painter, origin_x + needle_x, bar_y, QColor("#10b981"))

        if fish_x >= 0:
            fx = origin_x + fish_x
            f_col = QColor("#f59e0b")
            self._draw_target_marker(painter, fx, bar_y, f_col)

        if profile.is_pinion or profile.is_halibut:
            note_x = self.info.get("note_x", -1)
            if note_x is not None and note_x >= 0:
                self._draw_target_marker(painter, origin_x + note_x, bar_y, QColor("#38bdf8"), dashed=True)
            if self.info.get("is_note", False):
                tgt_x = self.info.get("target_x", -1)
                if tgt_x is not None and tgt_x >= 0 and abs(tgt_x - fish_x) > 4:
                    self._draw_target_marker(painter, origin_x + tgt_x, bar_y, QColor("#a855f7"))
        if profile.is_wishkeeper:
            for g in (self.info.get("gifts_up") or []):
                gx = g.get("x", -1)
                if gx >= 0:
                    self._draw_target_marker(painter, origin_x + gx, bar_y, QColor("#38bdf8"), dashed=True)
            drop_x = self.info.get("gift_drop_x", -1)
            if drop_x is not None and drop_x >= 0:
                self._draw_target_marker(painter, origin_x + drop_x, bar_y, QColor("#ffd146"), dashed=True)
            tgt_x = self.info.get("target_x", -1)
            if self.info.get("is_note", False) and tgt_x is not None and tgt_x >= 0 and abs(tgt_x - fish_x) > 4:
                self._draw_target_marker(painter, origin_x + tgt_x, bar_y, QColor("#a855f7"))

    def _paint_bellona(self, painter, origin_x, bar_y, bar_h, track_l, track_r):
        mid_x = (track_l + track_r) / 2.0
        painter.setPen(QPen(QColor(148, 163, 184, 130), 1.2, Qt.DashLine))
        painter.drawLine(QPointF(mid_x, bar_y - 2), QPointF(mid_x, bar_y + bar_h + 2))

        s1 = self.info.get("side1", {})
        s2 = self.info.get("side2", {})
        bel_ok = self.info.get("bel_ok", [False, False])
        bel_a = self.info.get("bel_a", [0, 0])
        bel_b = self.info.get("bel_b", [0, 0])
        bel_f = self.info.get("bel_f", [-1, -1])

        s1_ok = s1.get("bar_found", bel_ok[0] if len(bel_ok) > 0 else False)
        s1_al = s1.get("bar_left", bel_a[0] if len(bel_a) > 0 else -1)
        s1_ar = s1.get("bar_right", bel_b[0] if len(bel_b) > 0 else -1)
        s1_fx = s1.get("fish_x", bel_f[0] if len(bel_f) > 0 else -1)

        if s1_ok and s1_al >= 0 and s1_ar >= s1_al:
            painter.setBrush(QBrush(QColor(245, 158, 11, 70)))
            painter.setPen(QPen(QColor("#f59e0b"), 1.8))
            painter.drawRoundedRect(QRectF(origin_x + s1_al, bar_y - 1, max(4, s1_ar - s1_al), bar_h + 2), 3, 3)
        if s1_fx >= 0:
            self._draw_target_marker(painter, origin_x + s1_fx, bar_y, QColor("#fbbf24"))

        s2_ok = s2.get("bar_found", bel_ok[1] if len(bel_ok) > 1 else False)
        s2_al = s2.get("bar_left", bel_a[1] if len(bel_a) > 1 else -1)
        s2_ar = s2.get("bar_right", bel_b[1] if len(bel_b) > 1 else -1)
        s2_fx = s2.get("fish_x", bel_f[1] if len(bel_f) > 1 else -1)

        if s2_ok and s2_al >= 0 and s2_ar >= s2_al:
            painter.setBrush(QBrush(QColor(56, 189, 248, 70)))
            painter.setPen(QPen(QColor("#38bdf8"), 1.8))
            painter.drawRoundedRect(QRectF(origin_x + s2_al, bar_y - 1, max(4, s2_ar - s2_al), bar_h + 2), 3, 3)
        if s2_fx >= 0:
            self._draw_target_marker(painter, origin_x + s2_fx, bar_y, QColor("#38bdf8"))

    def _draw_target_marker(self, painter, x, bar_y, color, dashed=False):
        hud_h = getattr(self, "_hud_bar_h", 10)
        pen = QPen(color, 1.8, Qt.DashLine if dashed else Qt.SolidLine)
        painter.setPen(pen)
        painter.drawLine(QPointF(x, bar_y - 1), QPointF(x, bar_y + hud_h + 8))

        tip_y = bar_y + hud_h + 2
        tri = QPolygonF([
            QPointF(x, tip_y),
            QPointF(x + 4.5, tip_y + 7),
            QPointF(x - 4.5, tip_y + 7),
        ])
        painter.setBrush(QBrush(color))
        painter.setPen(Qt.NoPen)
        painter.drawPolygon(tri)

    def _paint_diagnostics(self, painter, track_l, bar_y, bar_h, profile):
        text_y = bar_y + bar_h + 12
        painter.setFont(QFont("Monospace", 8, QFont.Bold))

        target = self.info.get("target_x", self.info.get("fish_x", -1))
        bar_center = self.info.get("bar_center", -1)
        if target >= 0 and bar_center >= 0:
            diff = int(round(target - bar_center))
            lock_str = f"Δ {diff:+d}px"
            lock_col = QColor("#10b981") if abs(diff) < 25 else QColor("#fbbf24")
        else:
            lock_str = "SCAN"
            lock_col = QColor("#94a3b8")

        fps_val = int(round(self.fps))
        ability_str = ""
        ability_col = QColor(profile.accent_hex)

        if profile.is_fairy:
            f_done = self.info.get("fairy_done", 0)
            f_key = format_fairy_key(self.info.get("fairy_key", getattr(config, "FAIRY_KEY", "shift"))).upper()
            if f_done == 1:
                ability_str = f"Fairy {f_key} FIRED"
                ability_col = QColor("#10b981")
            elif f_done == 2:
                ability_str = "Fairy Stopped"
                ability_col = QColor("#fbbf24")
            elif self.info.get("fairy_active", False):
                ability_str = f"Fairy Needle ({f_key})"
                ability_col = QColor("#fbbf24")
            else:
                ability_str = f"Fairy Ready ({f_key})"
        elif profile.is_ruinous and self.info.get("ruinous_active", False):
            ability_str = "Ruinous PERFECT"
            ability_col = QColor("#f43f5e")
        elif profile.is_dreambreaker:
            prog_val = self.info.get("progress", -1.0)
            prog_txt = f" {round(prog_val * 100)}%" if prog_val >= 0 else ""
            if self.info.get("inverted", False):
                ability_str = f"INVERTED{prog_txt}"
                ability_col = QColor("#f43f5e")
            else:
                ability_str = f"Normal{prog_txt}"
                ability_col = QColor("#a78bfa")
        elif profile.is_stellarwave:
            if self.info.get("zodiac_active", False):
                lit = int(self.info.get("lit_count", 0))
                sign = self.info.get("target_sign", "")
                ability_str = f"Zodiac {lit}/12 -> {sign}" if sign else f"Zodiac {lit}/12"
                ability_col = QColor("#c4b5fd")
            else:
                ability_str = profile.status_label
        elif profile.is_wishkeeper:
            gs = self.info.get("gift_state", "idle")
            if gs == "falling":
                drop_x = int(self.info.get("gift_drop_x", -1))
                ability_str = f"Gift FALLING (x={drop_x})" if drop_x >= 0 else "Gift FALLING"
                ability_col = QColor("#ffd146")
            elif gs == "launching":
                ability_str = "Gift LAUNCHING"
                ability_col = QColor("#38bdf8")
            elif gs == "charging":
                ability_str = "Wishkeeper: Charging"
                ability_col = QColor("#fbbf24")
            elif not getattr(config, "WISHKEEPER_COLLECT_GIFTS", True):
                ability_str = "Wishkeeper: Smooth Mode"
            else:
                ability_str = "Wishkeeper: Ready"
        elif profile.is_requiem:
            d_ms = int(getattr(config, "REQUIEM_ACTION_DELAY_MS", 180))
            mode_lbl = "Rhythm" if getattr(config, "REQUIEM_RHYTHM_TAP", True) else "Safe"
            ability_str = f"Requiem: {mode_lbl} {d_ms}ms"
        elif profile.name != "None":
            ability_str = profile.status_label

        if profile.is_wishkeeper:
            # Subtle dark pill behind text so status stays readable over bright snow/ice
            pill_w = 340
            painter.setBrush(QBrush(QColor(15, 15, 15, 180)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(QRectF(track_l - 4, text_y - 1, pill_w, 18), 4, 4)

        painter.setPen(lock_col)
        painter.drawText(QRectF(track_l, text_y, 75, 16), Qt.AlignLeft | Qt.AlignVCenter, lock_str)

        painter.setPen(QColor("#cbd5e1" if profile.is_wishkeeper else "#94a3b8"))
        painter.drawText(QRectF(track_l + 76, text_y, 68, 16), Qt.AlignLeft | Qt.AlignVCenter, f"{fps_val} FPS")

        if ability_str:
            painter.setPen(ability_col)
            painter.drawText(QRectF(track_l + 150, text_y, 380, 16), Qt.AlignLeft | Qt.AlignVCenter, ability_str)


class ScreenOverlayManager(QObject):
    """Unified controller for independent MiniHudOverlay and BarOverlay widgets."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.hud = MiniHudOverlay()
        self.bar = BarOverlay()
        self.hud_enabled = bool(getattr(config, "ENABLE_SCREEN_OVERLAY", True))
        self.bar_enabled = bool(getattr(config, "ENABLE_BAR_OVERLAY", True))
        self._accept_vision = True

        self.show_overlays()

    @property
    def is_enabled(self):
        return self.hud_enabled

    def set_hud_enabled(self, enabled):
        self.hud_enabled = bool(enabled)
        config.ENABLE_SCREEN_OVERLAY = self.hud_enabled
        if self.hud_enabled:
            self.hud.recalculate_geometry()
            self.hud.show()
        else:
            self.hud.hide()

    def set_enabled(self, enabled):
        self.set_hud_enabled(enabled)

    def set_bar_enabled(self, enabled):
        self.bar_enabled = bool(enabled)
        config.ENABLE_BAR_OVERLAY = self.bar_enabled
        if self.bar_enabled:
            self.bar.recalculate_geometry()
            self.bar.show()
        else:
            self.bar.clear()
            self.bar.hide()

    def show_overlays(self):
        if self.hud_enabled:
            self.hud.show()
        else:
            self.hud.hide()
        if self.bar_enabled:
            self.bar.show()
        else:
            self.bar.hide()

    def hide_overlays(self):
        self.hud.hide()
        self.bar.hide()

    def update_state(self, state_text):
        if self.hud_enabled:
            self.hud.update_state(state_text)
        if state_text != "Playing minigame":
            self.bar.clear()

    def update_status(self, status_text, color_hex):
        if status_text == "RUNNING":
            self._accept_vision = True
            if self.hud_enabled:
                self.hud.recalculate_geometry()
            if self.bar_enabled:
                self.bar.recalculate_geometry()
            self.hud.set_running(True)
        elif status_text in ("PAUSED", "STOPPED"):
            self._accept_vision = False
            self.hud.set_running(False)
            if self.hud.state_text in ("Playing minigame", "Fase Shake", "Waiting for Bite", "Casting", "Restarting"):
                self.hud.update_state("Idle / Paused")
            self.bar.clear()

    def update_stats(self, cycles, caught, lost):
        if self.hud_enabled:
            self.hud.update_stats(cycles, caught, lost)

    def set_special_rod(self, rod_name):
        self.hud.update_profile(rod_name)
        self.bar.set_special_rod(rod_name)
        self.bar.clear()

    def set_update_available(self, version_str):
        self.hud.set_update_available(version_str)

    def update_vision(self, info):
        if self.bar_enabled and self._accept_vision:
            self.bar.update_vision(info)

    def recalculate_geometry(self):
        self.hud.recalculate_geometry()
        self.bar.recalculate_geometry()
        self.hud.update()
        self.bar.update()

    def close(self):
        self.hud.close()
        self.bar.close()

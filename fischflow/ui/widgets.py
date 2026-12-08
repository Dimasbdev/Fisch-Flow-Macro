"""
Custom reusable PyQt5 widgets and rod-tuning sub-panels for FischFlow GUI.
"""

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fischflow.core import config
from fischflow.core.rods import get_rod_profile, resolve_rod_name


class LiveBarWidget(QWidget):
    """Real-time minimalist minigame bar & target visualizer."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(46)
        self.setMaximumHeight(54)
        self.bar_left = -1
        self.bar_right = -1
        self.fish_x = -1
        self.target_x = -1
        self.is_note = False
        self.note_x = -1
        self.note_next_x = -1
        self.pn_prog = -1.0
        self.pn_why = ""
        self.is_resonance = False
        self.special_rod = "None"
        self.db_progress = -1.0
        self.db_inverted = False
        self.frame_width = config.BAR_WIDTH
        self.is_bellona = False
        self.is_fairy = False
        self.fairy_active = False
        self.needle_x = None
        self.star_x = None
        self.star_y = None
        self.fairy_done = 0
        self.fairy_key = getattr(config, "FAIRY_KEY", "shift").upper()
        self.s1_bar_left = -1
        self.s1_bar_right = -1
        self.s1_fish_x = -1
        self.s1_ok = False
        self.s2_bar_left = -1
        self.s2_bar_right = -1
        self.s2_fish_x = -1
        self.s2_ok = False

    def update_vision(self, info):
        self.bar_left = info.get("bar_left", -1)
        self.bar_right = info.get("bar_right", -1)
        self.fish_x = info.get("fish_x", -1)
        self.target_x = info.get("target_x", -1)
        self.is_note = info.get("is_note", False)
        self.note_x = info.get("note_x", -1)
        self.note_next_x = info.get("note_next_x", -1)
        self.pn_prog = info.get("pn_prog", -1.0)
        self.pn_why = info.get("pn_why", "")
        self.is_resonance = info.get("is_resonance", False)
        self.special_rod = info.get("special_rod", "None")
        self.db_progress = info.get("progress", -1.0)
        self.db_inverted = bool(info.get("inverted", False))
        self.frame_width = info.get("frame_width", config.BAR_WIDTH)

        profile = get_rod_profile(self.special_rod)
        self.is_fairy = profile.is_fairy
        self.fairy_active = info.get("fairy_active", False)
        self.needle_x = info.get("needle_x", None)
        self.star_x = info.get("star_x", None)
        self.star_y = info.get("star_y", None)
        self.fairy_done = info.get("fairy_done", 0)
        self.fairy_key = info.get("fairy_key", getattr(config, "FAIRY_KEY", "shift")).upper()

        self.is_bellona = profile.is_bellona
        if self.is_bellona:
            s1 = info.get("side1", {})
            s2 = info.get("side2", {})
            bel_ok = info.get("bel_ok", [False, False])
            bel_a = info.get("bel_a", [0, 0])
            bel_b = info.get("bel_b", [0, 0])
            bel_f = info.get("bel_f", [-1, -1])

            self.s1_bar_left = s1.get("bar_left", bel_a[0] if len(bel_a) > 0 and (bel_ok[0] if len(bel_ok) > 0 else False) else -1)
            self.s1_bar_right = s1.get("bar_right", bel_b[0] if len(bel_b) > 0 and (bel_ok[0] if len(bel_ok) > 0 else False) else -1)
            self.s1_fish_x = s1.get("fish_x", bel_f[0] if len(bel_f) > 0 else -1)
            self.s1_ok = s1.get("bar_found", s1.get("ok", bel_ok[0] if len(bel_ok) > 0 else False))

            self.s2_bar_left = s2.get("bar_left", bel_a[1] if len(bel_a) > 1 and (bel_ok[1] if len(bel_ok) > 1 else False) else -1)
            self.s2_bar_right = s2.get("bar_right", bel_b[1] if len(bel_b) > 1 and (bel_ok[1] if len(bel_ok) > 1 else False) else -1)
            self.s2_fish_x = s2.get("fish_x", bel_f[1] if len(bel_f) > 1 else -1)
            self.s2_ok = s2.get("bar_found", s2.get("ok", bel_ok[1] if len(bel_ok) > 1 else False))

        self.update()

    update_bar = update_vision

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()

        painter.setBrush(QBrush(QColor("#0a0d12")))
        painter.setPen(QPen(QColor("#1e293b"), 1.2))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8, 8)

        painter.setPen(QPen(QColor(148, 163, 184, 24), 1))
        for frac in (0.25, 0.5, 0.75):
            tx = w * frac
            painter.drawLine(QPointF(tx, 6), QPointF(tx, h - 6))

        fw = max(1, self.frame_width)
        scale = w / float(fw)
        profile = get_rod_profile(self.special_rod)

        if self.is_bellona:
            mid = int(w * 0.5)
            painter.setPen(QPen(QColor(148, 163, 184, 60), 1, Qt.DashLine))
            painter.drawLine(mid, 4, mid, h - 4)

            if self.s1_ok and self.s1_bar_left >= 0 and self.s1_bar_right >= self.s1_bar_left:
                bx = int(self.s1_bar_left * scale)
                bw = max(4, int((self.s1_bar_right - self.s1_bar_left) * scale))
                painter.setBrush(QBrush(QColor(245, 158, 11, 160)))
                painter.setPen(QPen(QColor("#fbbf24"), 1.5))
                painter.drawRoundedRect(bx, 7, bw, h - 14, 4, 4)

            if self.s2_ok and self.s2_bar_left >= 0 and self.s2_bar_right >= self.s2_bar_left:
                bx = int(self.s2_bar_left * scale)
                bw = max(4, int((self.s2_bar_right - self.s2_bar_left) * scale))
                painter.setBrush(QBrush(QColor(245, 158, 11, 160)))
                painter.setPen(QPen(QColor("#fbbf24"), 1.5))
                painter.drawRoundedRect(bx, 7, bw, h - 14, 4, 4)

            if self.s1_fish_x >= 0:
                fx = int(self.s1_fish_x * scale)
                painter.setBrush(QBrush(QColor("#14b8a6")))
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(fx - 2, 4, 4, h - 8, 2, 2)
            if self.s2_fish_x >= 0:
                fx = int(self.s2_fish_x * scale)
                painter.setBrush(QBrush(QColor("#14b8a6")))
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(fx - 2, 4, 4, h - 8, 2, 2)

            painter.setFont(QFont("Monospace", 8))
            if not self.s1_ok and not self.s2_ok:
                painter.setPen(QColor("#64748b"))
                painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "Idle — Bellona's Waraxe")
            else:
                painter.setPen(QColor("#cbd5e1"))
                painter.drawText(QRectF(8, 3, mid - 12, 16), Qt.AlignLeft | Qt.AlignVCenter, "LClick" if self.s1_ok else "—")
                painter.drawText(QRectF(mid + 8, 3, mid - 12, 16), Qt.AlignRight | Qt.AlignVCenter, "RClick" if self.s2_ok else "—")
            return

        if self.bar_left >= 0 and self.bar_right >= self.bar_left:
            bx = int(self.bar_left * scale)
            bw = max(4, int((self.bar_right - self.bar_left) * scale))
            if profile.gradient_stops:
                grad = QLinearGradient(bx, 0, bx + bw, 0)
                for pos, rgba in profile.gradient_stops:
                    grad.setColorAt(pos, QColor(rgba[0], rgba[1], rgba[2], 210))
                painter.setBrush(QBrush(grad))
            else:
                r, g, b, _ = profile.fill_rgba
                painter.setBrush(QBrush(QColor(r, g, b, 195)))
            painter.setPen(QPen(QColor(profile.accent_hex), 1.6))
            painter.drawRoundedRect(bx, 6, bw, h - 12, 4, 4)

        if profile.is_pinion:
            if self.note_next_x >= 0:
                nnx = int(self.note_next_x * scale)
                painter.setBrush(QBrush(QColor("#998fe4")))
                painter.setPen(QPen(QColor("#ffffff"), 1))
                painter.drawPolygon(QPolygonF([
                    QPointF(nnx, 8), QPointF(nnx + 4, h / 2.0), QPointF(nnx, h - 8), QPointF(nnx - 4, h / 2.0)
                ]))
            if self.note_x >= 0:
                nx = int(self.note_x * scale)
                painter.setBrush(QBrush(QColor("#b2cfff")))
                painter.setPen(QPen(QColor("#ffffff"), 1))
                painter.drawPolygon(QPolygonF([
                    QPointF(nx, 4), QPointF(nx + 6, h / 2.0), QPointF(nx, h - 4), QPointF(nx - 6, h / 2.0)
                ]))

        if self.is_fairy:
            if self.star_x is not None and self.star_x >= 0:
                sx = int(self.star_x * scale)
                painter.setPen(QPen(QColor(255, 213, 79, 130), 1, Qt.DashLine))
                painter.drawLine(sx, 3, sx, h - 3)
                painter.setBrush(QBrush(QColor("#fbbf24")))
                painter.setPen(Qt.NoPen)
                painter.drawPolygon(QPolygonF([
                    QPointF(sx, 3), QPointF(sx + 4, 8), QPointF(sx, 13), QPointF(sx - 4, 8)
                ]))
            if self.needle_x is not None and self.needle_x >= 0:
                nx = int(self.needle_x * scale)
                painter.setBrush(QBrush(QColor("#10b981")))
                painter.setPen(QPen(QColor("#ffffff"), 1))
                painter.drawRoundedRect(nx - 1, 3, 3, h - 6, 1, 1)

        if self.fish_x >= 0:
            fx = int(self.fish_x * scale)
            col = QColor("#e1bdfb") if profile.is_astraeus else (QColor("#fbbf24") if (profile.is_tryhard or profile.is_pinion) else QColor("#f43f5e"))
            painter.setBrush(QBrush(col))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(fx - 2, 3, 4, h - 6, 1.5, 1.5)

        painter.setFont(QFont("Monospace", 8))
        if self.bar_left < 0 and self.fish_x < 0:
            painter.setPen(QColor("#64748b"))
            label = "Standard Rod" if profile.name == "None" else profile.name
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, f"Idle — {label}")
        elif self.is_fairy:
            k_lbl = getattr(self, "fairy_key", "SHIFT")
            if self.fairy_done == 1:
                status_text, col = f"Black Fairy: {k_lbl} ACTUATED", "#10b981"
            elif self.fairy_done == 2:
                status_text, col = "Black Fairy: Stopped", "#fbbf24"
            elif self.fairy_done == 3:
                status_text, col = "Black Fairy: Window Missed", "#f43f5e"
            elif self.fairy_active:
                n_str = f"{round(self.needle_x, 1)}" if self.needle_x is not None else "?"
                status_text, col = f"Needle [{n_str}] ({k_lbl})", "#fbbf24"
            else:
                status_text, col = f"Fairy Ready ({k_lbl})", "#94a3b8"
            painter.setPen(QColor(col))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, status_text)
        elif profile.is_pinion:
            res_str = "RESONANCE · " if self.is_resonance else ""
            prog_str = f"{round(self.pn_prog * 100)}%" if self.pn_prog >= 0 else "?"
            why_str = f" · {self.pn_why}" if self.pn_why else ""
            painter.setPen(QColor("#e2e8f0" if self.is_resonance else "#94a3b8"))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, f"Pinions {res_str}{prog_str}{why_str}")
        elif profile.is_dreambreaker:
            prog_str = f"{round(self.db_progress * 100)}%" if self.db_progress >= 0 else "?"
            mode_str = "INVERTED" if self.db_inverted else "Normal"
            painter.setPen(QColor("#f43f5e" if self.db_inverted else "#c4b5fd"))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, f"Dreambreaker · {mode_str} · {prog_str}")


def build_kpi_tile(parent_layout, title: str, value: str, color_hex: str) -> QLabel:
    tile = QFrame()
    tile.setObjectName("kpi_tile")
    lay = QVBoxLayout(tile)
    lay.setContentsMargins(10, 6, 10, 6)
    lay.setSpacing(1)
    lbl_t = QLabel(title)
    lbl_t.setStyleSheet("color:#64748b; font-size:10px; font-weight:700; letter-spacing:0.5px;")
    lbl_v = QLabel(value)
    lbl_v.setStyleSheet(f"color:{color_hex}; font-size:16px; font-weight:700; font-family:'Monospace';")
    lay.addWidget(lbl_t)
    lay.addWidget(lbl_v)
    parent_layout.addWidget(tile)
    return lbl_v


def attach_rod_tuning_panels(owner, parent_layout):
    """Build rod-specific calibration panels onto `owner` (`MainWindow`)."""
    def _make_box():
        f = QFrame()
        f.setObjectName("tuning_box")
        return f

    # 1. Tryhard Rod
    owner.tryhard_group = _make_box()
    try_layout = QGridLayout(owner.tryhard_group)
    try_layout.setContentsMargins(10, 8, 10, 8)
    try_layout.setSpacing(6)

    try_layout.addWidget(QLabel("Bar Colors:"), 0, 0)
    owner.txt_try_bar_col = QLineEdit(getattr(config, "TRYHARD_BAR_COLORS", ""))
    owner.txt_try_bar_col.setPlaceholderText("e.g. 0x9E0406, 0x37080C")
    owner.txt_try_bar_col.textChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.txt_try_bar_col, 0, 1)

    try_layout.addWidget(QLabel("Bar Tol:"), 0, 2)
    owner.spin_try_bar_tol = QSpinBox()
    owner.spin_try_bar_tol.setRange(0, 255)
    owner.spin_try_bar_tol.setValue(getattr(config, "TRYHARD_BAR_TOLERANCE", 20))
    owner.spin_try_bar_tol.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_bar_tol, 0, 3)

    try_layout.addWidget(QLabel("Fish Colors:"), 1, 0)
    owner.txt_try_fish_col = QLineEdit(getattr(config, "TRYHARD_FISH_COLORS", ""))
    owner.txt_try_fish_col.setPlaceholderText("e.g. 0x30070C")
    owner.txt_try_fish_col.textChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.txt_try_fish_col, 1, 1)

    try_layout.addWidget(QLabel("Fish Tol:"), 1, 2)
    owner.spin_try_fish_tol = QSpinBox()
    owner.spin_try_fish_tol.setRange(0, 255)
    owner.spin_try_fish_tol.setValue(getattr(config, "TRYHARD_FISH_TOLERANCE", 14))
    owner.spin_try_fish_tol.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_fish_tol, 1, 3)

    try_layout.addWidget(QLabel("Track Colors:"), 2, 0)
    owner.txt_try_track_col = QLineEdit(getattr(config, "TRYHARD_TRACK_COLORS", ""))
    owner.txt_try_track_col.setPlaceholderText("e.g. 0x1F121A")
    owner.txt_try_track_col.textChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.txt_try_track_col, 2, 1)

    try_layout.addWidget(QLabel("Track Tol:"), 2, 2)
    owner.spin_try_track_tol = QSpinBox()
    owner.spin_try_track_tol.setRange(0, 255)
    owner.spin_try_track_tol.setValue(getattr(config, "TRYHARD_TRACK_TOLERANCE", 20))
    owner.spin_try_track_tol.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_track_tol, 2, 3)

    try_layout.addWidget(QLabel("Stopping Mult:"), 3, 0)
    owner.spin_try_stopping = QDoubleSpinBox()
    owner.spin_try_stopping.setRange(1.0, 10.0)
    owner.spin_try_stopping.setSingleStep(0.2)
    owner.spin_try_stopping.setValue(getattr(config, "TRYHARD_STOPPING_DISTANCE_MULTIPLIER", 3.0))
    owner.spin_try_stopping.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_stopping, 3, 1)

    parent_layout.addWidget(owner.tryhard_group)
    owner.tryhard_group.setVisible(resolve_rod_name(owner.worker.special_rod) == "Tryhard Rod")

    # 2. Pinions Aria
    owner.pinion_group = _make_box()
    pin_layout = QGridLayout(owner.pinion_group)
    pin_layout.setContentsMargins(10, 8, 10, 8)
    pin_layout.setSpacing(6)

    pin_layout.addWidget(QLabel("Note Color:"), 0, 0)
    pin_col_h = QHBoxLayout()
    owner.txt_note_col = QLineEdit(getattr(config, "NOTE_COLOR", "0xB2CFFF"))
    owner.txt_note_col.textChanged.connect(owner.update_pinion_config)
    pin_col_h.addWidget(owner.txt_note_col)
    owner.lbl_note_swatch = QLabel()
    owner.lbl_note_swatch.setFixedSize(22, 20)
    hex_c = getattr(config, "NOTE_COLOR", "0xB2CFFF").replace("0x", "#")
    owner.lbl_note_swatch.setStyleSheet(f"background-color: {hex_c}; border: 1px solid #475569; border-radius: 4px;")
    pin_col_h.addWidget(owner.lbl_note_swatch)
    pin_layout.addLayout(pin_col_h, 0, 1)

    pin_layout.addWidget(QLabel("Note Tol:"), 0, 2)
    owner.spin_note_tol = QSpinBox()
    owner.spin_note_tol.setRange(6, 25)
    owner.spin_note_tol.setValue(getattr(config, "NOTE_COLOR_TOLERANCE", 15))
    owner.spin_note_tol.valueChanged.connect(owner.update_pinion_config)
    pin_layout.addWidget(owner.spin_note_tol, 0, 3)

    pin_layout.addWidget(QLabel("Note Bias:"), 1, 0)
    owner.spin_note_bias = QSpinBox()
    owner.spin_note_bias.setRange(0, 100)
    owner.spin_note_bias.setValue(getattr(config, "NOTE_BIAS", 100))
    owner.spin_note_bias.valueChanged.connect(owner.update_pinion_config)
    pin_layout.addWidget(owner.spin_note_bias, 1, 1)

    pin_layout.addWidget(QLabel("Hand-off (px):"), 1, 2)
    owner.spin_note_handoff = QSpinBox()
    owner.spin_note_handoff.setRange(0, 200)
    owner.spin_note_handoff.setValue(getattr(config, "NOTE_HANDOFF", 50))
    owner.spin_note_handoff.valueChanged.connect(owner.update_pinion_config)
    pin_layout.addWidget(owner.spin_note_handoff, 1, 3)

    pin_layout.addWidget(QLabel("Region Height:"), 2, 0)
    owner.spin_note_region_h = QSpinBox()
    owner.spin_note_region_h.setRange(200, 1400)
    owner.spin_note_region_h.setValue(getattr(config, "NOTE_REGION_HEIGHT", 1000))
    owner.spin_note_region_h.valueChanged.connect(owner.update_pinion_config)
    pin_layout.addWidget(owner.spin_note_region_h, 2, 1)

    owner.chk_pinion_perfect = QCheckBox("Perfect Catch Lock")
    owner.chk_pinion_perfect.setChecked(bool(getattr(config, "PINION_PERFECT_CATCH", True)))
    owner.chk_pinion_perfect.stateChanged.connect(owner.update_pinion_config)
    pin_layout.addWidget(owner.chk_pinion_perfect, 2, 2, 1, 2)

    parent_layout.addWidget(owner.pinion_group)
    owner.pinion_group.setVisible(resolve_rod_name(owner.worker.special_rod) == "Pinions Aria")

    # 3. Astraeus Serenade
    owner.astraeus_group = _make_box()
    ast_layout = QGridLayout(owner.astraeus_group)
    ast_layout.setContentsMargins(10, 8, 10, 8)
    ast_layout.setSpacing(6)

    ast_layout.addWidget(QLabel("Left (Gold):"), 0, 0)
    ast_left_h = QHBoxLayout()
    owner.txt_ast_left_col = QLineEdit(getattr(config, "ASTRAEUS_BAR_LEFT_COLORS", "0xD8C55B, 0xCCC19A"))
    owner.txt_ast_left_col.textChanged.connect(owner.update_astraeus_config)
    ast_left_h.addWidget(owner.txt_ast_left_col)
    owner.lbl_ast_left_swatch = QLabel()
    owner.lbl_ast_left_swatch.setFixedSize(22, 20)
    owner.lbl_ast_left_swatch.setStyleSheet("background-color: #D8C55B; border: 1px solid #475569; border-radius: 4px;")
    ast_left_h.addWidget(owner.lbl_ast_left_swatch)
    ast_layout.addLayout(ast_left_h, 0, 1)

    ast_layout.addWidget(QLabel("Right (Purple):"), 0, 2)
    ast_right_h = QHBoxLayout()
    owner.txt_ast_right_col = QLineEdit(getattr(config, "ASTRAEUS_BAR_RIGHT_COLORS", "0x9E59FF, 0x845AC0"))
    owner.txt_ast_right_col.textChanged.connect(owner.update_astraeus_config)
    ast_right_h.addWidget(owner.txt_ast_right_col)
    owner.lbl_ast_right_swatch = QLabel()
    owner.lbl_ast_right_swatch.setFixedSize(22, 20)
    owner.lbl_ast_right_swatch.setStyleSheet("background-color: #9E59FF; border: 1px solid #475569; border-radius: 4px;")
    ast_right_h.addWidget(owner.lbl_ast_right_swatch)
    ast_layout.addLayout(ast_right_h, 0, 3)

    ast_layout.addWidget(QLabel("Fish Color:"), 1, 0)
    ast_fish_h = QHBoxLayout()
    owner.txt_ast_fish_col = QLineEdit(getattr(config, "ASTRAEUS_FISH_COLORS", "0x98816E, 0x8C7A7E, 0x434B5B"))
    owner.txt_ast_fish_col.textChanged.connect(owner.update_astraeus_config)
    ast_fish_h.addWidget(owner.txt_ast_fish_col)
    owner.lbl_ast_fish_swatch = QLabel()
    owner.lbl_ast_fish_swatch.setFixedSize(22, 20)
    owner.lbl_ast_fish_swatch.setStyleSheet("background-color: #98816E; border: 1px solid #475569; border-radius: 4px;")
    ast_fish_h.addWidget(owner.lbl_ast_fish_swatch)
    ast_layout.addLayout(ast_fish_h, 1, 1)

    ast_layout.addWidget(QLabel("Tolerances:"), 1, 2)
    ast_tol_h = QHBoxLayout()
    owner.spin_ast_bar_tol = QSpinBox()
    owner.spin_ast_bar_tol.setRange(0, 255)
    owner.spin_ast_bar_tol.setValue(getattr(config, "ASTRAEUS_BAR_TOLERANCE", 10))
    owner.spin_ast_bar_tol.valueChanged.connect(owner.update_astraeus_config)
    ast_tol_h.addWidget(owner.spin_ast_bar_tol)
    owner.spin_ast_fish_tol = QSpinBox()
    owner.spin_ast_fish_tol.setRange(0, 255)
    owner.spin_ast_fish_tol.setValue(getattr(config, "ASTRAEUS_FISH_TOLERANCE", 20))
    owner.spin_ast_fish_tol.valueChanged.connect(owner.update_astraeus_config)
    ast_tol_h.addWidget(owner.spin_ast_fish_tol)
    ast_layout.addLayout(ast_tol_h, 1, 3)

    parent_layout.addWidget(owner.astraeus_group)
    owner.astraeus_group.setVisible(resolve_rod_name(owner.worker.special_rod) == "Astraeus Serenade")

    # 4. Bellona's Waraxe
    owner.bellona_group = _make_box()
    bel_layout = QVBoxLayout(owner.bellona_group)
    bel_layout.setContentsMargins(10, 8, 10, 8)
    lbl_bel_info = QLabel(
        "<span style='color:#94a3b8; font-size:11px;'>"
        "<b>Dual-Bar Reeling:</b> Side 1 uses Left Click, Side 2 uses Right Click "
        "(90% screen width, adaptive luminance profiling)."
        "</span>"
    )
    lbl_bel_info.setWordWrap(True)
    bel_layout.addWidget(lbl_bel_info)
    parent_layout.addWidget(owner.bellona_group)
    owner.bellona_group.setVisible(resolve_rod_name(owner.worker.special_rod) == "Bellona's Waraxe")

    # 5. Black Fairy
    owner.fairy_group = _make_box()
    fairy_layout = QGridLayout(owner.fairy_group)
    fairy_layout.setContentsMargins(10, 8, 10, 8)
    fairy_layout.setSpacing(6)

    fairy_layout.addWidget(QLabel("Ability Key:"), 0, 0)
    owner.combo_fairy_key = QComboBox()
    owner.combo_fairy_key.addItems(["Shift", "Space"])
    if "space" in getattr(config, "FAIRY_KEY", "shift").lower():
        owner.combo_fairy_key.setCurrentText("Space")
    else:
        owner.combo_fairy_key.setCurrentText("Shift")
    owner.combo_fairy_key.currentIndexChanged.connect(owner.update_fairy_config)
    fairy_layout.addWidget(owner.combo_fairy_key, 0, 1)

    fairy_layout.addWidget(QLabel("Key Timing (ms):"), 0, 2)
    owner.spin_fairy_key_ms = QSpinBox()
    owner.spin_fairy_key_ms.setRange(-500, 500)
    owner.spin_fairy_key_ms.setValue(getattr(config, "FAIRY_KEY_MS", 0))
    owner.spin_fairy_key_ms.valueChanged.connect(owner.update_fairy_config)
    fairy_layout.addWidget(owner.spin_fairy_key_ms, 0, 3)

    parent_layout.addWidget(owner.fairy_group)
    owner.fairy_group.setVisible(resolve_rod_name(owner.worker.special_rod) == "Black Fairy")

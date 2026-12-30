"""
Custom reusable PyQt5 widgets and rod-tuning sub-panels for FischFlow GUI.
"""

import re

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF, QValidator
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fischflow.core import config
from fischflow.core.controller import FAIRY_KEY_PRESETS, format_fairy_key
from fischflow.core.rods import get_rod_profile, resolve_rod_name


class LiveBarWidget(QWidget):
    """Real-time minimalist minigame bar & target visualizer."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(38)
        self.setMaximumHeight(42)
        self.bar_left = -1
        self.bar_right = -1
        self.fish_x = -1
        self.target_x = -1
        self.special_rod = "None"
        self.db_progress = -1.0
        self.db_inverted = False
        self.frame_width = config.BAR_WIDTH
        self.is_bellona = False
        self.is_fairy = False
        self.is_stellarwave = False
        self.fairy_active = False
        self.stellar_zodiac = False
        self.stellar_lit = 0
        self.stellar_sign = ""
        self.needle_x = None
        self.star_x = None
        self.star_y = None
        self.fairy_done = 0
        self.fairy_key = format_fairy_key(getattr(config, "FAIRY_KEY", "shift")).upper()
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
        self.special_rod = info.get("special_rod", "None")
        self.db_progress = info.get("progress", -1.0)
        self.db_inverted = bool(info.get("inverted", False))
        self.frame_width = info.get("frame_width", config.BAR_WIDTH)

        profile = get_rod_profile(self.special_rod)
        self.is_fairy = profile.is_fairy
        self.is_stellarwave = profile.is_stellarwave
        self.stellar_zodiac = bool(info.get("zodiac_active", False))
        self.stellar_lit = int(info.get("lit_count", 0))
        self.stellar_sign = str(info.get("target_sign", ""))
        self.fairy_active = info.get("fairy_active", False)
        self.needle_x = info.get("needle_x", None)
        self.star_x = info.get("star_x", None)
        self.star_y = info.get("star_y", None)
        self.fairy_done = info.get("fairy_done", 0)
        self.fairy_key = format_fairy_key(info.get("fairy_key", getattr(config, "FAIRY_KEY", "shift"))).upper()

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

        painter.setBrush(QBrush(QColor("#141414")))
        painter.setPen(QPen(QColor("#2c2c2c"), 1.0))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6, 6)

        painter.setPen(QPen(QColor(255, 255, 255, 18), 1))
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
                painter.setPen(QColor("#8a8a8a"))
                painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "Waiting for minigame")
            else:
                painter.setPen(QColor("#e6e6e6"))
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
            col = QColor("#e1bdfb") if profile.is_astraeus else (QColor("#fbbf24") if profile.is_tryhard else QColor("#f43f5e"))
            painter.setBrush(QBrush(col))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(fx - 2, 3, 4, h - 6, 1.5, 1.5)

        painter.setFont(QFont("Monospace", 8))
        if self.bar_left < 0 and self.fish_x < 0:
            painter.setPen(QColor("#8a8a8a"))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "Waiting for minigame")
        elif self.is_fairy:
            k_lbl = getattr(self, "fairy_key", "SHIFT")
            if self.fairy_done == 1:
                status_text, col = f"Black Fairy: {k_lbl} ACTUATED", "#e6e6e6"
            elif self.fairy_done == 2:
                status_text, col = "Black Fairy: Stopped", "#e0a030"
            elif self.fairy_done == 3:
                status_text, col = "Black Fairy: Window Missed", "#e5534b"
            elif self.fairy_active:
                n_str = f"{round(self.needle_x, 1)}" if self.needle_x is not None else "?"
                status_text, col = f"Needle [{n_str}] ({k_lbl})", "#e0a030"
            else:
                status_text, col = f"Fairy Ready ({k_lbl})", "#8a8a8a"
            painter.setPen(QColor(col))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, status_text)
        elif profile.is_dreambreaker:
            prog_str = f"{round(self.db_progress * 100)}%" if self.db_progress >= 0 else "?"
            mode_str = "INVERTED" if self.db_inverted else "Normal"
            painter.setPen(QColor("#f43f5e" if self.db_inverted else "#c4b5fd"))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, f"Dreambreaker · {mode_str} · {prog_str}")
        elif self.is_stellarwave and self.stellar_zodiac:
            sign_txt = f" -> {self.stellar_sign}" if self.stellar_sign else ""
            painter.setPen(QColor("#c4b5fd"))
            painter.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignCenter,
                f"Stellarwave · Zodiac {self.stellar_lit}/12{sign_txt}",
            )


class GroupedSpinBox(QSpinBox):
    """QSpinBox displaying thousands separators while accepting '.', ',', or plain digits."""

    def validate(self, text: str, pos: int):
        stripped = (text or "").strip()
        special = self.specialValueText()
        if not stripped or (special and stripped == special):
            return (QValidator.Acceptable, text, pos)
        if not re.fullmatch(r"[\d.,\s]+", stripped):
            return (QValidator.Invalid, text, pos)
        digits = re.sub(r"\D", "", stripped)
        if not digits:
            return (QValidator.Intermediate, text, pos)
        val = int(digits)
        if val > self.maximum():
            return (QValidator.Invalid, text, pos)
        if val < self.minimum():
            return (QValidator.Intermediate, text, pos)
        return (QValidator.Acceptable, text, pos)

    def valueFromText(self, text: str) -> int:
        digits = re.sub(r"\D", "", text or "")
        if not digits:
            return self.minimum()
        return max(self.minimum(), min(self.maximum(), int(digits)))

    def textFromValue(self, value: int) -> str:
        return f"{int(value):,}"


def build_stat_item(parent_layout, title: str, value: str, value_color: str = "#e6e6e6") -> QLabel:
    """Create a borderless inline stat readout (`Title  Value`) for the single-line telemetry row."""
    row = QHBoxLayout()
    row.setSpacing(6)
    row.setContentsMargins(0, 0, 0, 0)
    lbl_t = QLabel(title)
    lbl_t.setStyleSheet("color:#8a8a8a; font-size:11px; font-weight:600;")
    lbl_v = QLabel(value)
    lbl_v.setStyleSheet(f"color:{value_color}; font-size:13px; font-weight:700; font-family:'Monospace';")
    row.addWidget(lbl_t)
    row.addWidget(lbl_v)
    parent_layout.addLayout(row)
    return lbl_v


def attach_rod_tuning_panels(owner, parent_layout):
    """
    Build rod-specific calibration panels inside a QStackedWidget so the area
    automatically matches the tallest active rod panel without hardcoded pixels.
    """
    def _make_box():
        f = QFrame()
        f.setObjectName("tuning_box")
        return f

    stack = QStackedWidget()

    owner.rod_tuning_placeholder = _make_box()
    ph_lay = QVBoxLayout(owner.rod_tuning_placeholder)
    ph_lay.setContentsMargins(2, 6, 2, 0)
    lbl_ph = QLabel(
        "<span style='color:#8a8a8a; font-size:11px;'>"
        "No extra calibration needed for this rod."
        "</span>"
    )
    lbl_ph.setWordWrap(True)
    ph_lay.addWidget(lbl_ph)
    ph_lay.addStretch()
    stack.addWidget(owner.rod_tuning_placeholder)

    # 1. Tryhard Rod (compact 3 rows without clipping labels or inputs)
    owner.tryhard_group = _make_box()
    try_layout = QGridLayout(owner.tryhard_group)
    try_layout.setContentsMargins(2, 6, 2, 0)
    try_layout.setHorizontalSpacing(8)
    try_layout.setVerticalSpacing(6)
    try_layout.setColumnStretch(1, 1)

    try_layout.addWidget(QLabel("Bar Colors:"), 0, 0, Qt.AlignVCenter)
    owner.txt_try_bar_col = QLineEdit(getattr(config, "TRYHARD_BAR_COLORS", ""))
    owner.txt_try_bar_col.setPlaceholderText("e.g. 0x9E0406, 0x37080C")
    owner.txt_try_bar_col.textChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.txt_try_bar_col, 0, 1)

    try_layout.addWidget(QLabel("Tol:"), 0, 2, Qt.AlignVCenter)
    owner.spin_try_bar_tol = QSpinBox()
    owner.spin_try_bar_tol.setRange(0, 255)
    owner.spin_try_bar_tol.setMaximumWidth(64)
    owner.spin_try_bar_tol.setValue(getattr(config, "TRYHARD_BAR_TOLERANCE", 20))
    owner.spin_try_bar_tol.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_bar_tol, 0, 3)

    try_layout.addWidget(QLabel("Fish Colors:"), 1, 0, Qt.AlignVCenter)
    owner.txt_try_fish_col = QLineEdit(getattr(config, "TRYHARD_FISH_COLORS", ""))
    owner.txt_try_fish_col.setPlaceholderText("e.g. 0x30070C")
    owner.txt_try_fish_col.textChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.txt_try_fish_col, 1, 1)

    try_layout.addWidget(QLabel("Tol:"), 1, 2, Qt.AlignVCenter)
    owner.spin_try_fish_tol = QSpinBox()
    owner.spin_try_fish_tol.setRange(0, 255)
    owner.spin_try_fish_tol.setMaximumWidth(64)
    owner.spin_try_fish_tol.setValue(getattr(config, "TRYHARD_FISH_TOLERANCE", 14))
    owner.spin_try_fish_tol.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_fish_tol, 1, 3)

    try_layout.addWidget(QLabel("Track Colors:"), 2, 0, Qt.AlignVCenter)
    owner.txt_try_track_col = QLineEdit(getattr(config, "TRYHARD_TRACK_COLORS", ""))
    owner.txt_try_track_col.setPlaceholderText("e.g. 0x1F121A")
    owner.txt_try_track_col.textChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.txt_try_track_col, 2, 1)

    try_layout.addWidget(QLabel("Tol:"), 2, 2, Qt.AlignVCenter)
    owner.spin_try_track_tol = QSpinBox()
    owner.spin_try_track_tol.setRange(0, 255)
    owner.spin_try_track_tol.setMaximumWidth(64)
    owner.spin_try_track_tol.setValue(getattr(config, "TRYHARD_TRACK_TOLERANCE", 20))
    owner.spin_try_track_tol.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_track_tol, 2, 3)

    try_layout.addWidget(QLabel("Stop:"), 2, 4, Qt.AlignVCenter)
    owner.spin_try_stopping = QDoubleSpinBox()
    owner.spin_try_stopping.setRange(1.0, 10.0)
    owner.spin_try_stopping.setSingleStep(0.2)
    owner.spin_try_stopping.setMaximumWidth(68)
    owner.spin_try_stopping.setValue(getattr(config, "TRYHARD_STOPPING_DISTANCE_MULTIPLIER", 3.0))
    owner.spin_try_stopping.valueChanged.connect(owner.update_tryhard_config)
    try_layout.addWidget(owner.spin_try_stopping, 2, 5)

    stack.addWidget(owner.tryhard_group)

    # 2. Astraeus Serenade
    owner.astraeus_group = _make_box()
    ast_wrap = QVBoxLayout(owner.astraeus_group)
    ast_wrap.setContentsMargins(2, 6, 2, 0)
    ast_wrap.setSpacing(0)
    ast_layout = QGridLayout()
    ast_layout.setHorizontalSpacing(8)
    ast_layout.setVerticalSpacing(6)

    ast_layout.addWidget(QLabel("Left (Gold):"), 0, 0, Qt.AlignVCenter)
    ast_left_h = QHBoxLayout()
    owner.txt_ast_left_col = QLineEdit(getattr(config, "ASTRAEUS_BAR_LEFT_COLORS", "0xD8C55B, 0xCCC19A"))
    owner.txt_ast_left_col.textChanged.connect(owner.update_astraeus_config)
    ast_left_h.addWidget(owner.txt_ast_left_col)
    owner.lbl_ast_left_swatch = QLabel()
    owner.lbl_ast_left_swatch.setFixedSize(22, 20)
    owner.lbl_ast_left_swatch.setStyleSheet("background-color: #D8C55B; border: 1px solid #343434; border-radius: 4px;")
    ast_left_h.addWidget(owner.lbl_ast_left_swatch)
    ast_layout.addLayout(ast_left_h, 0, 1)

    ast_layout.addWidget(QLabel("Right (Purple):"), 0, 2, Qt.AlignVCenter)
    ast_right_h = QHBoxLayout()
    owner.txt_ast_right_col = QLineEdit(getattr(config, "ASTRAEUS_BAR_RIGHT_COLORS", "0x9E59FF, 0x845AC0"))
    owner.txt_ast_right_col.textChanged.connect(owner.update_astraeus_config)
    ast_right_h.addWidget(owner.txt_ast_right_col)
    owner.lbl_ast_right_swatch = QLabel()
    owner.lbl_ast_right_swatch.setFixedSize(22, 20)
    owner.lbl_ast_right_swatch.setStyleSheet("background-color: #9E59FF; border: 1px solid #343434; border-radius: 4px;")
    ast_right_h.addWidget(owner.lbl_ast_right_swatch)
    ast_layout.addLayout(ast_right_h, 0, 3)

    ast_layout.addWidget(QLabel("Fish Color:"), 1, 0, Qt.AlignVCenter)
    ast_fish_h = QHBoxLayout()
    owner.txt_ast_fish_col = QLineEdit(getattr(config, "ASTRAEUS_FISH_COLORS", "0x98816E, 0x8C7A7E, 0x434B5B"))
    owner.txt_ast_fish_col.textChanged.connect(owner.update_astraeus_config)
    ast_fish_h.addWidget(owner.txt_ast_fish_col)
    owner.lbl_ast_fish_swatch = QLabel()
    owner.lbl_ast_fish_swatch.setFixedSize(22, 20)
    owner.lbl_ast_fish_swatch.setStyleSheet("background-color: #98816E; border: 1px solid #343434; border-radius: 4px;")
    ast_fish_h.addWidget(owner.lbl_ast_fish_swatch)
    ast_layout.addLayout(ast_fish_h, 1, 1)

    ast_layout.addWidget(QLabel("Tolerances:"), 1, 2, Qt.AlignVCenter)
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
    ast_wrap.addLayout(ast_layout)
    ast_wrap.addStretch()
    stack.addWidget(owner.astraeus_group)

    # 3. Bellona's Waraxe
    owner.bellona_group = _make_box()
    bel_layout = QVBoxLayout(owner.bellona_group)
    bel_layout.setContentsMargins(2, 6, 2, 0)
    lbl_bel_info = QLabel(
        "<span style='color:#8a8a8a; font-size:11px;'>"
        "<b style='color:#e6e6e6;'>Dual-Bar Reeling:</b> Side 1 uses Left Click, Side 2 uses Right Click "
        "(90% screen width, adaptive luminance profiling)."
        "</span>"
    )
    lbl_bel_info.setWordWrap(True)
    bel_layout.addWidget(lbl_bel_info)
    bel_layout.addStretch()
    stack.addWidget(owner.bellona_group)

    # 4. Black Fairy
    owner.fairy_group = _make_box()
    fairy_wrap = QVBoxLayout(owner.fairy_group)
    fairy_wrap.setContentsMargins(2, 6, 2, 0)
    fairy_wrap.setSpacing(0)
    fairy_layout = QGridLayout()
    fairy_layout.setHorizontalSpacing(8)
    fairy_layout.setVerticalSpacing(6)

    fairy_layout.addWidget(QLabel("Ability Key:"), 0, 0, Qt.AlignVCenter)
    fairy_key_h = QHBoxLayout()
    fairy_key_h.setSpacing(6)
    owner.combo_fairy_key = QComboBox()
    owner.combo_fairy_key.setEditable(True)
    owner.combo_fairy_key.setInsertPolicy(QComboBox.NoInsert)
    owner.combo_fairy_key.addItems(list(FAIRY_KEY_PRESETS))
    cur_fairy_label = format_fairy_key(getattr(config, "FAIRY_KEY", "shift"))
    if owner.combo_fairy_key.findText(cur_fairy_label, Qt.MatchFixedString) < 0:
        owner.combo_fairy_key.addItem(cur_fairy_label)
    owner.combo_fairy_key.setCurrentText(cur_fairy_label)
    owner.combo_fairy_key.setToolTip("Choose a preset, type any custom key (e.g. E, Ctrl, F1), or click Bind Key")
    owner.combo_fairy_key.currentIndexChanged.connect(owner.update_fairy_config)
    owner.combo_fairy_key.currentTextChanged.connect(owner.on_fairy_key_text_changed)
    owner.combo_fairy_key.lineEdit().editingFinished.connect(owner.on_fairy_key_editing_finished)
    fairy_key_h.addWidget(owner.combo_fairy_key, 1)

    owner.btn_bind_fairy_key = QPushButton("Bind Key")
    owner.btn_bind_fairy_key.setObjectName("btn_ghost")
    owner.btn_bind_fairy_key.setToolTip("Click then press any keyboard key to bind Black Fairy ability (Esc cancels)")
    owner.btn_bind_fairy_key.clicked.connect(owner.toggle_fairy_key_capture)
    fairy_key_h.addWidget(owner.btn_bind_fairy_key)
    fairy_layout.addLayout(fairy_key_h, 0, 1, 1, 3)

    fairy_layout.addWidget(QLabel("Key Timing (ms):"), 1, 0, Qt.AlignVCenter)
    owner.spin_fairy_key_ms = QSpinBox()
    owner.spin_fairy_key_ms.setRange(-500, 500)
    owner.spin_fairy_key_ms.setValue(getattr(config, "FAIRY_KEY_MS", 0))
    owner.spin_fairy_key_ms.valueChanged.connect(owner.update_fairy_config)
    fairy_layout.addWidget(owner.spin_fairy_key_ms, 1, 1)
    lbl_fairy_hint = QLabel("<span style='color:#8a8a8a; font-size:11px;'>+ms = fire earlier</span>")
    fairy_layout.addWidget(lbl_fairy_hint, 1, 2, 1, 2, Qt.AlignVCenter)
    fairy_wrap.addLayout(fairy_layout)
    fairy_wrap.addStretch()
    stack.addWidget(owner.fairy_group)

    # 5. Stellarwave Melody
    owner.stellarwave_group = _make_box()
    stellar_wrap = QVBoxLayout(owner.stellarwave_group)
    stellar_wrap.setContentsMargins(2, 6, 2, 0)
    stellar_wrap.setSpacing(6)

    stellar_row = QHBoxLayout()
    stellar_row.setSpacing(12)
    owner.chk_stellar_click_signs = QCheckBox("Auto-Click Zodiac Signs")
    owner.chk_stellar_click_signs.setChecked(getattr(config, "STELLARWAVE_CLICK_SIGNS", True))
    owner.chk_stellar_click_signs.setToolTip("Automatically click the 12 overhead Zodiac signs during the Zodiac Wheel minigame")
    owner.chk_stellar_click_signs.stateChanged.connect(owner.update_stellarwave_config)
    stellar_row.addWidget(owner.chk_stellar_click_signs)

    stellar_row.addStretch()
    stellar_row.addWidget(QLabel("Stop Mult:"))
    owner.spin_stellar_stopping = QDoubleSpinBox()
    owner.spin_stellar_stopping.setRange(1.0, 10.0)
    owner.spin_stellar_stopping.setSingleStep(0.2)
    owner.spin_stellar_stopping.setMaximumWidth(68)
    owner.spin_stellar_stopping.setValue(getattr(config, "STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER", 3.0))
    owner.spin_stellar_stopping.valueChanged.connect(owner.update_stellarwave_config)
    stellar_row.addWidget(owner.spin_stellar_stopping)
    stellar_wrap.addLayout(stellar_row)

    lbl_stellar_info = QLabel(
        "<span style='color:#8a8a8a; font-size:11px;'>"
        "Tracks the icy needle &amp; orange note head, and clicks the 12 Zodiac signs in chronological order during Zodiac Wheel."
        "</span>"
    )
    lbl_stellar_info.setWordWrap(True)
    stellar_wrap.addWidget(lbl_stellar_info)
    stellar_wrap.addStretch()
    stack.addWidget(owner.stellarwave_group)

    # 6. Santa's Wishkeeper
    owner.wishkeeper_group = _make_box()
    wk_wrap = QVBoxLayout(owner.wishkeeper_group)
    wk_wrap.setContentsMargins(2, 6, 2, 0)
    wk_wrap.setSpacing(6)

    wk_row = QHBoxLayout()
    wk_row.setSpacing(8)
    owner.chk_wk_collect_gifts = QCheckBox("Gift Charge Burst")
    owner.chk_wk_collect_gifts.setChecked(getattr(config, "WISHKEEPER_COLLECT_GIFTS", True))
    owner.chk_wk_collect_gifts.setToolTip(
        "ON = Hold briefly to spawn more presents safely. "
        "OFF = Smooth Mode (normal fast clicking, still catches falling gifts)."
    )
    owner.chk_wk_collect_gifts.stateChanged.connect(owner.update_wishkeeper_config)
    wk_row.addWidget(owner.chk_wk_collect_gifts)

    wk_row.addStretch()
    wk_row.addWidget(QLabel("Charge (s):"))
    owner.spin_wk_hold_s = QDoubleSpinBox()
    owner.spin_wk_hold_s.setRange(0.52, 3.55)
    owner.spin_wk_hold_s.setSingleStep(0.10)
    owner.spin_wk_hold_s.setMinimumWidth(82)
    owner.spin_wk_hold_s.setMaximumWidth(92)
    owner.spin_wk_hold_s.setValue(getattr(config, "WISHKEEPER_GIFT_HOLD_S", 0.75))
    owner.spin_wk_hold_s.setToolTip("Max safe burst hold (~0.5s per present; 0.75s default, 3.5s = 7 gifts)")
    owner.spin_wk_hold_s.valueChanged.connect(owner.update_wishkeeper_config)
    wk_row.addWidget(owner.spin_wk_hold_s)

    wk_row.addWidget(QLabel("Stop:"))
    owner.spin_wk_stopping = QDoubleSpinBox()
    owner.spin_wk_stopping.setRange(1.0, 10.0)
    owner.spin_wk_stopping.setSingleStep(0.2)
    owner.spin_wk_stopping.setMinimumWidth(82)
    owner.spin_wk_stopping.setMaximumWidth(92)
    owner.spin_wk_stopping.setValue(getattr(config, "WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER", 2.6))
    owner.spin_wk_stopping.valueChanged.connect(owner.update_wishkeeper_config)
    wk_row.addWidget(owner.spin_wk_stopping)
    wk_wrap.addLayout(wk_row)

    lbl_wk_info = QLabel(
        "<span style='color:#8a8a8a; font-size:11px;'>"
        "<b style='color:#d0d0d0;'>ON:</b> short safe holds for more presents. "
        "<b style='color:#d0d0d0;'>OFF (Smooth Mode):</b> normal fast clicking &mdash; steadier bar, still catches falling gifts."
        "</span>"
    )
    lbl_wk_info.setWordWrap(True)
    wk_wrap.addWidget(lbl_wk_info)
    wk_wrap.addStretch()
    stack.addWidget(owner.wishkeeper_group)

    # 7. Requiem
    owner.requiem_group = _make_box()
    req_wrap = QVBoxLayout(owner.requiem_group)
    req_wrap.setContentsMargins(2, 6, 2, 0)
    req_wrap.setSpacing(6)

    req_row = QHBoxLayout()
    req_row.setSpacing(8)
    owner.chk_req_rhythm_tap = QCheckBox("Rhythm Boost (+5%/edge)")
    owner.chk_req_rhythm_tap.setChecked(getattr(config, "REQUIEM_RHYTHM_TAP", True))
    owner.chk_req_rhythm_tap.setToolTip(
        "ON = Steady rhythm taps while centered to trigger +5% (+2% if progress-locked) per press/release safely. "
        "OFF = Pursuit tracking only (still enforces Min Delay)."
    )
    owner.chk_req_rhythm_tap.stateChanged.connect(owner.update_requiem_config)
    req_row.addWidget(owner.chk_req_rhythm_tap)

    req_row.addStretch()
    req_row.addWidget(QLabel("Delay (ms):"))
    owner.spin_req_delay_ms = QSpinBox()
    owner.spin_req_delay_ms.setRange(150, 350)
    owner.spin_req_delay_ms.setSingleStep(5)
    owner.spin_req_delay_ms.setMinimumWidth(82)
    owner.spin_req_delay_ms.setMaximumWidth(92)
    owner.spin_req_delay_ms.setValue(getattr(config, "REQUIEM_ACTION_DELAY_MS", 180))
    owner.spin_req_delay_ms.setToolTip("Minimum ms between press and release to prevent snapping the reel (default 180ms)")
    owner.spin_req_delay_ms.valueChanged.connect(owner.update_requiem_config)
    req_row.addWidget(owner.spin_req_delay_ms)

    req_row.addWidget(QLabel("Stop:"))
    owner.spin_req_stopping = QDoubleSpinBox()
    owner.spin_req_stopping.setRange(1.0, 10.0)
    owner.spin_req_stopping.setSingleStep(0.2)
    owner.spin_req_stopping.setMinimumWidth(82)
    owner.spin_req_stopping.setMaximumWidth(92)
    owner.spin_req_stopping.setValue(getattr(config, "REQUIEM_STOPPING_DISTANCE_MULTIPLIER", 2.5))
    owner.spin_req_stopping.valueChanged.connect(owner.update_requiem_config)
    req_row.addWidget(owner.spin_req_stopping)
    req_wrap.addLayout(req_row)

    lbl_req_info = QLabel(
        "<span style='color:#8a8a8a; font-size:11px;'>"
        "<b style='color:#d0d0d0;'>Anti-Snap Guard:</b> limits press/release speed by Delay (ms) while tracking the emerald bar &amp; pulsing progress."
        "</span>"
    )
    lbl_req_info.setWordWrap(True)
    req_wrap.addWidget(lbl_req_info)
    req_wrap.addStretch()
    stack.addWidget(owner.requiem_group)

    owner.rod_tuning_slot = stack
    parent_layout.addWidget(stack)

    rod_page_map = {
        "Tryhard Rod": owner.tryhard_group,
        "Astraeus Serenade": owner.astraeus_group,
        "Bellona's Waraxe": owner.bellona_group,
        "Black Fairy": owner.fairy_group,
        "Stellarwave Melody": owner.stellarwave_group,
        "Santa's Wishkeeper": owner.wishkeeper_group,
        "Requiem": owner.requiem_group,
    }
    stack.setCurrentWidget(rod_page_map.get(resolve_rod_name(owner.worker.special_rod), owner.rod_tuning_placeholder))

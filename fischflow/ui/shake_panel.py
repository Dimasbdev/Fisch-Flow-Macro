"""
Auto Shake UI panel builder and config-sync helpers for MainWindow.
Lets users fish manually while automating Enter-spam shaking via UI Navigation (`\\`).
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fischflow.core import config
from fischflow.ui.widgets import build_stat_item


def build_shake_panel(win) -> QWidget:
    """Create the Auto Shake mode page and attach its widgets onto `win`."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(10)

    # ── 1. Shake Monitor Card ───────────────────────────────────────────────
    mon_card = win._make_card()
    m_lay = QVBoxLayout(mon_card)
    m_lay.setContentsMargins(12, 10, 12, 10)
    m_lay.setSpacing(8)

    m_hdr = QHBoxLayout()
    lbl_mon = QLabel("SHAKE MONITOR")
    lbl_mon.setObjectName("section_title")
    m_hdr.addWidget(lbl_mon)
    m_hdr.addStretch()
    win.lbl_shake_state = QLabel("")
    win.lbl_shake_state.setStyleSheet("color:#8a8a8a; font-family:'Monospace'; font-size:11px;")
    m_hdr.addWidget(win.lbl_shake_state)
    m_lay.addLayout(m_hdr)

    win.lbl_shake_status = QLabel("Waiting to start...")
    win.lbl_shake_status.setStyleSheet(
        "background-color:#141414; color:#e6e6e6; border:1px solid #2b2b2b;"
        "border-radius:6px; padding:8px 10px; font-family:'Monospace'; font-size:12px;"
    )
    m_lay.addWidget(win.lbl_shake_status)

    stat_row = QHBoxLayout()
    stat_row.setSpacing(22)
    stat_row.setContentsMargins(2, 2, 2, 0)
    win.lbl_shake_bites = build_stat_item(stat_row, "Bites", "0", "#e6e6e6")
    win.lbl_shake_presses = build_stat_item(stat_row, "Enters", "0", "#e6e6e6")
    win.lbl_shake_rod = build_stat_item(
        stat_row, "Rod", getattr(config, "SPECIAL_ROD", "None"), "#8a8a8a"
    )
    stat_row.addStretch()
    m_lay.addLayout(stat_row)
    lay.addWidget(mon_card)

    # ── 2. Auto Shake Settings Card ─────────────────────────────────────────
    cfg_card = win._make_card()
    c_lay = QVBoxLayout(cfg_card)
    c_lay.setContentsMargins(12, 10, 12, 10)
    c_lay.setSpacing(10)

    lbl_cfg = QLabel("AUTO SHAKE SETTINGS")
    lbl_cfg.setObjectName("section_title")
    c_lay.addWidget(lbl_cfg)

    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(8)
    grid.setColumnStretch(1, 1)
    grid.setColumnMinimumWidth(2, 12)
    grid.setColumnStretch(4, 1)

    grid.addWidget(QLabel("Shake Interval (ms)"), 0, 0, Qt.AlignVCenter)
    win.spin_shake_interval = QSpinBox()
    win.spin_shake_interval.setRange(5, 500)
    win.spin_shake_interval.setSingleStep(5)
    win.spin_shake_interval.setValue(int(getattr(config, "SHAKE_ONLY_INTERVAL_MS", 15) or 15))
    win.spin_shake_interval.valueChanged.connect(lambda: on_shake_config_changed(win))
    grid.addWidget(win.spin_shake_interval, 0, 1)

    grid.addWidget(QLabel("Resume Delay (s)"), 0, 3, Qt.AlignVCenter)
    win.spin_shake_resume = QDoubleSpinBox()
    win.spin_shake_resume.setRange(0.0, 10.0)
    win.spin_shake_resume.setSingleStep(0.25)
    win.spin_shake_resume.setSpecialValueText("Off (Instant)")
    win.spin_shake_resume.setValue(float(getattr(config, "SHAKE_ONLY_RESUME_DELAY", 0.0) or 0.0))
    win.spin_shake_resume.valueChanged.connect(lambda: on_shake_config_changed(win))
    grid.addWidget(win.spin_shake_resume, 0, 4)

    c_lay.addLayout(grid)

    win.chk_shake_pause_on_bite = QCheckBox("Auto-pause when fish bites (1 shake per F5 press)")
    win.chk_shake_pause_on_bite.setChecked(bool(getattr(config, "SHAKE_ONLY_PAUSE_ON_BITE", False)))
    win.chk_shake_pause_on_bite.stateChanged.connect(lambda: on_shake_config_changed(win))
    c_lay.addWidget(win.chk_shake_pause_on_bite)

    win.chk_shake_send_backslash = QCheckBox("Auto-press \\ (UI Navigation) on Start")
    win.chk_shake_send_backslash.setChecked(bool(getattr(config, "SHAKE_ONLY_SEND_BACKSLASH", False)))
    win.chk_shake_send_backslash.stateChanged.connect(lambda: on_shake_config_changed(win))
    c_lay.addWidget(win.chk_shake_send_backslash)

    lbl_tip = QLabel(
        "You cast and play the reeling minigame manually. Enter spam pauses automatically "
        "once the fishing bar appears (uses the Rod Profile selected in the Fishing tab)."
    )
    lbl_tip.setObjectName("muted")
    lbl_tip.setWordWrap(True)
    c_lay.addWidget(lbl_tip)

    btn_row = QHBoxLayout()
    btn_row.setSpacing(8)
    btn_save = QPushButton("Save Settings")
    btn_save.setObjectName("btn_ghost")
    btn_save.clicked.connect(win.save_user_settings)
    btn_row.addWidget(btn_save)

    btn_reset = QPushButton("Reset Defaults")
    btn_reset.setObjectName("btn_ghost")
    btn_reset.clicked.connect(win.reset_user_settings)
    btn_row.addWidget(btn_reset)
    btn_row.addStretch()
    c_lay.addLayout(btn_row)

    lay.addWidget(cfg_card)
    lay.addStretch()
    return page


def on_shake_config_changed(win) -> None:
    if not hasattr(win, "spin_shake_interval"):
        return
    config.SHAKE_ONLY_INTERVAL_MS = win.spin_shake_interval.value()
    config.SHAKE_ONLY_RESUME_DELAY = win.spin_shake_resume.value()
    config.SHAKE_ONLY_PAUSE_ON_BITE = win.chk_shake_pause_on_bite.isChecked()
    config.SHAKE_ONLY_SEND_BACKSLASH = win.chk_shake_send_backslash.isChecked()


def sync_shake_widgets_from_config(win) -> None:
    """Sync Auto Shake UI controls from current `config`."""
    if not hasattr(win, "spin_shake_interval"):
        return
    widgets = [
        win.spin_shake_interval,
        win.spin_shake_resume,
        win.chk_shake_pause_on_bite,
        win.chk_shake_send_backslash,
    ]
    for w in widgets:
        w.blockSignals(True)
    try:
        win.spin_shake_interval.setValue(int(getattr(config, "SHAKE_ONLY_INTERVAL_MS", 15) or 15))
        win.spin_shake_resume.setValue(float(getattr(config, "SHAKE_ONLY_RESUME_DELAY", 0.0) or 0.0))
        win.chk_shake_pause_on_bite.setChecked(bool(getattr(config, "SHAKE_ONLY_PAUSE_ON_BITE", False)))
        win.chk_shake_send_backslash.setChecked(bool(getattr(config, "SHAKE_ONLY_SEND_BACKSLASH", False)))
    finally:
        for w in widgets:
            w.blockSignals(False)
    if hasattr(win, "lbl_shake_rod"):
        win.lbl_shake_rod.setText(str(getattr(config, "SPECIAL_ROD", "None")))

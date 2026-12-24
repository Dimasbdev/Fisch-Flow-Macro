"""
Auto Appraise UI panel builder and config-sync helpers for MainWindow.
Keeps MainWindow readable while sharing the exact neutral dark + amber palette.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fischflow.core import config
from fischflow.ui.widgets import GroupedSpinBox, build_stat_item
from fischflow.vision.appraiser import (
    APPRAISABLE_MUTATIONS,
    inspect_target_mutations,
    parse_mutation_list,
)


def build_appraise_panel(win) -> QWidget:
    """Create the Auto Appraise mode page and attach its widgets onto `win`."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(10)

    # ── 1. Live Appraisal Monitor Card ──────────────────────────────────────
    mon_card = win._make_card()
    m_lay = QVBoxLayout(mon_card)
    m_lay.setContentsMargins(12, 10, 12, 10)
    m_lay.setSpacing(8)

    m_hdr = QHBoxLayout()
    lbl_mon = QLabel("APPRAISAL MONITOR")
    lbl_mon.setObjectName("section_title")
    m_hdr.addWidget(lbl_mon)
    m_hdr.addStretch()
    win.lbl_appraise_state = QLabel("")
    win.lbl_appraise_state.setStyleSheet("color:#8a8a8a; font-family:'Monospace'; font-size:11px;")
    m_hdr.addWidget(win.lbl_appraise_state)
    m_lay.addLayout(m_hdr)

    win.lbl_appraise_last = QLabel("Waiting for appraisal roll...")
    win.lbl_appraise_last.setStyleSheet(
        "background-color:#141414; color:#e6e6e6; border:1px solid #2b2b2b;"
        "border-radius:6px; padding:8px 10px; font-family:'Monospace'; font-size:12px;"
    )
    m_lay.addWidget(win.lbl_appraise_last)

    stat_row = QHBoxLayout()
    stat_row.setSpacing(22)
    stat_row.setContentsMargins(2, 2, 2, 0)
    init_cur = "S$" if str(getattr(config, "APPRAISE_NPC_MODE", "auto")).lower() == "shady" else "C$"
    win.lbl_app_rolls = build_stat_item(stat_row, "Rolls", "0", "#e6e6e6")
    win.lbl_app_spent = build_stat_item(stat_row, "Spent", f"0 {init_cur}", "#e6e6e6")
    win.lbl_app_next = build_stat_item(stat_row, "Next Roll", "--", "#e6e6e6")
    stat_row.addStretch()
    m_lay.addLayout(stat_row)
    lay.addWidget(mon_card)

    # ── 2. Target Mutations & Attributes Card ───────────────────────────────
    tgt_card = win._make_card()
    t_lay = QVBoxLayout(tgt_card)
    t_lay.setContentsMargins(12, 10, 12, 10)
    t_lay.setSpacing(8)

    lbl_tgt = QLabel("TARGET MUTATIONS & FILTERS")
    lbl_tgt.setObjectName("section_title")
    t_lay.addWidget(lbl_tgt)

    lbl_mut_hint = QLabel("Target mutations (comma-separated, stops when matched):")
    lbl_mut_hint.setObjectName("muted")
    t_lay.addWidget(lbl_mut_hint)

    win.txt_appraise_mutations = QLineEdit(getattr(config, "APPRAISE_TARGET_MUTATIONS", ""))
    win.txt_appraise_mutations.setPlaceholderText("e.g. Abyssal, Mythical  or  Any Mutation")
    win.txt_appraise_mutations.textChanged.connect(lambda: on_appraise_config_changed(win))
    t_lay.addWidget(win.txt_appraise_mutations)

    preset_row = QHBoxLayout()
    preset_row.setSpacing(6)
    win.combo_appraise_preset = QComboBox()
    win.combo_appraise_preset.addItem("Pick mutation to add...")
    for mut in APPRAISABLE_MUTATIONS:
        win.combo_appraise_preset.addItem(mut)
    win.combo_appraise_preset.activated.connect(lambda _idx: _add_selected_preset(win))
    preset_row.addWidget(win.combo_appraise_preset, 1)

    win.btn_appraise_clear_mut = QPushButton("Clear")
    win.btn_appraise_clear_mut.setObjectName("btn_ghost")
    win.btn_appraise_clear_mut.clicked.connect(lambda: win.txt_appraise_mutations.clear())
    preset_row.addWidget(win.btn_appraise_clear_mut)
    t_lay.addLayout(preset_row)

    win.lbl_appraise_warn = QLabel("")
    win.lbl_appraise_warn.setStyleSheet("color:#e0a030; font-size:11px;")
    win.lbl_appraise_warn.setWordWrap(True)
    win.lbl_appraise_warn.setVisible(False)
    t_lay.addWidget(win.lbl_appraise_warn)

    bonus_row = QHBoxLayout()
    bonus_row.setSpacing(18)
    win.chk_appraise_alpha = QCheckBox("Alpha")
    win.chk_appraise_alpha.setChecked(bool(getattr(config, "APPRAISE_REQUIRE_ALPHA", False)))
    win.chk_appraise_alpha.stateChanged.connect(lambda: on_appraise_config_changed(win))
    bonus_row.addWidget(win.chk_appraise_alpha)

    win.chk_appraise_shiny = QCheckBox("Shiny")
    win.chk_appraise_shiny.setChecked(bool(getattr(config, "APPRAISE_REQUIRE_SHINY", False)))
    win.chk_appraise_shiny.stateChanged.connect(lambda: on_appraise_config_changed(win))
    bonus_row.addWidget(win.chk_appraise_shiny)

    win.chk_appraise_sparkling = QCheckBox("Sparkling")
    win.chk_appraise_sparkling.setChecked(bool(getattr(config, "APPRAISE_REQUIRE_SPARKLING", False)))
    win.chk_appraise_sparkling.stateChanged.connect(lambda: on_appraise_config_changed(win))
    bonus_row.addWidget(win.chk_appraise_sparkling)
    bonus_row.addStretch()
    t_lay.addLayout(bonus_row)

    flt_grid = QGridLayout()
    flt_grid.setHorizontalSpacing(8)
    flt_grid.setVerticalSpacing(8)
    flt_grid.setColumnStretch(1, 1)
    flt_grid.setColumnMinimumWidth(2, 12)
    flt_grid.setColumnStretch(4, 1)

    flt_grid.addWidget(QLabel("Size Tag"), 0, 0, Qt.AlignVCenter)
    win.combo_appraise_size = QComboBox()
    win.combo_appraise_size.addItems(["Any", "Big or Giant", "Giant Only"])
    size_val = str(getattr(config, "APPRAISE_SIZE_MODE", "Any") or "Any")
    idx_s = win.combo_appraise_size.findText(size_val)
    if idx_s >= 0:
        win.combo_appraise_size.setCurrentIndex(idx_s)
    win.combo_appraise_size.currentIndexChanged.connect(lambda: on_appraise_config_changed(win))
    flt_grid.addWidget(win.combo_appraise_size, 0, 1)

    flt_grid.addWidget(QLabel("Min Weight (kg)"), 0, 3, Qt.AlignVCenter)
    win.spin_appraise_min_weight = QDoubleSpinBox()
    win.spin_appraise_min_weight.setRange(0.0, 1000000.0)
    win.spin_appraise_min_weight.setSingleStep(1.0)
    win.spin_appraise_min_weight.setDecimals(1)
    win.spin_appraise_min_weight.setSpecialValueText("Off")
    win.spin_appraise_min_weight.setValue(float(getattr(config, "APPRAISE_MIN_WEIGHT_KG", 0.0) or 0.0))
    win.spin_appraise_min_weight.valueChanged.connect(lambda: on_appraise_config_changed(win))
    flt_grid.addWidget(win.spin_appraise_min_weight, 0, 4)

    flt_grid.addWidget(QLabel("Stop When"), 1, 0, Qt.AlignVCenter)
    win.combo_appraise_match = QComboBox()
    win.combo_appraise_match.addItem("Any filter matches (1 is enough)", "any")
    win.combo_appraise_match.addItem("All active filters match together", "all")
    match_val = str(getattr(config, "APPRAISE_MATCH_MODE", "any") or "any").lower()
    win.combo_appraise_match.setCurrentIndex(1 if match_val == "all" else 0)
    win.combo_appraise_match.currentIndexChanged.connect(lambda: on_appraise_config_changed(win))
    flt_grid.addWidget(win.combo_appraise_match, 1, 1, 1, 4)

    t_lay.addLayout(flt_grid)
    lay.addWidget(tgt_card)

    # ── 3. Safety & Pacing Card ─────────────────────────────────────────────
    safe_card = win._make_card()
    s_lay = QVBoxLayout(safe_card)
    s_lay.setContentsMargins(12, 10, 12, 10)
    s_lay.setSpacing(8)

    lbl_safe = QLabel("APPRAISAL SAFETY & PACING")
    lbl_safe.setObjectName("section_title")
    s_lay.addWidget(lbl_safe)

    safe_grid = QGridLayout()
    safe_grid.setHorizontalSpacing(8)
    safe_grid.setVerticalSpacing(8)
    safe_grid.setColumnStretch(1, 1)
    safe_grid.setColumnMinimumWidth(2, 12)
    safe_grid.setColumnStretch(4, 1)

    safe_grid.addWidget(QLabel("Appraiser NPC"), 0, 0, Qt.AlignVCenter)
    win.combo_appraise_npc = QComboBox()
    win.combo_appraise_npc.addItem("Auto Detect (C$ / S$)", "auto")
    win.combo_appraise_npc.addItem("Standard / Drowned / Treasure (C$)", "standard")
    win.combo_appraise_npc.addItem("Shady Appraiser (S$)", "shady")
    npc_mode = str(getattr(config, "APPRAISE_NPC_MODE", "auto") or "auto").lower()
    idx_npc = win.combo_appraise_npc.findData(npc_mode)
    win.combo_appraise_npc.setCurrentIndex(idx_npc if idx_npc >= 0 else 0)
    win.combo_appraise_npc.currentIndexChanged.connect(lambda: on_appraise_config_changed(win))
    safe_grid.addWidget(win.combo_appraise_npc, 0, 1, 1, 4)

    safe_grid.addWidget(QLabel("Max Rolls"), 1, 0, Qt.AlignVCenter)
    win.spin_appraise_max_rolls = GroupedSpinBox()
    win.spin_appraise_max_rolls.setRange(0, 100000)
    win.spin_appraise_max_rolls.setSpecialValueText("Unlimited")
    win.spin_appraise_max_rolls.setValue(int(getattr(config, "APPRAISE_MAX_ROLLS", 100) or 0))
    win.spin_appraise_max_rolls.valueChanged.connect(lambda: on_appraise_config_changed(win))
    safe_grid.addWidget(win.spin_appraise_max_rolls, 1, 1)

    safe_grid.addWidget(QLabel("Roll Delay (s)"), 1, 3, Qt.AlignVCenter)
    win.spin_appraise_delay = QDoubleSpinBox()
    win.spin_appraise_delay.setRange(0.25, 5.0)
    win.spin_appraise_delay.setSingleStep(0.05)
    win.spin_appraise_delay.setValue(float(getattr(config, "APPRAISE_ROLL_DELAY", 0.75) or 0.75))
    win.spin_appraise_delay.valueChanged.connect(lambda: on_appraise_config_changed(win))
    safe_grid.addWidget(win.spin_appraise_delay, 1, 4)

    win.lbl_appraise_budget = QLabel("Max Budget (C$/S$)")
    safe_grid.addWidget(win.lbl_appraise_budget, 2, 0, Qt.AlignVCenter)
    win.spin_appraise_budget = GroupedSpinBox()
    win.spin_appraise_budget.setRange(0, 1000000000)
    win.spin_appraise_budget.setSingleStep(1000)
    win.spin_appraise_budget.setSpecialValueText("Unlimited")
    win.spin_appraise_budget.setToolTip(
        "Supports plain digits (100000000), dots (100.000.000), or commas (100,000,000). 0 = Unlimited. Currency follows active Appraiser (C$ or S$)."
    )
    win.spin_appraise_budget.setValue(int(getattr(config, "APPRAISE_MAX_BUDGET", 0) or 0))
    win.spin_appraise_budget.valueChanged.connect(lambda: on_appraise_config_changed(win))
    safe_grid.addWidget(win.spin_appraise_budget, 2, 1, 1, 4)

    s_lay.addLayout(safe_grid)

    lbl_ocr_note = QLabel("Visual RapidOCR only — reads screen pixels cleanly without touching game memory.")
    lbl_ocr_note.setObjectName("muted")
    lbl_ocr_note.setWordWrap(True)
    s_lay.addWidget(lbl_ocr_note)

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
    s_lay.addLayout(btn_row)

    lay.addWidget(safe_card)
    lay.addStretch()

    _refresh_npc_currency_labels(win)
    _refresh_non_appraisable_warning(win)
    return page


def _refresh_npc_currency_labels(win) -> None:
    mode = str(getattr(config, "APPRAISE_NPC_MODE", "auto") or "auto").lower()
    if hasattr(win, "lbl_appraise_budget"):
        if mode == "shady":
            win.lbl_appraise_budget.setText("Max Budget (S$)")
        elif mode == "standard":
            win.lbl_appraise_budget.setText("Max Budget (C$)")
        else:
            win.lbl_appraise_budget.setText("Max Budget (C$/S$)")
    if hasattr(win, "lbl_app_spent") and not getattr(getattr(win, "worker", None), "running", False):
        cur_txt = win.lbl_app_spent.text().strip()
        if cur_txt.startswith("0 "):
            cur = "S$" if mode == "shady" else "C$"
            win.lbl_app_spent.setText(f"0 {cur}")


def _add_selected_preset(win) -> None:
    if win.combo_appraise_preset.currentIndex() <= 0:
        return
    chosen = win.combo_appraise_preset.currentText().strip()
    existing = parse_mutation_list(win.txt_appraise_mutations.text())
    if chosen == "Any Mutation":
        win.txt_appraise_mutations.setText("Any Mutation")
    else:
        filtered = [m for m in existing if m != "Any Mutation"]
        if chosen.lower() not in {m.lower() for m in filtered}:
            filtered.append(chosen)
        win.txt_appraise_mutations.setText(", ".join(filtered))
    win.combo_appraise_preset.setCurrentIndex(0)


def _refresh_non_appraisable_warning(win) -> None:
    if not hasattr(win, "lbl_appraise_warn"):
        return
    targets = parse_mutation_list(win.txt_appraise_mutations.text())
    if not targets:
        win.lbl_appraise_warn.clear()
        win.lbl_appraise_warn.setVisible(False)
        return

    info = inspect_target_mutations(targets)
    warnings: list[str] = []
    if info.get("attribute_hint"):
        warnings.append(
            f"{', '.join(info['attribute_hint'])} is an Attribute — use its checkbox below instead of Target mutations."
        )
    if info["non_appraisable"]:
        warnings.append(
            f"Not obtainable via standard Appraisal: {', '.join(info['non_appraisable'])}."
        )
    if info["unknown"]:
        parts = []
        for raw, suggestion in info["unknown"]:
            if suggestion:
                parts.append(f"'{raw}' (did you mean {suggestion}?)")
            else:
                parts.append(f"'{raw}'")
        warnings.append(
            f"Unknown mutation: {', '.join(parts)} — check preset list (still matches exact text if new)."
        )

    if warnings:
        win.lbl_appraise_warn.setStyleSheet("color:#e5534b; font-size:11px;")
        win.lbl_appraise_warn.setText(" ".join(warnings))
        win.lbl_appraise_warn.setVisible(True)
    elif info["valid"]:
        win.lbl_appraise_warn.setStyleSheet("color:#4ade80; font-size:11px;")
        win.lbl_appraise_warn.setText(f"✓ Recognized: {', '.join(info['valid'])}")
        win.lbl_appraise_warn.setVisible(True)
    else:
        win.lbl_appraise_warn.setVisible(False)


def on_appraise_config_changed(win) -> None:
    if not hasattr(win, "txt_appraise_mutations"):
        return
    config.APPRAISE_TARGET_MUTATIONS = win.txt_appraise_mutations.text().strip()
    config.APPRAISE_REQUIRE_ALPHA = win.chk_appraise_alpha.isChecked()
    config.APPRAISE_REQUIRE_SHINY = win.chk_appraise_shiny.isChecked()
    config.APPRAISE_REQUIRE_SPARKLING = win.chk_appraise_sparkling.isChecked()
    config.APPRAISE_SIZE_MODE = win.combo_appraise_size.currentText()
    config.APPRAISE_MIN_WEIGHT_KG = win.spin_appraise_min_weight.value()
    config.APPRAISE_MATCH_MODE = str(win.combo_appraise_match.currentData() or "any")
    if hasattr(win, "combo_appraise_npc"):
        config.APPRAISE_NPC_MODE = str(win.combo_appraise_npc.currentData() or "auto")
    config.APPRAISE_MAX_ROLLS = win.spin_appraise_max_rolls.value()
    config.APPRAISE_MAX_BUDGET = win.spin_appraise_budget.value()
    config.APPRAISE_ROLL_DELAY = win.spin_appraise_delay.value()
    _refresh_npc_currency_labels(win)
    _refresh_non_appraisable_warning(win)


def sync_appraise_widgets_from_config(win) -> None:
    """Sync Auto Appraise UI controls from current `config` (used on Reset Defaults)."""
    if not hasattr(win, "txt_appraise_mutations"):
        return
    widgets = [
        win.txt_appraise_mutations,
        win.chk_appraise_alpha,
        win.chk_appraise_shiny,
        win.chk_appraise_sparkling,
        win.combo_appraise_size,
        win.spin_appraise_min_weight,
        win.combo_appraise_match,
        win.spin_appraise_max_rolls,
        win.spin_appraise_budget,
        win.spin_appraise_delay,
    ]
    if hasattr(win, "combo_appraise_npc"):
        widgets.append(win.combo_appraise_npc)
    for w in widgets:
        w.blockSignals(True)
    try:
        win.txt_appraise_mutations.setText(getattr(config, "APPRAISE_TARGET_MUTATIONS", ""))
        win.chk_appraise_alpha.setChecked(bool(getattr(config, "APPRAISE_REQUIRE_ALPHA", False)))
        win.chk_appraise_shiny.setChecked(bool(getattr(config, "APPRAISE_REQUIRE_SHINY", False)))
        win.chk_appraise_sparkling.setChecked(bool(getattr(config, "APPRAISE_REQUIRE_SPARKLING", False)))
        idx_s = win.combo_appraise_size.findText(str(getattr(config, "APPRAISE_SIZE_MODE", "Any")))
        win.combo_appraise_size.setCurrentIndex(idx_s if idx_s >= 0 else 0)
        win.spin_appraise_min_weight.setValue(float(getattr(config, "APPRAISE_MIN_WEIGHT_KG", 0.0) or 0.0))
        match_val = str(getattr(config, "APPRAISE_MATCH_MODE", "any")).lower()
        win.combo_appraise_match.setCurrentIndex(1 if match_val == "all" else 0)
        if hasattr(win, "combo_appraise_npc"):
            npc_val = str(getattr(config, "APPRAISE_NPC_MODE", "auto") or "auto").lower()
            idx_npc = win.combo_appraise_npc.findData(npc_val)
            win.combo_appraise_npc.setCurrentIndex(idx_npc if idx_npc >= 0 else 0)
        win.spin_appraise_max_rolls.setValue(int(getattr(config, "APPRAISE_MAX_ROLLS", 100) or 0))
        win.spin_appraise_budget.setValue(int(getattr(config, "APPRAISE_MAX_BUDGET", 0) or 0))
        win.spin_appraise_delay.setValue(float(getattr(config, "APPRAISE_ROLL_DELAY", 0.75) or 0.75))
    finally:
        for w in widgets:
            w.blockSignals(False)
    _refresh_npc_currency_labels(win)
    _refresh_non_appraisable_warning(win)

"""
FischFlow Desktop GUI MainWindow & BotWorker (PyQt5).
"""

import sys
import time
from pynput import keyboard
from pynput.keyboard import Key

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from fischflow.app import settings as settings_manager
from fischflow.app.engine import FishingEngine
from fischflow.core import config
from fischflow.core.controller import (
    BellonaController,
    FairyController,
    ReelController,
    _FastKeyboardAdapter,
    _FastMouseAdapter,
)
from fischflow.core.rods import list_rod_profiles, resolve_rod_name
from fischflow.platform import enable_windows_dpi_awareness, get_os_label
from fischflow.ui.overlay import ScreenOverlayManager
from fischflow.ui.styles import build_main_stylesheet
from fischflow.ui.widgets import LiveBarWidget, attach_rod_tuning_panels, build_kpi_tile
from fischflow.vision import GameVision, parse_color_list


class BotWorker(QThread):
    sig_status = pyqtSignal(str, str)
    sig_state = pyqtSignal(str)
    sig_stats = pyqtSignal(int, int, int)
    sig_log = pyqtSignal(str)
    sig_vision = pyqtSignal(dict)
    sig_display = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.vision = GameVision()
        self.vision.auto_detect_resolution()
        self.reel_ctrl = ReelController()
        self.mouse_ctrl = _FastMouseAdapter()
        self.bellona_ctrl = BellonaController(mouse_controller=self.mouse_ctrl)
        self.kb_ctrl = _FastKeyboardAdapter()
        self.fairy_ctrl = FairyController(
            keyboard_controller=self.kb_ctrl,
            key=getattr(config, "FAIRY_KEY", "shift"),
            key_ms=getattr(config, "FAIRY_KEY_MS", 0),
        )

        self.running = False
        self.stop_requested = False
        self.state = "Idle / Paused"
        self.cycle_count = 0
        self.catch_count = 0
        self.fail_count = 0
        self.rod_equipped_once = False
        self.special_rod = getattr(config, "SPECIAL_ROD", "None")

        self.engine = FishingEngine(
            self,
            on_status=lambda s, c: self.sig_status.emit(s, c),
            on_state=self.set_state,
            on_stats=lambda cy, ca, fa: self.sig_stats.emit(cy, ca, fa),
            on_log=lambda m: self.sig_log.emit(m),
            on_vision=lambda info: self.sig_vision.emit(info),
            on_display=lambda env: self.sig_display.emit(env),
        )

    def set_state(self, state_text):
        self.state = state_text
        self.sig_state.emit(state_text)

    def set_special_rod(self, rod_name):
        canonical = resolve_rod_name(rod_name)
        self.special_rod = canonical
        config.SPECIAL_ROD = canonical
        self.vision.reset()
        self.sig_log.emit(f"[*] Rod profile set to: {canonical}")

    def check_display(self):
        return self.engine.check_display_environment()

    def toggle_run(self):
        self.engine.toggle_run()

    def start_macro(self):
        self.engine.start_macro()

    def pause_macro(self):
        self.engine.pause_macro()

    def stop_macro(self):
        self.engine.stop_macro()

    def initial_equip_rod(self):
        self.engine.initial_equip_rod()

    def force_unstick_recovery(self):
        self.engine.force_unstick_recovery()

    def cast_rod(self):
        self.engine.cast_rod()

    def shake_loop(self):
        return self.engine.shake_loop()

    def minigame_loop(self):
        return self.engine.minigame_loop()

    def run(self):
        self.engine.run_loop()


class MainWindow(QMainWindow):
    sig_hotkey_toggle = pyqtSignal()
    sig_hotkey_exit = pyqtSignal()

    def __init__(self, persist_settings=False):
        super().__init__()
        self._persist_settings = bool(persist_settings)
        self._last_f5_t = 0.0

        self.setWindowTitle("FischFlow")
        self.resize(860, 635)

        if getattr(config, "ALWAYS_ON_TOP", True):
            self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)

        self.setStyleSheet(build_main_stylesheet())

        self.worker = BotWorker()
        self.worker.sig_status.connect(self.update_status)
        self.worker.sig_state.connect(self.update_state_label)
        self.worker.sig_stats.connect(self.update_stats)
        self.worker.sig_log.connect(self.append_log)
        self.worker.sig_vision.connect(self.update_vision)
        self.worker.sig_display.connect(self.update_display_badge)

        self.overlay_manager = ScreenOverlayManager()
        self.worker.sig_state.connect(self.overlay_manager.update_state)
        self.worker.sig_vision.connect(self.overlay_manager.update_vision)
        self.worker.sig_stats.connect(self.overlay_manager.update_stats)
        self.worker.sig_status.connect(self.overlay_manager.update_status)
        self.overlay_manager.set_special_rod(self.worker.special_rod)

        self.sig_hotkey_toggle.connect(self._on_hotkey_toggle, Qt.QueuedConnection)
        self.sig_hotkey_exit.connect(self.close, Qt.QueuedConnection)

        self.init_ui()
        self.init_global_hotkeys()
        self.refresh_display_check(log_result=False)
        self.worker.start()

    def _make_card(self, object_name="card"):
        frame = QFrame()
        frame.setObjectName(object_name)
        return frame

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)
        root.setContentsMargins(14, 14, 14, 14)

        # ── 1. Top Header Bar ────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(10)

        brand = QLabel("<span style='font-size:18px; font-weight:800; color:#f8fafc;'>FischFlow</span>")
        header.addWidget(brand)

        os_pill = QLabel(get_os_label())
        os_pill.setStyleSheet(
            "background-color:#161d2b; color:#94a3b8; border:1px solid #263244;"
            "padding:3px 8px; border-radius:6px; font-size:11px; font-weight:600;"
        )
        header.addWidget(os_pill)

        self.lbl_display_pill = QLabel("Display: Checking...")
        self.lbl_display_pill.setStyleSheet(
            "background-color:#131b26; color:#38bdf8; border:1px solid #1e3a5f;"
            "padding:3px 9px; border-radius:6px; font-size:11px; font-family:'Monospace';"
        )
        header.addWidget(self.lbl_display_pill)

        self.btn_resync = QPushButton("Resync")
        self.btn_resync.setObjectName("btn_ghost")
        self.btn_resync.setToolTip("Detect Roblox window, scaling (100%), resolution & fullscreen state")
        self.btn_resync.clicked.connect(lambda: self.refresh_display_check(log_result=True))
        header.addWidget(self.btn_resync)

        header.addStretch()

        self.chk_ontop = QCheckBox("Always on Top")
        self.chk_ontop.setChecked(getattr(config, "ALWAYS_ON_TOP", True))
        self.chk_ontop.stateChanged.connect(self.toggle_always_on_top)
        header.addWidget(self.chk_ontop)

        self.lbl_status = QLabel("STOPPED")
        self.lbl_status.setStyleSheet(
            "background-color:#2a1519; color:#f87171; border:1px solid #7f1d1d;"
            "font-weight:bold; padding:5px 12px; border-radius:8px; font-size:11px; font-family:'Monospace';"
        )
        header.addWidget(self.lbl_status)
        root.addLayout(header)

        # ── 2. Live Monitor & KPI Row ────────────────────────────────────────
        monitor_card = self._make_card()
        m_lay = QVBoxLayout(monitor_card)
        m_lay.setContentsMargins(12, 10, 12, 10)
        m_lay.setSpacing(8)

        m_hdr = QHBoxLayout()
        lbl_mon = QLabel("LIVE TRACKER")
        lbl_mon.setObjectName("section_title")
        m_hdr.addWidget(lbl_mon)
        m_hdr.addStretch()
        self.lbl_state = QLabel("Idle / Paused")
        self.lbl_state.setStyleSheet("color:#94a3b8; font-family:'Monospace'; font-size:11px;")
        m_hdr.addWidget(self.lbl_state)
        m_lay.addLayout(m_hdr)

        self.vision_widget = LiveBarWidget()
        m_lay.addWidget(self.vision_widget)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.lbl_cycles = build_kpi_tile(kpi_row, "CYCLES", "0", "#e2e8f0")
        self.lbl_catches = build_kpi_tile(kpi_row, "CAUGHT", "0", "#10b981")
        self.lbl_fails = build_kpi_tile(kpi_row, "LOST", "0", "#f87171")
        self.lbl_accuracy = build_kpi_tile(kpi_row, "WIN RATE", "100%", "#38bdf8")
        m_lay.addLayout(kpi_row)

        root.addWidget(monitor_card)

        # ── 3. Main Two-Column Content ───────────────────────────────────────
        columns = QHBoxLayout()
        columns.setSpacing(10)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        # 3a. Rod Profile & Tuning Card
        rod_card = self._make_card()
        rod_lay = QVBoxLayout(rod_card)
        rod_lay.setContentsMargins(12, 10, 12, 10)
        rod_lay.setSpacing(8)

        lbl_rod_sec = QLabel("ROD PROFILE")
        lbl_rod_sec.setObjectName("section_title")
        rod_lay.addWidget(lbl_rod_sec)

        self.combo_rod = QComboBox()
        for profile in list_rod_profiles():
            self.combo_rod.addItem(profile.gui_label)
        self.combo_rod.currentIndexChanged.connect(self.on_rod_profile_changed)
        rod_lay.addWidget(self.combo_rod)

        attach_rod_tuning_panels(self, rod_lay)
        left_col.addWidget(rod_card)

        # 3b. Timings, Safety & Persistence Card
        cfg_card = self._make_card()
        cfg_lay = QVBoxLayout(cfg_card)
        cfg_lay.setContentsMargins(12, 10, 12, 10)
        cfg_lay.setSpacing(8)

        lbl_cfg_sec = QLabel("TIMING & SAFETY")
        lbl_cfg_sec.setObjectName("section_title")
        cfg_lay.addWidget(lbl_cfg_sec)

        timing_grid = QGridLayout()
        timing_grid.setSpacing(6)

        timing_grid.addWidget(QLabel("Cast Hold (s)"), 0, 0)
        self.spin_cast = QDoubleSpinBox()
        self.spin_cast.setRange(0.2, 5.0)
        self.spin_cast.setSingleStep(0.1)
        self.spin_cast.setValue(config.CAST_HOLD_DURATION)
        self.spin_cast.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_cast, 0, 1)

        timing_grid.addWidget(QLabel("Bobber Wait (s)"), 0, 2)
        self.spin_bobber = QDoubleSpinBox()
        self.spin_bobber.setRange(0.2, 5.0)
        self.spin_bobber.setSingleStep(0.1)
        self.spin_bobber.setValue(config.BOBBER_WAIT_DELAY)
        self.spin_bobber.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_bobber, 0, 3)

        timing_grid.addWidget(QLabel("Restart Delay (s)"), 1, 0)
        self.spin_restart = QDoubleSpinBox()
        self.spin_restart.setRange(0.2, 5.0)
        self.spin_restart.setSingleStep(0.1)
        self.spin_restart.setValue(config.RESTART_DELAY)
        self.spin_restart.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_restart, 1, 1)

        timing_grid.addWidget(QLabel("Fail Guard (N)"), 1, 2)
        self.spin_max_fails = QSpinBox()
        self.spin_max_fails.setRange(2, 50)
        self.spin_max_fails.setValue(getattr(config, "MAX_CONSECUTIVE_FAILS", 6))
        self.spin_max_fails.setToolTip("Safety pause after N consecutive failures (disconnect/no-water guard)")
        self.spin_max_fails.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_max_fails, 1, 3)

        cfg_lay.addLayout(timing_grid)

        self.chk_no_shake = QCheckBox("Bypass Shake (No Shake / Lure Speed > 100%)")
        self.chk_no_shake.setChecked(getattr(config, "NO_SHAKE", False))
        self.chk_no_shake.stateChanged.connect(self.update_config_settings)
        cfg_lay.addWidget(self.chk_no_shake)

        self.chk_overlay = QCheckBox("On-Screen Minimal HUD && Overlay")
        self.chk_overlay.setChecked(getattr(config, "ENABLE_SCREEN_OVERLAY", True))
        self.chk_overlay.stateChanged.connect(self.toggle_overlay)
        cfg_lay.addWidget(self.chk_overlay)

        self.chk_focus_guard = QCheckBox("Focus Guard (Auto-pause if Roblox loses focus)")
        self.chk_focus_guard.setChecked(getattr(config, "FOCUS_GUARD_ENABLED", True))
        self.chk_focus_guard.stateChanged.connect(self.update_config_settings)
        cfg_lay.addWidget(self.chk_focus_guard)

        save_row = QHBoxLayout()
        save_row.setSpacing(8)
        self.btn_save_settings = QPushButton("Save Settings")
        self.btn_save_settings.setObjectName("btn_ghost")
        self.btn_save_settings.clicked.connect(self.save_user_settings)
        save_row.addWidget(self.btn_save_settings)

        self.btn_reset_settings = QPushButton("Reset Defaults")
        self.btn_reset_settings.setObjectName("btn_ghost")
        self.btn_reset_settings.clicked.connect(self.reset_user_settings)
        save_row.addWidget(self.btn_reset_settings)

        self.lbl_settings_status = QLabel("")
        self.lbl_settings_status.setObjectName("muted")
        save_row.addWidget(self.lbl_settings_status, 1)
        cfg_lay.addLayout(save_row)

        left_col.addWidget(cfg_card)
        left_col.addStretch()
        columns.addLayout(left_col, 11)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        pre_card = self._make_card()
        pre_lay = QVBoxLayout(pre_card)
        pre_lay.setContentsMargins(12, 10, 12, 10)
        pre_lay.setSpacing(5)

        lbl_pre = QLabel("PRE-FLIGHT CHECKLIST")
        lbl_pre.setObjectName("section_title")
        pre_lay.addWidget(lbl_pre)

        checklist = QLabel(
            "<span style='color:#cbd5e1; font-size:11px;'>"
            "1. <b>Hold / equip your fishing rod first</b> before starting.<br>"
            "2. Point camera slightly down toward the water.<br>"
            "3. Enable Roblox UI Navigation (press <b>\\</b> once).<br>"
            "4. Keep Roblox at <b>100% display scale</b> (Fullscreen 1920×1080 recommended)."
            "</span>"
        )
        checklist.setWordWrap(True)
        pre_lay.addWidget(checklist)
        right_col.addWidget(pre_card)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_toggle = QPushButton("START / PAUSE (F5)")
        self.btn_toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_toggle.clicked.connect(self.worker.toggle_run)
        btn_row.addWidget(self.btn_toggle, 2)

        self.btn_exit = QPushButton("EXIT (F6)")
        self.btn_exit.setObjectName("btn_stop")
        self.btn_exit.clicked.connect(self.close)
        btn_row.addWidget(self.btn_exit, 1)
        right_col.addLayout(btn_row)

        log_card = self._make_card()
        log_lay = QVBoxLayout(log_card)
        log_lay.setContentsMargins(12, 10, 12, 10)
        log_lay.setSpacing(6)

        log_hdr = QHBoxLayout()
        lbl_log_sec = QLabel("SESSION LOG")
        lbl_log_sec.setObjectName("section_title")
        log_hdr.addWidget(lbl_log_sec)
        log_hdr.addStretch()
        btn_clear_log = QPushButton("Clear")
        btn_clear_log.setObjectName("btn_ghost")
        btn_clear_log.clicked.connect(lambda: self.txt_log.clear())
        log_hdr.addWidget(btn_clear_log)
        log_lay.addLayout(log_hdr)

        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        log_lay.addWidget(self.txt_log)
        right_col.addWidget(log_card, 1)

        columns.addLayout(right_col, 10)
        root.addLayout(columns, 1)

        self.append_log("[✓] FischFlow initialized. Hold your rod first, then press F5 to start.")

        initial_rod = resolve_rod_name(getattr(config, "SPECIAL_ROD", "None"))
        profiles = list_rod_profiles()
        for i, profile in enumerate(profiles):
            if profile.name == initial_rod:
                self.combo_rod.setCurrentIndex(i)
                break

    def on_rod_profile_changed(self, _idx):
        rod_text = resolve_rod_name(self.combo_rod.currentText())
        self.worker.set_special_rod(rod_text)
        self.overlay_manager.set_special_rod(rod_text)

        self.tryhard_group.setVisible(rod_text == "Tryhard Rod")
        self.pinion_group.setVisible(rod_text == "Pinions Aria")
        self.astraeus_group.setVisible(rod_text == "Astraeus Serenade")
        self.bellona_group.setVisible(rod_text == "Bellona's Waraxe")
        self.fairy_group.setVisible(rod_text == "Black Fairy")

        fw = getattr(config, "BELLONA_BAR_WIDTH", 1728) if rod_text == "Bellona's Waraxe" else config.BAR_WIDTH
        self.vision_widget.update_vision({
            "special_rod": rod_text,
            "bar_left": -1,
            "bar_right": -1,
            "fish_x": -1,
            "frame_width": fw,
        })

    def update_tryhard_config(self):
        config.TRYHARD_BAR_COLORS = self.txt_try_bar_col.text().strip()
        config.TRYHARD_BAR_TOLERANCE = self.spin_try_bar_tol.value()
        config.TRYHARD_FISH_COLORS = self.txt_try_fish_col.text().strip()
        config.TRYHARD_FISH_TOLERANCE = self.spin_try_fish_tol.value()
        config.TRYHARD_TRACK_COLORS = self.txt_try_track_col.text().strip()
        config.TRYHARD_TRACK_TOLERANCE = self.spin_try_track_tol.value()
        config.TRYHARD_STOPPING_DISTANCE_MULTIPLIER = self.spin_try_stopping.value()
        self.worker.vision.reset()

    def update_pinion_config(self):
        col_text = self.txt_note_col.text().strip()
        config.NOTE_COLOR = col_text
        config.NOTE_COLOR_TOLERANCE = self.spin_note_tol.value()
        config.NOTE_BIAS = self.spin_note_bias.value()
        config.NOTE_HANDOFF = self.spin_note_handoff.value()
        config.NOTE_REGION_HEIGHT = self.spin_note_region_h.value()
        config.PINION_PERFECT_CATCH = self.chk_pinion_perfect.isChecked()
        config.update_note_region(config.NOTE_REGION_HEIGHT)

        first_col = col_text.split(",")[0].strip() if col_text else ""
        clean_hex = first_col.replace("0x", "").replace("#", "").strip()
        if len(clean_hex) == 6:
            try:
                int(clean_hex, 16)
                self.lbl_note_swatch.setStyleSheet(
                    f"background-color: #{clean_hex}; border: 1px solid #475569; border-radius: 4px;"
                )
            except ValueError:
                pass
        self.worker.vision.reset()

    def update_astraeus_config(self):
        left_text = self.txt_ast_left_col.text().strip()
        right_text = self.txt_ast_right_col.text().strip()
        fish_text = self.txt_ast_fish_col.text().strip()

        config.ASTRAEUS_BAR_LEFT_COLORS = left_text
        config.ASTRAEUS_BAR_RIGHT_COLORS = right_text
        config.ASTRAEUS_FISH_COLORS = fish_text
        config.ASTRAEUS_BAR_TOLERANCE = self.spin_ast_bar_tol.value()
        config.ASTRAEUS_FISH_TOLERANCE = self.spin_ast_fish_tol.value()

        parsed_left = parse_color_list(left_text)
        if parsed_left:
            config.ASTRAEUS_BAR_LEFT_COLOR = parsed_left[0]
        parsed_right = parse_color_list(right_text)
        if parsed_right:
            config.ASTRAEUS_BAR_RIGHT_COLOR = parsed_right[0]
        parsed_fish = parse_color_list(fish_text)
        if parsed_fish:
            config.ASTRAEUS_FISH_COLOR = parsed_fish[0]

        def _set_swatch(label, text, default_hex):
            token = text.split(",")[0].strip() if text else ""
            clean_hex = token.replace("0x", "").replace("#", "").strip()
            if len(clean_hex) == 6:
                try:
                    int(clean_hex, 16)
                    label.setStyleSheet(f"background-color: #{clean_hex}; border: 1px solid #475569; border-radius: 4px;")
                    return
                except ValueError:
                    pass
            label.setStyleSheet(f"background-color: #{default_hex}; border: 1px solid #475569; border-radius: 4px;")

        _set_swatch(self.lbl_ast_left_swatch, left_text, "D8C55B")
        _set_swatch(self.lbl_ast_right_swatch, right_text, "9E59FF")
        _set_swatch(self.lbl_ast_fish_swatch, fish_text, "98816E")
        self.worker.vision.reset()

    def update_fairy_config(self):
        val = self.spin_fairy_key_ms.value()
        config.FAIRY_KEY_MS = val
        key_str = self.combo_fairy_key.currentText().strip().lower() if hasattr(self, "combo_fairy_key") else getattr(config, "FAIRY_KEY", "shift")
        config.FAIRY_KEY = key_str
        if hasattr(self.worker, "fairy_ctrl") and self.worker.fairy_ctrl:
            self.worker.fairy_ctrl.key_ms = val
            self.worker.fairy_ctrl.set_key(key_str)
        if hasattr(self.worker.vision, "fairy_scanner") and self.worker.vision.fairy_scanner:
            self.worker.vision.fairy_scanner.key_ms = val
            self.worker.vision.fairy_scanner.key = key_str

    def toggle_always_on_top(self, state):
        is_top = (state == Qt.Checked)
        config.ALWAYS_ON_TOP = is_top
        if is_top:
            self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        else:
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowStaysOnTopHint)
        self.show()

    def toggle_overlay(self, state):
        enabled = (state == Qt.Checked)
        config.ENABLE_SCREEN_OVERLAY = enabled
        self.overlay_manager.set_enabled(enabled)

    def update_config_settings(self):
        config.CAST_HOLD_DURATION = self.spin_cast.value()
        config.BOBBER_WAIT_DELAY = self.spin_bobber.value()
        config.RESTART_DELAY = self.spin_restart.value()
        config.AUTO_ZOOM_CAMERA = False
        config.REQUIRE_EQUIPPED_ROD = True
        if hasattr(self, "spin_max_fails"):
            config.MAX_CONSECUTIVE_FAILS = self.spin_max_fails.value()
        if hasattr(self, "chk_no_shake"):
            config.NO_SHAKE = self.chk_no_shake.isChecked()
        if hasattr(self, "chk_focus_guard"):
            config.FOCUS_GUARD_ENABLED = self.chk_focus_guard.isChecked()

    def save_user_settings(self):
        self.update_config_settings()
        ok = settings_manager.save_settings()
        if ok:
            self.lbl_settings_status.setText("Saved")
            self.append_log("[✓] Settings saved to fischflow_settings.json.")
        else:
            self.lbl_settings_status.setText("Save failed")

    def reset_user_settings(self):
        settings_manager.reset_to_defaults(persist=False)

        widgets_to_sync = [
            self.spin_cast,
            self.spin_bobber,
            self.spin_restart,
            self.spin_max_fails,
            self.chk_no_shake,
            self.chk_overlay,
            self.chk_focus_guard,
            self.chk_ontop,
            self.txt_try_bar_col,
            self.spin_try_bar_tol,
            self.txt_try_fish_col,
            self.spin_try_fish_tol,
            self.txt_try_track_col,
            self.spin_try_track_tol,
            self.spin_try_stopping,
            self.txt_note_col,
            self.spin_note_tol,
            self.spin_note_bias,
            self.spin_note_handoff,
            self.spin_note_region_h,
            self.chk_pinion_perfect,
            self.txt_ast_left_col,
            self.txt_ast_right_col,
            self.txt_ast_fish_col,
            self.spin_ast_bar_tol,
            self.spin_ast_fish_tol,
            self.spin_fairy_key_ms,
            self.combo_fairy_key,
            self.combo_rod,
        ]
        for w in widgets_to_sync:
            w.blockSignals(True)
        try:
            self.spin_cast.setValue(config.CAST_HOLD_DURATION)
            self.spin_bobber.setValue(config.BOBBER_WAIT_DELAY)
            self.spin_restart.setValue(config.RESTART_DELAY)
            self.spin_max_fails.setValue(config.MAX_CONSECUTIVE_FAILS)
            self.chk_no_shake.setChecked(config.NO_SHAKE)
            self.chk_overlay.setChecked(config.ENABLE_SCREEN_OVERLAY)
            self.chk_focus_guard.setChecked(config.FOCUS_GUARD_ENABLED)
            self.chk_ontop.setChecked(config.ALWAYS_ON_TOP)

            self.txt_try_bar_col.setText(config.TRYHARD_BAR_COLORS)
            self.spin_try_bar_tol.setValue(config.TRYHARD_BAR_TOLERANCE)
            self.txt_try_fish_col.setText(config.TRYHARD_FISH_COLORS)
            self.spin_try_fish_tol.setValue(config.TRYHARD_FISH_TOLERANCE)
            self.txt_try_track_col.setText(config.TRYHARD_TRACK_COLORS)
            self.spin_try_track_tol.setValue(config.TRYHARD_TRACK_TOLERANCE)
            self.spin_try_stopping.setValue(config.TRYHARD_STOPPING_DISTANCE_MULTIPLIER)

            self.txt_note_col.setText(config.NOTE_COLOR)
            self.spin_note_tol.setValue(config.NOTE_COLOR_TOLERANCE)
            self.spin_note_bias.setValue(config.NOTE_BIAS)
            self.spin_note_handoff.setValue(config.NOTE_HANDOFF)
            self.spin_note_region_h.setValue(config.NOTE_REGION_HEIGHT)
            self.chk_pinion_perfect.setChecked(config.PINION_PERFECT_CATCH)

            self.txt_ast_left_col.setText(config.ASTRAEUS_BAR_LEFT_COLORS)
            self.txt_ast_right_col.setText(config.ASTRAEUS_BAR_RIGHT_COLORS)
            self.txt_ast_fish_col.setText(config.ASTRAEUS_FISH_COLORS)
            self.spin_ast_bar_tol.setValue(config.ASTRAEUS_BAR_TOLERANCE)
            self.spin_ast_fish_tol.setValue(config.ASTRAEUS_FISH_TOLERANCE)

            self.spin_fairy_key_ms.setValue(config.FAIRY_KEY_MS)
            self.combo_fairy_key.setCurrentText("Space" if config.FAIRY_KEY == "space" else "Shift")
            self.combo_rod.setCurrentIndex(0)
        finally:
            for w in widgets_to_sync:
                w.blockSignals(False)

        self.update_pinion_config()
        self.update_astraeus_config()
        self.update_fairy_config()
        if bool(self.windowFlags() & Qt.WindowStaysOnTopHint) != bool(config.ALWAYS_ON_TOP):
            self.toggle_always_on_top(Qt.Checked if config.ALWAYS_ON_TOP else Qt.Unchecked)
        self.overlay_manager.set_enabled(config.ENABLE_SCREEN_OVERLAY)
        self.on_rod_profile_changed(0)
        if self._persist_settings:
            settings_manager.save_settings()
        self.lbl_settings_status.setText("Defaults restored")
        self.append_log("[*] Settings restored to defaults.")

    def refresh_display_check(self, log_result=True):
        env = self.worker.check_display()
        self.update_display_badge(env)
        if log_result:
            self.append_log(f"[*] Display Check: {env['summary']}")
            for w in env.get("warnings", []):
                self.append_log(f"[!] {w}")

    def update_display_badge(self, env):
        if not isinstance(env, dict):
            return
        self.lbl_display_pill.setText(env.get("summary", "Display OK"))
        has_warn = bool(env.get("warnings")) or not env.get("scale_ok", True)
        if env.get("roblox_found") and env.get("scale_ok", True) and env.get("is_fullscreen"):
            style = (
                "background-color:#0d231f; color:#34d399; border:1px solid #065f46;"
                "padding:3px 9px; border-radius:6px; font-size:11px; font-family:'Monospace';"
            )
        elif has_warn:
            style = (
                "background-color:#261d0d; color:#fbbf24; border:1px solid #78350f;"
                "padding:3px 9px; border-radius:6px; font-size:11px; font-family:'Monospace';"
            )
        else:
            style = (
                "background-color:#131b26; color:#38bdf8; border:1px solid #1e3a5f;"
                "padding:3px 9px; border-radius:6px; font-size:11px; font-family:'Monospace';"
            )
        self.lbl_display_pill.setStyleSheet(style)
        if hasattr(self, "overlay_manager") and self.overlay_manager:
            self.overlay_manager.recalculate_geometry()

    def update_status(self, text, color):
        self.lbl_status.setText(text)
        if text == "RUNNING":
            bg, border = "#0d231f", "#065f46"
        elif text == "PAUSED":
            bg, border = "#261d0d", "#78350f"
        else:
            bg, border = "#2a1519", "#7f1d1d"
        self.lbl_status.setStyleSheet(
            f"background-color:{bg}; color:{color}; border:1px solid {border};"
            "font-weight:bold; padding:5px 12px; border-radius:8px; font-size:11px; font-family:'Monospace';"
        )

    def update_state_label(self, state_text):
        self.lbl_state.setText(state_text)

    def update_stats(self, cycles, catches, fails):
        self.lbl_cycles.setText(str(cycles))
        self.lbl_catches.setText(str(catches))
        self.lbl_fails.setText(str(fails))
        total = catches + fails
        rate = 100.0 if total == 0 else (catches / total) * 100.0
        self.lbl_accuracy.setText(f"{rate:.0f}%")

    def append_log(self, text):
        self.txt_log.append(text)
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def update_vision(self, info):
        if self.isMinimized():
            return
        now = time.perf_counter()
        last = getattr(self, "_last_gui_vision_t", 0.0)
        min_dt = 0.066 if getattr(config, "ENABLE_SCREEN_OVERLAY", True) else 0.033
        if not info.get("active", False) or (now - last) >= min_dt:
            self._last_gui_vision_t = now
            self.vision_widget.update_vision(info)

    def _on_hotkey_toggle(self):
        now = time.monotonic()
        if (now - self._last_f5_t) < 0.25:
            return
        self._last_f5_t = now
        self.worker.toggle_run()

    def init_global_hotkeys(self):
        def on_press(key):
            try:
                if key == Key.f5:
                    self.sig_hotkey_toggle.emit()
                elif key == Key.f6:
                    self.sig_hotkey_exit.emit()
            except Exception:
                pass

        self.listener = None
        try:
            self.listener = keyboard.Listener(on_press=on_press)
            self.listener.start()
        except Exception as exc:
            self.append_log(f"[!] Global hotkey listener unavailable: {exc}")

    def closeEvent(self, event):
        if self._persist_settings:
            self.update_config_settings()
            settings_manager.save_settings()
        self.overlay_manager.close()
        self.worker.stop_macro()
        self.worker.wait(1000)
        if hasattr(self.worker, "vision") and self.worker.vision:
            self.worker.vision.close()
        if hasattr(self, "listener") and self.listener:
            try:
                self.listener.stop()
            except Exception:
                pass
        event.accept()


def main(load_user_settings=True):
    enable_windows_dpi_awareness()
    if load_user_settings:
        settings_manager.load_settings()
    app = QApplication(sys.argv)
    window = MainWindow(persist_settings=True)
    window.show()
    sys.exit(app.exec_())

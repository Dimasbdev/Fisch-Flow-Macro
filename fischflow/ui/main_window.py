"""
FischFlow Desktop GUI MainWindow & BotWorker (PyQt5).
"""

import sys
import time
import webbrowser
from pynput import keyboard
from pynput.keyboard import Key

from PyQt5.QtCore import QEvent, Qt, QThread, pyqtSignal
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
    QStackedWidget,
    QStyle,
    QSystemTrayIcon,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from fischflow import __version__
from fischflow.app import settings as settings_manager
from fischflow.app.appraiser import AutoAppraiseEngine
from fischflow.app.engine import FishingEngine
from fischflow.app.shake import AutoShakeEngine
from fischflow.app.updater import (
    GITHUB_RELEASES_URL,
    can_self_update_exe,
    check_for_updates,
    cleanup_stale_update_files,
    download_update_binary,
    launch_windows_self_replace,
)
from fischflow.core import config
from fischflow.core.controller import (
    BellonaController,
    FairyController,
    LullabyController,
    ReelController,
    StellarwaveController,
    _FastKeyboardAdapter,
    _FastMouseAdapter,
    format_fairy_key,
    key_matches_binding,
    normalize_fairy_key,
    normalize_hotkey,
    parse_fairy_key,
)
from fischflow.core.rods import list_rod_profiles, resolve_rod_name
from fischflow.platform import enable_windows_dpi_awareness, get_os_label
from fischflow.ui.appraise_panel import (
    build_appraise_panel,
    on_appraise_config_changed,
    sync_appraise_widgets_from_config,
)
from fischflow.ui.shake_panel import (
    build_shake_panel,
    on_shake_config_changed,
    sync_shake_widgets_from_config,
)
from fischflow.ui.overlay import ScreenOverlayManager
from fischflow.ui.styles import build_main_stylesheet
from fischflow.ui.widgets import LiveBarWidget, attach_rod_tuning_panels, build_stat_item
from fischflow.vision import GameVision, parse_color_list


class _UpdateCheckThread(QThread):
    sig_done = pyqtSignal(dict)

    def run(self):
        self.sig_done.emit(check_for_updates(current_version=__version__))


class _UpdateDownloadThread(QThread):
    sig_progress = pyqtSignal(int, int)
    sig_done = pyqtSignal(str)
    sig_error = pyqtSignal(str)

    def __init__(self, download_url):
        super().__init__()
        self.download_url = download_url

    def run(self):
        try:
            staged = download_update_binary(
                self.download_url,
                progress_cb=lambda done, total: self.sig_progress.emit(done, total),
            )
            self.sig_done.emit(staged)
        except Exception as exc:
            self.sig_error.emit(str(exc))


class BotWorker(QThread):
    sig_status = pyqtSignal(str, str)
    sig_state = pyqtSignal(str)
    sig_stats = pyqtSignal(int, int, int)
    sig_log = pyqtSignal(str)
    sig_vision = pyqtSignal(dict)
    sig_display = pyqtSignal(dict)
    sig_appraise_progress = pyqtSignal(dict)
    sig_shake_progress = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.vision = GameVision()
        self.vision.auto_detect_resolution()
        self.reel_ctrl = ReelController()
        self.mouse_ctrl = _FastMouseAdapter()
        self.bellona_ctrl = BellonaController(mouse_controller=self.mouse_ctrl)
        self.stellar_ctrl = StellarwaveController(mouse_controller=self.mouse_ctrl)
        self.lullaby_ctrl = LullabyController(mouse_controller=self.mouse_ctrl)
        self.kb_ctrl = _FastKeyboardAdapter()
        self.fairy_ctrl = FairyController(
            keyboard_controller=self.kb_ctrl,
            key=getattr(config, "FAIRY_KEY", "shift"),
            key_ms=getattr(config, "FAIRY_KEY_MS", 0),
        )

        self.running = False
        self.stop_requested = False
        self.state = "Idle / Paused"
        raw_mode = str(getattr(config, "APP_MODE", "fishing")).lower()
        self.app_mode = raw_mode if raw_mode in ("fishing", "appraise", "shake") else "fishing"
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
        self.appraise_engine = AutoAppraiseEngine(
            self,
            on_status=lambda s, c: self.sig_status.emit(s, c),
            on_state=self.set_state,
            on_log=lambda m: self.sig_log.emit(m),
            on_display=lambda env: self.sig_display.emit(env),
            on_progress=lambda p: self.sig_appraise_progress.emit(p),
        )
        self.shake_engine = AutoShakeEngine(
            self,
            on_status=lambda s, c: self.sig_status.emit(s, c),
            on_state=self.set_state,
            on_log=lambda m: self.sig_log.emit(m),
            on_progress=lambda p: self.sig_shake_progress.emit(p),
        )

    def active_engine(self):
        if self.app_mode == "appraise":
            return self.appraise_engine
        if self.app_mode == "shake":
            return self.shake_engine
        return self.engine

    def set_app_mode(self, mode: str) -> bool:
        raw = str(mode).lower()
        target = raw if raw in ("fishing", "appraise", "shake") else "fishing"
        if self.running:
            return False
        self.app_mode = target
        config.APP_MODE = target
        self.engine._wake_event.set()
        self.appraise_engine._wake_event.set()
        self.shake_engine._wake_event.set()
        return True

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
        self.active_engine().toggle_run()

    def request_toggle(self):
        self.active_engine().request_toggle()

    def start_macro(self):
        self.active_engine().start_macro()

    def pause_macro(self):
        self.active_engine().pause_macro()

    def stop_macro(self):
        self.engine.stop_macro()
        self.appraise_engine.stop_macro()
        self.shake_engine.stop_macro()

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
        while not self.stop_requested:
            try:
                self.active_engine().run_loop()
            except Exception as exc:
                try:
                    self.engine.release_all_inputs()
                except Exception:
                    pass
                try:
                    from fischflow.app.cli import write_crash_log
                    write_crash_log(exc)
                except Exception:
                    pass
                self.running = False
                self.sig_status.emit("PAUSED", "#f59e0b")
                self.sig_state.emit("Paused (Error)")
                self.sig_log.emit(f"[!] Worker recovered from error ({type(exc).__name__}: {exc}). Details saved to fischflow_crash.log.")
                time.sleep(0.5)


class MainWindow(QMainWindow):
    sig_hotkey_toggle = pyqtSignal()
    sig_hotkey_exit = pyqtSignal()

    _QT_KEY_TO_FAIRY = {
        Qt.Key_Shift: "shift",
        Qt.Key_Control: "ctrl",
        Qt.Key_Alt: "alt",
        Qt.Key_AltGr: "alt_r",
        Qt.Key_Space: "space",
        Qt.Key_Tab: "tab",
        Qt.Key_Backtab: "tab",
        Qt.Key_Return: "enter",
        Qt.Key_Enter: "enter",
        Qt.Key_CapsLock: "caps_lock",
        Qt.Key_Backspace: "backspace",
        Qt.Key_Up: "up",
        Qt.Key_Down: "down",
        Qt.Key_Left: "left",
        Qt.Key_Right: "right",
        Qt.Key_Home: "home",
        Qt.Key_End: "end",
        Qt.Key_PageUp: "page_up",
        Qt.Key_PageDown: "page_down",
        Qt.Key_Insert: "insert",
        Qt.Key_Delete: "delete",
        **{getattr(Qt, f"Key_F{n}"): f"f{n}" for n in range(1, 13)},
    }

    def __init__(self, persist_settings=False):
        super().__init__()
        self._persist_settings = bool(persist_settings)
        self._last_f5_t = 0.0
        self._binding_target = None
        self._hotkey_suppress_until = 0.0
        self._suppress_bind_key = None
        self._suppress_bind_until = 0.0
        self._update_info = None
        self._manual_update_check = False
        self._update_check_thread = None
        self._update_download_thread = None
        self._notified_update_version = None
        self._tray_icon = None

        if self._persist_settings and can_self_update_exe():
            cleanup_stale_update_files()

        self.setWindowTitle(f"FischFlow v{__version__}")
        self.resize(910, 705)
        self.setMinimumSize(895, 695)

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
        self.worker.sig_appraise_progress.connect(self.update_appraise_progress)
        self.worker.sig_shake_progress.connect(self.update_shake_progress)

        self.overlay_manager = ScreenOverlayManager()
        self.worker.sig_state.connect(self.overlay_manager.update_state)
        self.worker.sig_vision.connect(self.overlay_manager.update_vision)
        self.worker.sig_stats.connect(self.overlay_manager.update_stats)
        self.worker.sig_status.connect(self.overlay_manager.update_status)
        self.overlay_manager.set_special_rod(self.worker.special_rod)

        self.sig_hotkey_toggle.connect(self._on_hotkey_toggle, Qt.QueuedConnection)
        self.sig_hotkey_exit.connect(self._on_hotkey_exit, Qt.QueuedConnection)

        self.init_ui()
        self.init_global_hotkeys()
        self.refresh_display_check(log_result=False)
        self.worker.start()
        if self._persist_settings and getattr(config, "AUTO_CHECK_UPDATES", True):
            self.start_update_check(manual=False)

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

        # ── 1. Top Status Bar ────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(8)

        self.lbl_display_pill = QLabel("● Checking Roblox window...")
        self.lbl_display_pill.setStyleSheet(
            "background-color:#1d1d1d; color:#8a8a8a; border:1px solid #343434;"
            "padding:4px 10px; border-radius:6px; font-size:11px; font-weight:600; font-family:'Monospace';"
        )
        header.addWidget(self.lbl_display_pill)

        self.btn_resync = QPushButton("Resync")
        self.btn_resync.setObjectName("btn_ghost")
        self.btn_resync.setToolTip("Detect Roblox window, scaling (100%), resolution & fullscreen state")
        self.btn_resync.clicked.connect(lambda: self.refresh_display_check(log_result=True))
        header.addWidget(self.btn_resync)

        self.btn_mode_fishing = QPushButton("Fishing")
        self.btn_mode_fishing.clicked.connect(lambda: self.set_app_mode("fishing"))
        header.addWidget(self.btn_mode_fishing)

        self.btn_mode_appraise = QPushButton("Auto Appraise")
        self.btn_mode_appraise.clicked.connect(lambda: self.set_app_mode("appraise"))
        header.addWidget(self.btn_mode_appraise)

        self.btn_mode_shake = QPushButton("Auto Shake")
        self.btn_mode_shake.clicked.connect(lambda: self.set_app_mode("shake"))
        header.addWidget(self.btn_mode_shake)

        header.addStretch()

        self.chk_ontop = QCheckBox("Always on Top")
        self.chk_ontop.setChecked(getattr(config, "ALWAYS_ON_TOP", True))
        self.chk_ontop.stateChanged.connect(self.toggle_always_on_top)
        header.addWidget(self.chk_ontop)
        root.addLayout(header)

        # ── 1b. Non-intrusive Update Banner (hidden unless update available) ──
        self.update_banner = QFrame()
        self.update_banner.setObjectName("update_banner")
        self.update_banner.setStyleSheet(
            "QFrame#update_banner { background-color:#231f16; border:1px solid #5c4318; border-radius:8px; }"
        )
        banner_outer = QVBoxLayout(self.update_banner)
        banner_outer.setContentsMargins(12, 6, 12, 6)
        banner_outer.setSpacing(4)

        banner_lay = QHBoxLayout()
        banner_lay.setContentsMargins(0, 0, 0, 0)
        banner_lay.setSpacing(8)

        self.lbl_update_msg = QLabel("Update available")
        self.lbl_update_msg.setStyleSheet("color:#e6e6e6; font-size:12px; font-weight:600; background:transparent;")
        banner_lay.addWidget(self.lbl_update_msg, 1)

        self.btn_update_action = QPushButton("Update Now")
        self.btn_update_action.setStyleSheet(
            "QPushButton { background-color:#e0a030; color:#141414; border:none; border-radius:6px;"
            " padding:4px 12px; font-weight:700; font-size:11px; }"
            "QPushButton:hover { background-color:#eab048; }"
            "QPushButton:disabled { background-color:#6b5224; color:#bdbdbd; }"
        )
        self.btn_update_action.clicked.connect(self.on_update_action_clicked)
        banner_lay.addWidget(self.btn_update_action)

        self.btn_update_dismiss = QPushButton("Dismiss")
        self.btn_update_dismiss.setObjectName("btn_ghost")
        self.btn_update_dismiss.clicked.connect(self.dismiss_update_banner)
        banner_lay.addWidget(self.btn_update_dismiss)
        banner_outer.addLayout(banner_lay)

        self.lbl_update_notes = QLabel("")
        self.lbl_update_notes.setWordWrap(True)
        self.lbl_update_notes.setStyleSheet("color:#c7b999; font-size:11px; background:transparent;")
        self.lbl_update_notes.setVisible(False)
        banner_outer.addWidget(self.lbl_update_notes)

        self.update_banner.setVisible(False)
        root.addWidget(self.update_banner)

        # ── 2. Live Monitor & KPI Row ────────────────────────────────────────
        self.monitor_card = self._make_card()
        m_lay = QVBoxLayout(self.monitor_card)
        m_lay.setContentsMargins(12, 10, 12, 10)
        m_lay.setSpacing(8)

        m_hdr = QHBoxLayout()
        lbl_mon = QLabel("LIVE TRACKER")
        lbl_mon.setObjectName("section_title")
        m_hdr.addWidget(lbl_mon)
        m_hdr.addStretch()
        self.lbl_state = QLabel("")
        self.lbl_state.setStyleSheet("color:#8a8a8a; font-family:'Monospace'; font-size:11px;")
        m_hdr.addWidget(self.lbl_state)
        m_lay.addLayout(m_hdr)

        self.vision_widget = LiveBarWidget()
        m_lay.addWidget(self.vision_widget)

        stat_row = QHBoxLayout()
        stat_row.setSpacing(22)
        stat_row.setContentsMargins(2, 2, 2, 0)
        self.lbl_cycles = build_stat_item(stat_row, "Cycles", "0", "#e6e6e6")
        self.lbl_catches = build_stat_item(stat_row, "Success", "0", "#e6e6e6")
        self.lbl_fails = build_stat_item(stat_row, "Fails", "0", "#e6e6e6")
        self.lbl_accuracy = build_stat_item(stat_row, "Rate", "--", "#e6e6e6")
        stat_row.addStretch()
        m_lay.addLayout(stat_row)

        root.addWidget(self.monitor_card)

        # ── 3. Main Two-Column Content ───────────────────────────────────────
        columns = QHBoxLayout()
        columns.setSpacing(10)

        self.left_mode_stack = QStackedWidget()

        fishing_page = QWidget()
        left_col = QVBoxLayout(fishing_page)
        left_col.setContentsMargins(0, 0, 0, 0)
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
        timing_grid.setHorizontalSpacing(8)
        timing_grid.setVerticalSpacing(8)
        timing_grid.setColumnStretch(1, 1)
        timing_grid.setColumnMinimumWidth(2, 12)
        timing_grid.setColumnStretch(4, 1)

        timing_grid.addWidget(QLabel("Cast Hold (s)"), 0, 0, Qt.AlignVCenter)
        self.spin_cast = QDoubleSpinBox()
        self.spin_cast.setRange(0.2, 5.0)
        self.spin_cast.setSingleStep(0.1)
        self.spin_cast.setValue(config.CAST_HOLD_DURATION)
        self.spin_cast.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_cast, 0, 1)

        timing_grid.addWidget(QLabel("Bobber Wait (s)"), 0, 3, Qt.AlignVCenter)
        self.spin_bobber = QDoubleSpinBox()
        self.spin_bobber.setRange(0.2, 5.0)
        self.spin_bobber.setSingleStep(0.1)
        self.spin_bobber.setValue(config.BOBBER_WAIT_DELAY)
        self.spin_bobber.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_bobber, 0, 4)

        timing_grid.addWidget(QLabel("Restart Delay (s)"), 1, 0, Qt.AlignVCenter)
        self.spin_restart = QDoubleSpinBox()
        self.spin_restart.setRange(0.2, 5.0)
        self.spin_restart.setSingleStep(0.1)
        self.spin_restart.setValue(config.RESTART_DELAY)
        self.spin_restart.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_restart, 1, 1)

        timing_grid.addWidget(QLabel("Fail Guard (N)"), 1, 3, Qt.AlignVCenter)
        self.spin_max_fails = QSpinBox()
        self.spin_max_fails.setRange(2, 50)
        self.spin_max_fails.setValue(getattr(config, "MAX_CONSECUTIVE_FAILS", 6))
        self.spin_max_fails.setToolTip("Trigger cooldown / safety guard after N consecutive failures")
        self.spin_max_fails.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_max_fails, 1, 4)

        timing_grid.addWidget(QLabel("Cooldown (s)"), 2, 0, Qt.AlignVCenter)
        self.spin_safety_cooldown = QDoubleSpinBox()
        self.spin_safety_cooldown.setRange(5.0, 300.0)
        self.spin_safety_cooldown.setSingleStep(5.0)
        self.spin_safety_cooldown.setValue(getattr(config, "SAFETY_RETRY_COOLDOWN", 25.0))
        self.spin_safety_cooldown.setToolTip("Wait duration (seconds) during Safety Cooldown before auto-retrying")
        self.spin_safety_cooldown.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_safety_cooldown, 2, 1)

        timing_grid.addWidget(QLabel("Max Retries"), 2, 3, Qt.AlignVCenter)
        self.spin_safety_retries = QSpinBox()
        self.spin_safety_retries.setRange(1, 20)
        self.spin_safety_retries.setValue(getattr(config, "SAFETY_MAX_RETRIES", 3))
        self.spin_safety_retries.setToolTip("Max cooldown-retry cycles without a catch before hard Safety Pause")
        self.spin_safety_retries.valueChanged.connect(self.update_config_settings)
        timing_grid.addWidget(self.spin_safety_retries, 2, 4)

        cfg_lay.addLayout(timing_grid)

        self.chk_no_shake = QCheckBox("Bypass Shake (No Shake / Lure Speed > 100%)")
        self.chk_no_shake.setChecked(getattr(config, "NO_SHAKE", False))
        self.chk_no_shake.stateChanged.connect(self.update_config_settings)
        cfg_lay.addWidget(self.chk_no_shake)

        self.chk_overlay = QCheckBox("Mini HUD (On-screen status)")
        self.chk_overlay.setChecked(getattr(config, "ENABLE_SCREEN_OVERLAY", True))
        self.chk_overlay.setToolTip("Show or hide the top-left Mini HUD status & stats overlay")
        self.chk_overlay.stateChanged.connect(self.toggle_overlay)
        cfg_lay.addWidget(self.chk_overlay)

        self.chk_bar_overlay = QCheckBox("Floating Bar (Under minigame bar)")
        self.chk_bar_overlay.setChecked(getattr(config, "ENABLE_BAR_OVERLAY", True))
        self.chk_bar_overlay.setToolTip("Show or hide the floating tracking bar under the in-game minigame bar")
        self.chk_bar_overlay.stateChanged.connect(self.toggle_bar_overlay)
        cfg_lay.addWidget(self.chk_bar_overlay)

        self.chk_require_rod = QCheckBox("Verify rod on start (hotbar detection)")
        self.chk_require_rod.setChecked(config.REQUIRE_EQUIPPED_ROD)
        self.chk_require_rod.setToolTip("Pause if the hotbar looks empty. This check cannot tell which item is selected.")
        self.chk_require_rod.stateChanged.connect(self.update_config_settings)
        cfg_lay.addWidget(self.chk_require_rod)

        self.chk_focus_guard = QCheckBox("Focus Guard (Auto-pause if Roblox loses focus)")
        self.chk_focus_guard.setChecked(getattr(config, "FOCUS_GUARD_ENABLED", True))
        self.chk_focus_guard.stateChanged.connect(self.update_config_settings)
        cfg_lay.addWidget(self.chk_focus_guard)

        self.chk_safety_auto_retry = QCheckBox("AFK Auto-Retry (Cooldown then retry before Safety Pause)")
        self.chk_safety_auto_retry.setChecked(bool(getattr(config, "SAFETY_AUTO_RETRY", True)))
        self.chk_safety_auto_retry.setToolTip("Recommended for AFK: waits out temporary lag/popups before pausing permanently")
        self.chk_safety_auto_retry.stateChanged.connect(self.update_config_settings)
        cfg_lay.addWidget(self.chk_safety_auto_retry)
        self._sync_safety_retry_widgets()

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

        self.btn_check_update = QPushButton("Check Update")
        self.btn_check_update.setObjectName("btn_ghost")
        self.btn_check_update.clicked.connect(lambda: self.start_update_check(manual=True))
        save_row.addWidget(self.btn_check_update)

        self.lbl_settings_status = QLabel("")
        self.lbl_settings_status.setObjectName("muted")
        save_row.addWidget(self.lbl_settings_status, 1)
        cfg_lay.addLayout(save_row)

        left_col.addWidget(cfg_card)
        left_col.addStretch()

        self.appraise_page = build_appraise_panel(self)
        self.shake_page = build_shake_panel(self)
        self.left_mode_stack.addWidget(fishing_page)
        self.left_mode_stack.addWidget(self.appraise_page)
        self.left_mode_stack.addWidget(self.shake_page)
        columns.addWidget(self.left_mode_stack, 11)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        start_lbl = normalize_hotkey(getattr(config, "HOTKEY_START_PAUSE", "F5"), "F5")
        exit_lbl = normalize_hotkey(getattr(config, "HOTKEY_EXIT", "F6"), "F6")

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_toggle = QPushButton(f"START ({start_lbl})")
        self.btn_toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_toggle.clicked.connect(self.worker.request_toggle)
        btn_row.addWidget(self.btn_toggle, 3)

        self.btn_exit = QPushButton(f"Exit ({exit_lbl})")
        self.btn_exit.setObjectName("btn_stop")
        self.btn_exit.clicked.connect(self.close)
        btn_row.addWidget(self.btn_exit, 1)
        right_col.addLayout(btn_row)

        pre_card = self._make_card()
        pre_lay = QVBoxLayout(pre_card)
        pre_lay.setContentsMargins(12, 9, 12, 9)
        pre_lay.setSpacing(4)

        self.lbl_hold_reminder = QLabel(
            "<span style='color:#e0a030; font-weight:700;'>!</span> "
            "<span style='color:#e6e6e6; font-size:11px;'><b>Hold / equip your fishing rod first</b> before starting.</span>"
        )
        self.lbl_hold_reminder.setWordWrap(True)
        pre_lay.addWidget(self.lbl_hold_reminder)

        self.btn_checklist_toggle = QPushButton("▸ Setup checklist (camera, UI Nav \\, 100% scale)")
        self.btn_checklist_toggle.setObjectName("btn_accordion")
        self.btn_checklist_toggle.clicked.connect(self.toggle_checklist_details)
        pre_lay.addWidget(self.btn_checklist_toggle)

        self.checklist_details = QLabel(
            "<span style='color:#8a8a8a; font-size:11px;'>"
            "• Point camera slightly down toward the water.<br>"
            "• Enable Roblox UI Navigation (press <b>\\</b> once).<br>"
            "• Keep Roblox at <b>100% display scale</b> (Fullscreen 1920×1080 recommended)."
            "</span>"
        )
        self.checklist_details.setWordWrap(True)
        self.checklist_details.setVisible(False)
        pre_lay.addWidget(self.checklist_details)

        self.btn_hotkey_toggle = QPushButton(f"▸ Change hotkeys (Start: {start_lbl} · Exit: {exit_lbl})")
        self.btn_hotkey_toggle.setObjectName("btn_accordion")
        self.btn_hotkey_toggle.clicked.connect(self.toggle_hotkey_panel)
        pre_lay.addWidget(self.btn_hotkey_toggle)

        self.hotkey_panel = QWidget()
        hk_lay = QVBoxLayout(self.hotkey_panel)
        hk_lay.setContentsMargins(0, 4, 0, 2)
        hk_lay.setSpacing(6)

        lbl_hk_hint = QLabel("Click a button, then press any key (Esc cancels):")
        lbl_hk_hint.setStyleSheet("color:#8a8a8a; font-size:11px;")
        lbl_hk_hint.setWordWrap(True)
        hk_lay.addWidget(lbl_hk_hint)

        hotkey_row = QHBoxLayout()
        hotkey_row.setSpacing(8)

        lbl_hk_start = QLabel("Start/Pause:")
        lbl_hk_start.setObjectName("muted")
        hotkey_row.addWidget(lbl_hk_start)
        self.btn_bind_start_hotkey = QPushButton(f"Change ({start_lbl})")
        self.btn_bind_start_hotkey.setObjectName("btn_ghost")
        self.btn_bind_start_hotkey.setToolTip("Click then press any key to change Start / Pause hotkey")
        self.btn_bind_start_hotkey.clicked.connect(lambda: self.toggle_key_capture("start_pause"))
        hotkey_row.addWidget(self.btn_bind_start_hotkey)

        hotkey_row.addStretch()

        lbl_hk_exit = QLabel("Exit:")
        lbl_hk_exit.setObjectName("muted")
        hotkey_row.addWidget(lbl_hk_exit)
        self.btn_bind_exit_hotkey = QPushButton(f"Change ({exit_lbl})")
        self.btn_bind_exit_hotkey.setObjectName("btn_ghost")
        self.btn_bind_exit_hotkey.setToolTip("Click then press any key to change Exit / Close hotkey")
        self.btn_bind_exit_hotkey.clicked.connect(lambda: self.toggle_key_capture("exit"))
        hotkey_row.addWidget(self.btn_bind_exit_hotkey)

        hk_lay.addLayout(hotkey_row)
        self.hotkey_panel.setVisible(False)
        pre_lay.addWidget(self.hotkey_panel)
        right_col.addWidget(pre_card)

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

        self.append_log(
            f"[✓] FischFlow v{__version__} initialized ({get_os_label()}). Hold your rod first, then press {start_lbl} to start."
        )

        initial_rod = resolve_rod_name(getattr(config, "SPECIAL_ROD", "None"))
        profiles = list_rod_profiles()
        for i, profile in enumerate(profiles):
            if profile.name == initial_rod:
                self.combo_rod.setCurrentIndex(i)
                break

        self.set_app_mode(getattr(config, "APP_MODE", "fishing"))

    def toggle_checklist_details(self):
        if not hasattr(self, "checklist_details"):
            return
        expanded = not self.checklist_details.isVisible()
        self.checklist_details.setVisible(expanded)
        prefix = "▾" if expanded else "▸"
        self.btn_checklist_toggle.setText(f"{prefix} Setup checklist (camera, UI Nav \\, 100% scale)")

    def toggle_hotkey_panel(self):
        if not hasattr(self, "hotkey_panel"):
            return
        expanded = self.hotkey_panel.isHidden()
        self.hotkey_panel.setVisible(expanded)
        self._sync_hotkey_labels()

    def on_rod_profile_changed(self, _idx):
        rod_text = resolve_rod_name(self.combo_rod.currentText())
        self.worker.set_special_rod(rod_text)
        self.overlay_manager.set_special_rod(rod_text)
        if hasattr(self, "lbl_shake_rod"):
            self.lbl_shake_rod.setText(rod_text)

        if hasattr(self, "rod_tuning_slot"):
            rod_page_map = {
                "Tryhard Rod": self.tryhard_group,
                "Astraeus Serenade": self.astraeus_group,
                "Bellona's Waraxe": self.bellona_group,
                "Black Fairy": self.fairy_group,
                "Stellarwave Melody": self.stellarwave_group,
                "Santa's Wishkeeper": self.wishkeeper_group,
                "Requiem": self.requiem_group,
            }
            self.rod_tuning_slot.setCurrentWidget(rod_page_map.get(rod_text, self.rod_tuning_placeholder))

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

    def _set_fairy_combo_text(self, label: str):
        if not hasattr(self, "combo_fairy_key"):
            return
        self.combo_fairy_key.blockSignals(True)
        try:
            idx = self.combo_fairy_key.findText(label, Qt.MatchFixedString)
            if idx >= 0:
                self.combo_fairy_key.setCurrentIndex(idx)
            else:
                self.combo_fairy_key.addItem(label)
                self.combo_fairy_key.setCurrentIndex(self.combo_fairy_key.count() - 1)
        finally:
            self.combo_fairy_key.blockSignals(False)

    def _apply_fairy_key_state(self, key_str: str, key_ms: int):
        config.FAIRY_KEY_MS = key_ms
        config.FAIRY_KEY = key_str
        if hasattr(self.worker, "fairy_ctrl") and self.worker.fairy_ctrl:
            self.worker.fairy_ctrl.key_ms = key_ms
            self.worker.fairy_ctrl.set_key(key_str)
        if hasattr(self.worker.vision, "fairy_scanner") and self.worker.vision.fairy_scanner:
            self.worker.vision.fairy_scanner.key_ms = key_ms
            self.worker.vision.fairy_scanner.key = key_str

    def update_fairy_config(self):
        val = self.spin_fairy_key_ms.value()
        raw_text = self.combo_fairy_key.currentText() if hasattr(self, "combo_fairy_key") else getattr(config, "FAIRY_KEY", "shift")
        parsed = parse_fairy_key(raw_text)
        key_str = parsed[1] if parsed is not None else getattr(config, "FAIRY_KEY", "shift")
        self._apply_fairy_key_state(key_str, val)

    def update_stellarwave_config(self):
        if hasattr(self, "chk_stellar_click_signs"):
            config.STELLARWAVE_CLICK_SIGNS = self.chk_stellar_click_signs.isChecked()
        if hasattr(self, "spin_stellar_stopping"):
            config.STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER = self.spin_stellar_stopping.value()

    def update_wishkeeper_config(self):
        if hasattr(self, "chk_wk_collect_gifts"):
            config.WISHKEEPER_COLLECT_GIFTS = self.chk_wk_collect_gifts.isChecked()
        if hasattr(self, "spin_wk_hold_s"):
            config.WISHKEEPER_GIFT_HOLD_S = self.spin_wk_hold_s.value()
        if hasattr(self, "spin_wk_stopping"):
            config.WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER = self.spin_wk_stopping.value()

    def update_requiem_config(self):
        if hasattr(self, "chk_req_rhythm_tap"):
            config.REQUIEM_RHYTHM_TAP = self.chk_req_rhythm_tap.isChecked()
        if hasattr(self, "spin_req_delay_ms"):
            config.REQUIEM_ACTION_DELAY_MS = self.spin_req_delay_ms.value()
        if hasattr(self, "spin_req_stopping"):
            config.REQUIEM_STOPPING_DISTANCE_MULTIPLIER = self.spin_req_stopping.value()

    def on_fairy_key_text_changed(self, text):
        if not hasattr(self, "combo_fairy_key"):
            return
        le = self.combo_fairy_key.lineEdit()
        if le is not None and le.hasFocus():
            return
        if parse_fairy_key(text) is not None:
            self.update_fairy_config()

    def on_fairy_key_editing_finished(self):
        if not hasattr(self, "combo_fairy_key"):
            return
        parsed = parse_fairy_key(self.combo_fairy_key.currentText())
        if parsed is None:
            self._set_fairy_combo_text(format_fairy_key(getattr(config, "FAIRY_KEY", "shift")))
            return
        self._set_fairy_combo_text(parsed[2])
        self._apply_fairy_key_state(parsed[1], self.spin_fairy_key_ms.value())

    @classmethod
    def qt_key_event_to_name(cls, event):
        k = event.key()
        if k in cls._QT_KEY_TO_FAIRY:
            return cls._QT_KEY_TO_FAIRY[k]
        if Qt.Key_A <= k <= Qt.Key_Z:
            return chr(ord("a") + (k - Qt.Key_A))
        if Qt.Key_0 <= k <= Qt.Key_9:
            return chr(ord("0") + (k - Qt.Key_0))
        txt = event.text()
        if txt and len(txt) == 1 and txt.isprintable() and not txt.isspace():
            return txt.lower()
        return None

    @property
    def _binding_fairy_key(self):
        return self._binding_target is not None

    @_binding_fairy_key.setter
    def _binding_fairy_key(self, value):
        self._binding_target = "fairy" if value else None

    def _hotkey_labels(self):
        return (
            normalize_hotkey(getattr(config, "HOTKEY_START_PAUSE", "F5"), "F5"),
            normalize_hotkey(getattr(config, "HOTKEY_EXIT", "F6"), "F6"),
        )

    def _sync_hotkey_labels(self):
        start_lbl, exit_lbl = self._hotkey_labels()
        if hasattr(self, "btn_toggle"):
            is_running = (self.btn_toggle.objectName() == "btn_pause")
            self.btn_toggle.setText(f"{'PAUSE' if is_running else 'START'} ({start_lbl})")
        if hasattr(self, "btn_exit"):
            self.btn_exit.setText(f"Exit ({exit_lbl})")
        if hasattr(self, "btn_hotkey_toggle"):
            expanded = hasattr(self, "hotkey_panel") and (not self.hotkey_panel.isHidden())
            prefix = "▾" if expanded else "▸"
            self.btn_hotkey_toggle.setText(f"{prefix} Change hotkeys (Start: {start_lbl} · Exit: {exit_lbl})")
        if hasattr(self, "btn_bind_start_hotkey") and self._binding_target != "start_pause":
            self.btn_bind_start_hotkey.setText(f"Change ({start_lbl})")
        if hasattr(self, "btn_bind_exit_hotkey") and self._binding_target != "exit":
            self.btn_bind_exit_hotkey.setText(f"Change ({exit_lbl})")

    def _capture_button_for_target(self, target):
        if target == "fairy":
            return getattr(self, "btn_bind_fairy_key", None), "Bind Key"
        if target == "start_pause":
            return getattr(self, "btn_bind_start_hotkey", None), f"Change ({self._hotkey_labels()[0]})"
        if target == "exit":
            return getattr(self, "btn_bind_exit_hotkey", None), f"Change ({self._hotkey_labels()[1]})"
        return None, ""

    def _stop_key_capture(self, suppress_sec=0.0, captured_key=None):
        now = time.monotonic()
        if suppress_sec > 0.0:
            self._hotkey_suppress_until = max(getattr(self, "_hotkey_suppress_until", 0.0), now + float(suppress_sec))
        if captured_key:
            self._suppress_bind_key = captured_key
            self._suppress_bind_until = max(getattr(self, "_suppress_bind_until", 0.0), now + 2.0)
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        prev_target = self._binding_target
        self._binding_target = None
        for tgt in (prev_target, "fairy", "start_pause", "exit"):
            btn, default_text = self._capture_button_for_target(tgt)
            if btn is not None:
                btn.setText(default_text)
                btn.setObjectName("btn_ghost")
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    _stop_fairy_key_capture = _stop_key_capture

    def toggle_key_capture(self, target):
        if self._binding_target == target:
            self._stop_key_capture()
            return
        self._stop_key_capture()
        self._binding_target = target
        btn, _ = self._capture_button_for_target(target)
        if btn is not None:
            btn.setText("Press any key...")
            btn.setObjectName("btn_bind_active")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.setFocus()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def toggle_fairy_key_capture(self):
        self.toggle_key_capture("fairy")

    def eventFilter(self, obj, event):
        if self._binding_target is not None:
            active_target = self._binding_target
            active_btn, _ = self._capture_button_for_target(active_target)
            et = event.type()
            if et == QEvent.ShortcutOverride:
                event.accept()
                return True
            if et == QEvent.KeyPress:
                if hasattr(event, "isAutoRepeat") and event.isAutoRepeat():
                    return True
                if event.key() == Qt.Key_Escape:
                    self._stop_key_capture(suppress_sec=0.35)
                    return True
                mapped = self.qt_key_event_to_name(event)
                if mapped:
                    # Suppress global hook before clearing _binding_target so Windows pynput races/repeats cannot fire immediately
                    self._stop_key_capture(suppress_sec=0.65, captured_key=mapped)
                    if active_target == "fairy":
                        label = format_fairy_key(mapped)
                        self._set_fairy_combo_text(label)
                        self._apply_fairy_key_state(mapped, self.spin_fairy_key_ms.value())
                        self.append_log(f"[*] Black Fairy Ability Key bound to: {label.upper()}")
                        s_canon = normalize_fairy_key(getattr(config, "HOTKEY_START_PAUSE", "F5"), "f5")
                        e_canon = normalize_fairy_key(getattr(config, "HOTKEY_EXIT", "F6"), "f6")
                        if mapped in (s_canon, e_canon):
                            self.append_log(f"[!] Note: {label.upper()} also triggers FischFlow Start/Exit hotkey.")
                    elif active_target == "start_pause":
                        e_canon = normalize_fairy_key(getattr(config, "HOTKEY_EXIT", "F6"), "f6")
                        if mapped == e_canon:
                            self.append_log("[!] Start/Pause hotkey cannot match Exit hotkey.")
                        else:
                            lbl = normalize_hotkey(mapped, "F5")
                            config.HOTKEY_START_PAUSE = lbl
                            self._sync_hotkey_labels()
                            self.append_log(f"[*] Start / Pause hotkey set to: {lbl}")
                            if lbl == "F4":
                                self.append_log("[!] Tip: Don't hold Alt when pressing F4 while FischFlow is focused (Alt+F4 closes Windows apps).")
                    elif active_target == "exit":
                        s_canon = normalize_fairy_key(getattr(config, "HOTKEY_START_PAUSE", "F5"), "f5")
                        if mapped == s_canon:
                            self.append_log("[!] Exit hotkey cannot match Start/Pause hotkey.")
                        else:
                            lbl = normalize_hotkey(mapped, "F6")
                            config.HOTKEY_EXIT = lbl
                            self._sync_hotkey_labels()
                            self.append_log(f"[*] Exit hotkey set to: {lbl}")
                return True
            if et == QEvent.MouseButtonPress and obj is not active_btn:
                self._stop_key_capture()
                return False
        return super().eventFilter(obj, event)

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
        self.overlay_manager.set_hud_enabled(enabled)

    def toggle_bar_overlay(self, state):
        enabled = (state == Qt.Checked)
        config.ENABLE_BAR_OVERLAY = enabled
        self.overlay_manager.set_bar_enabled(enabled)

    def _sync_safety_retry_widgets(self):
        enabled = self.chk_safety_auto_retry.isChecked() if hasattr(self, "chk_safety_auto_retry") else True
        if hasattr(self, "spin_safety_cooldown"):
            self.spin_safety_cooldown.setEnabled(enabled)
        if hasattr(self, "spin_safety_retries"):
            self.spin_safety_retries.setEnabled(enabled)

    def update_config_settings(self):
        config.CAST_HOLD_DURATION = self.spin_cast.value()
        config.BOBBER_WAIT_DELAY = self.spin_bobber.value()
        config.RESTART_DELAY = self.spin_restart.value()
        config.AUTO_ZOOM_CAMERA = False
        if hasattr(self, "chk_require_rod"):
            config.REQUIRE_EQUIPPED_ROD = self.chk_require_rod.isChecked()
        if hasattr(self, "spin_max_fails"):
            config.MAX_CONSECUTIVE_FAILS = self.spin_max_fails.value()
        if hasattr(self, "spin_safety_cooldown"):
            config.SAFETY_RETRY_COOLDOWN = self.spin_safety_cooldown.value()
        if hasattr(self, "spin_safety_retries"):
            config.SAFETY_MAX_RETRIES = self.spin_safety_retries.value()
        if hasattr(self, "chk_no_shake"):
            config.NO_SHAKE = self.chk_no_shake.isChecked()
        if hasattr(self, "chk_overlay"):
            config.ENABLE_SCREEN_OVERLAY = self.chk_overlay.isChecked()
        if hasattr(self, "chk_bar_overlay"):
            config.ENABLE_BAR_OVERLAY = self.chk_bar_overlay.isChecked()
        if hasattr(self, "chk_focus_guard"):
            config.FOCUS_GUARD_ENABLED = self.chk_focus_guard.isChecked()
        if hasattr(self, "chk_safety_auto_retry"):
            config.SAFETY_AUTO_RETRY = self.chk_safety_auto_retry.isChecked()
            self._sync_safety_retry_widgets()
        self.update_stellarwave_config()
        self.update_wishkeeper_config()
        self.update_requiem_config()
        on_appraise_config_changed(self)
        on_shake_config_changed(self)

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
            self.spin_safety_cooldown,
            self.spin_safety_retries,
            self.chk_no_shake,
            self.chk_overlay,
            self.chk_bar_overlay,
            self.chk_require_rod,
            self.chk_focus_guard,
            self.chk_safety_auto_retry,
            self.chk_ontop,
            self.txt_try_bar_col,
            self.spin_try_bar_tol,
            self.txt_try_fish_col,
            self.spin_try_fish_tol,
            self.txt_try_track_col,
            self.spin_try_track_tol,
            self.spin_try_stopping,
            self.txt_ast_left_col,
            self.txt_ast_right_col,
            self.txt_ast_fish_col,
            self.spin_ast_bar_tol,
            self.spin_ast_fish_tol,
            self.spin_fairy_key_ms,
            self.combo_fairy_key,
            self.chk_stellar_click_signs,
            self.spin_stellar_stopping,
            self.chk_wk_collect_gifts,
            self.spin_wk_hold_s,
            self.spin_wk_stopping,
            self.chk_req_rhythm_tap,
            self.spin_req_delay_ms,
            self.spin_req_stopping,
            self.combo_rod,
        ]
        for w in widgets_to_sync:
            w.blockSignals(True)
        try:
            self.spin_cast.setValue(config.CAST_HOLD_DURATION)
            self.spin_bobber.setValue(config.BOBBER_WAIT_DELAY)
            self.spin_restart.setValue(config.RESTART_DELAY)
            self.spin_max_fails.setValue(config.MAX_CONSECUTIVE_FAILS)
            self.spin_safety_cooldown.setValue(config.SAFETY_RETRY_COOLDOWN)
            self.spin_safety_retries.setValue(config.SAFETY_MAX_RETRIES)
            self.chk_no_shake.setChecked(config.NO_SHAKE)
            self.chk_overlay.setChecked(config.ENABLE_SCREEN_OVERLAY)
            self.chk_bar_overlay.setChecked(config.ENABLE_BAR_OVERLAY)
            self.chk_require_rod.setChecked(config.REQUIRE_EQUIPPED_ROD)
            self.chk_focus_guard.setChecked(config.FOCUS_GUARD_ENABLED)
            self.chk_safety_auto_retry.setChecked(config.SAFETY_AUTO_RETRY)
            self.chk_ontop.setChecked(config.ALWAYS_ON_TOP)
            self._sync_safety_retry_widgets()

            self.txt_try_bar_col.setText(config.TRYHARD_BAR_COLORS)
            self.spin_try_bar_tol.setValue(config.TRYHARD_BAR_TOLERANCE)
            self.txt_try_fish_col.setText(config.TRYHARD_FISH_COLORS)
            self.spin_try_fish_tol.setValue(config.TRYHARD_FISH_TOLERANCE)
            self.txt_try_track_col.setText(config.TRYHARD_TRACK_COLORS)
            self.spin_try_track_tol.setValue(config.TRYHARD_TRACK_TOLERANCE)
            self.spin_try_stopping.setValue(config.TRYHARD_STOPPING_DISTANCE_MULTIPLIER)

            self.txt_ast_left_col.setText(config.ASTRAEUS_BAR_LEFT_COLORS)
            self.txt_ast_right_col.setText(config.ASTRAEUS_BAR_RIGHT_COLORS)
            self.txt_ast_fish_col.setText(config.ASTRAEUS_FISH_COLORS)
            self.spin_ast_bar_tol.setValue(config.ASTRAEUS_BAR_TOLERANCE)
            self.spin_ast_fish_tol.setValue(config.ASTRAEUS_FISH_TOLERANCE)

            self.spin_fairy_key_ms.setValue(config.FAIRY_KEY_MS)
            self._set_fairy_combo_text(format_fairy_key(config.FAIRY_KEY))
            self.chk_stellar_click_signs.setChecked(config.STELLARWAVE_CLICK_SIGNS)
            self.spin_stellar_stopping.setValue(config.STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER)
            self.chk_wk_collect_gifts.setChecked(config.WISHKEEPER_COLLECT_GIFTS)
            self.spin_wk_hold_s.setValue(config.WISHKEEPER_GIFT_HOLD_S)
            self.spin_wk_stopping.setValue(config.WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER)
            self.chk_req_rhythm_tap.setChecked(config.REQUIEM_RHYTHM_TAP)
            self.spin_req_delay_ms.setValue(config.REQUIEM_ACTION_DELAY_MS)
            self.spin_req_stopping.setValue(config.REQUIEM_STOPPING_DISTANCE_MULTIPLIER)
            self.combo_rod.setCurrentIndex(0)
        finally:
            for w in widgets_to_sync:
                w.blockSignals(False)

        self.update_astraeus_config()
        self.update_fairy_config()
        self.update_stellarwave_config()
        self.update_wishkeeper_config()
        self.update_requiem_config()
        sync_appraise_widgets_from_config(self)
        sync_shake_widgets_from_config(self)
        self.set_app_mode(getattr(config, "APP_MODE", "fishing"))
        self._sync_hotkey_labels()
        if bool(self.windowFlags() & Qt.WindowStaysOnTopHint) != bool(config.ALWAYS_ON_TOP):
            self.toggle_always_on_top(Qt.Checked if config.ALWAYS_ON_TOP else Qt.Unchecked)
        self.overlay_manager.set_hud_enabled(config.ENABLE_SCREEN_OVERLAY)
        self.overlay_manager.set_bar_enabled(config.ENABLE_BAR_OVERLAY)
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
        w = env.get("width", config.SCREEN_WIDTH)
        h = env.get("height", config.SCREEN_HEIGHT)
        scale_pct = env.get("scale_pct", 100)
        scale_ok = env.get("scale_ok", True)
        roblox_found = bool(env.get("roblox_found", False))

        if roblox_found and scale_ok and env.get("is_fullscreen"):
            text = f"● Roblox Ready · {w}×{h}"
            style = (
                "background-color:#242424; color:#e6e6e6; border:1px solid #3c3c3c;"
                "padding:4px 10px; border-radius:6px; font-size:11px; font-weight:600; font-family:'Monospace';"
            )
        elif roblox_found:
            warn_s = f" · Scale {scale_pct}%!" if not scale_ok else " · Windowed"
            text = f"● Roblox Connected · {w}×{h}{warn_s}"
            style = (
                "background-color:#2c2210; color:#e0a030; border:1px solid #6b4e1b;"
                "padding:4px 10px; border-radius:6px; font-size:11px; font-weight:600; font-family:'Monospace';"
            )
        else:
            text = f"● Roblox not found · Fallback {w}×{h}"
            style = (
                "background-color:#261616; color:#e5534b; border:1px solid #5c2624;"
                "padding:4px 10px; border-radius:6px; font-size:11px; font-weight:600; font-family:'Monospace';"
            )
        self.lbl_display_pill.setText(text)
        self.lbl_display_pill.setStyleSheet(style)
        if hasattr(self, "overlay_manager") and self.overlay_manager:
            self.overlay_manager.recalculate_geometry()

    def update_status(self, text, color):
        if hasattr(self, "btn_toggle"):
            start_lbl, _ = self._hotkey_labels()
            if text == "RUNNING":
                self.btn_toggle.setText(f"PAUSE ({start_lbl})")
                self.btn_toggle.setObjectName("btn_pause")
            else:
                self.btn_toggle.setText(f"START ({start_lbl})")
                self.btn_toggle.setObjectName("")
                if hasattr(self, "vision_widget"):
                    self.vision_widget.update_vision({"active": False})
            self.btn_toggle.style().unpolish(self.btn_toggle)
            self.btn_toggle.style().polish(self.btn_toggle)

    def set_app_mode(self, mode: str):
        raw = str(mode).lower()
        target = raw if raw in ("fishing", "appraise", "shake") else "fishing"
        if getattr(self.worker, "running", False) and self.worker.app_mode != target:
            self.append_log("[!] Pause first before switching modes.")
            return
        self.worker.set_app_mode(target)
        is_fishing = (target == "fishing")
        is_appraise = (target == "appraise")
        is_shake = (target == "shake")

        if hasattr(self, "monitor_card"):
            self.monitor_card.setVisible(is_fishing)
        if hasattr(self, "left_mode_stack"):
            page_idx = 0 if is_fishing else (1 if is_appraise else 2)
            self.left_mode_stack.setCurrentIndex(page_idx)

        for btn, active in (
            (getattr(self, "btn_mode_fishing", None), is_fishing),
            (getattr(self, "btn_mode_appraise", None), is_appraise),
            (getattr(self, "btn_mode_shake", None), is_shake),
        ):
            if btn is not None:
                btn.setObjectName("btn_mode_active" if active else "btn_ghost")
                btn.style().unpolish(btn)
                btn.style().polish(btn)

        if hasattr(self, "lbl_hold_reminder"):
            if is_appraise:
                self.lbl_hold_reminder.setText(
                    "<span style='color:#e0a030; font-weight:700;'>!</span> "
                    "<span style='color:#e6e6e6; font-size:11px;'><b>Hold your fish &amp; stand near Appraiser</b> (<code>[E] Talk</code>) before starting.</span>"
                )
            elif is_shake:
                self.lbl_hold_reminder.setText(
                    "<span style='color:#e0a030; font-weight:700;'>!</span> "
                    "<span style='color:#e6e6e6; font-size:11px;'><b>Enable UI Navigation (<code>\\</code>) in Roblox</b> before casting &amp; pressing start.</span>"
                )
            else:
                self.lbl_hold_reminder.setText(
                    "<span style='color:#e0a030; font-weight:700;'>!</span> "
                    "<span style='color:#e6e6e6; font-size:11px;'><b>Hold / equip your fishing rod first</b> before starting.</span>"
                )
        if hasattr(self, "btn_checklist_toggle"):
            self.btn_checklist_toggle.setVisible(is_fishing)
        if hasattr(self, "checklist_details") and not is_fishing:
            self.checklist_details.setVisible(False)

    def update_shake_progress(self, info: dict):
        if not isinstance(info, dict):
            return
        if hasattr(self, "lbl_shake_bites"):
            self.lbl_shake_bites.setText(str(info.get("bites", 0)))
        if hasattr(self, "lbl_shake_presses"):
            self.lbl_shake_presses.setText(str(info.get("presses", 0)))
        if hasattr(self, "lbl_shake_status"):
            st = info.get("status") or ""
            if st:
                self.lbl_shake_status.setText(st)

    def update_appraise_progress(self, info: dict):
        if not isinstance(info, dict):
            return
        cur = str(
            info.get("currency")
            or ("S$" if str(getattr(config, "APPRAISE_NPC_MODE", "auto")).lower() == "shady" else "C$")
        )
        if hasattr(self, "lbl_app_rolls"):
            self.lbl_app_rolls.setText(str(info.get("rolls", 0)))
        if hasattr(self, "lbl_app_spent"):
            spent = int(info.get("spent", 0) or 0)
            self.lbl_app_spent.setText(f"{spent:,} {cur}")
        if hasattr(self, "lbl_app_next"):
            nxt = info.get("next_cost")
            self.lbl_app_next.setText(f"{int(nxt):,} {cur}" if nxt is not None else "--")
        if hasattr(self, "lbl_appraise_last"):
            last_s = info.get("last") or "--"
            self.lbl_appraise_last.setText(last_s)

    def update_state_label(self, state_text):
        low = str(state_text).strip().lower()
        if low in ("", "idle", "idle / paused"):
            self.lbl_state.setText("")
            if hasattr(self, "lbl_appraise_state"):
                self.lbl_appraise_state.setText("")
            if hasattr(self, "lbl_shake_state"):
                self.lbl_shake_state.setText("")
            return
        if "target hit" in low or "bite" in low:
            col = "#3fb950"
        elif "safety" in low or "lost" in low or "closed" in low or "equip" in low or "not found" in low or "select target" in low:
            col = "#e5534b"
        elif "cooldown" in low or "unstick" in low or "budget" in low or "max rolls" in low:
            col = "#e0a030"
        else:
            col = "#8a8a8a"
        self.lbl_state.setStyleSheet(f"color:{col}; font-family:'Monospace'; font-size:11px;")
        self.lbl_state.setText(state_text)
        if hasattr(self, "lbl_appraise_state"):
            self.lbl_appraise_state.setStyleSheet(f"color:{col}; font-family:'Monospace'; font-size:11px;")
            self.lbl_appraise_state.setText(state_text)
        if hasattr(self, "lbl_shake_state"):
            self.lbl_shake_state.setStyleSheet(f"color:{col}; font-family:'Monospace'; font-size:11px;")
            self.lbl_shake_state.setText(state_text)

    def update_stats(self, cycles, catches, fails):
        self.lbl_cycles.setText(str(cycles))
        self.lbl_catches.setText(str(catches))
        self.lbl_fails.setText(str(fails))

        cat_col = "#3fb950" if catches > 0 else "#e6e6e6"
        fail_col = "#e5534b" if fails > 0 else "#e6e6e6"
        self.lbl_catches.setStyleSheet(f"color:{cat_col}; font-size:13px; font-weight:700; font-family:'Monospace';")
        self.lbl_fails.setStyleSheet(f"color:{fail_col}; font-size:13px; font-weight:700; font-family:'Monospace';")

        total = catches + fails
        if total == 0:
            self.lbl_accuracy.setText("--")
        else:
            rate = (catches / total) * 100.0
            self.lbl_accuracy.setText(f"{rate:.0f}%")

    def append_log(self, text):
        self.txt_log.append(text)
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def update_vision(self, info):
        if self.isMinimized():
            return
        if info.get("active", False) and not getattr(self.worker, "running", False):
            return
        now = time.perf_counter()
        last = getattr(self, "_last_gui_vision_t", 0.0)
        min_dt = (
            0.066
            if (getattr(config, "ENABLE_SCREEN_OVERLAY", True) or getattr(config, "ENABLE_BAR_OVERLAY", True))
            else 0.033
        )
        if not info.get("active", False) or (now - last) >= min_dt:
            self._last_gui_vision_t = now
            self.vision_widget.update_vision(info)

    def _on_hotkey_toggle(self):
        if self._binding_fairy_key:
            return
        now = time.monotonic()
        if (now - self._last_f5_t) < 0.25:
            return
        self._last_f5_t = now
        self.worker.request_toggle()

    def _on_hotkey_exit(self):
        if self._binding_target is not None or time.monotonic() < getattr(self, "_hotkey_suppress_until", 0.0):
            return
        _, exit_lbl = self._hotkey_labels()
        self.append_log(f"[!] Exit hotkey ({exit_lbl}) triggered — closing FischFlow...")
        self.close()

    def _handle_global_key_press(self, key):
        try:
            if self._binding_target is not None:
                return
            now = time.monotonic()
            if now < getattr(self, "_hotkey_suppress_until", 0.0):
                return
            suppress_key = getattr(self, "_suppress_bind_key", None)
            if suppress_key is not None and now < getattr(self, "_suppress_bind_until", 0.0):
                if key_matches_binding(key, suppress_key):
                    return
            if key_matches_binding(key, getattr(config, "HOTKEY_START_PAUSE", "F5")):
                self.sig_hotkey_toggle.emit()
            elif key_matches_binding(key, getattr(config, "HOTKEY_EXIT", "F6")):
                self.sig_hotkey_exit.emit()
        except Exception:
            pass

    def _handle_global_key_release(self, key):
        try:
            suppress_key = getattr(self, "_suppress_bind_key", None)
            if suppress_key is not None and key_matches_binding(key, suppress_key):
                self._suppress_bind_key = None
                self._suppress_bind_until = 0.0
        except Exception:
            pass

    def init_global_hotkeys(self):
        self.listener = None
        try:
            self.listener = keyboard.Listener(
                on_press=self._handle_global_key_press,
                on_release=self._handle_global_key_release,
            )
            self.listener.start()
        except Exception as exc:
            self.append_log(f"[!] Global hotkey listener unavailable: {exc}")

    def start_update_check(self, manual=False):
        if self._update_check_thread is not None and self._update_check_thread.isRunning():
            return
        if self._update_download_thread is not None and self._update_download_thread.isRunning():
            return
        self._manual_update_check = bool(manual)
        if manual and hasattr(self, "btn_check_update"):
            self.btn_check_update.setEnabled(False)
            self.btn_check_update.setText("Checking...")
        thread = _UpdateCheckThread(self)
        thread.sig_done.connect(self.on_update_check_finished)
        thread.finished.connect(lambda: self._clear_update_thread("_update_check_thread", thread))
        self._update_check_thread = thread
        thread.start()

    def _clear_update_thread(self, attr_name, thread):
        if getattr(self, attr_name, None) is thread:
            setattr(self, attr_name, None)

    def on_update_check_finished(self, info):
        if hasattr(self, "btn_check_update"):
            self.btn_check_update.setEnabled(True)
            self.btn_check_update.setText("Check Update")

        if not info.get("ok"):
            if self._manual_update_check:
                self.lbl_settings_status.setText("Check failed")
                self.append_log(f"[!] Update check failed: {info.get('error') or 'network error'}")
            return

        if info.get("update_available"):
            self._update_info = info
            latest = info.get("latest_version") or info.get("tag_name") or "?"
            if can_self_update_exe() and info.get("download_url"):
                self.lbl_update_msg.setText(f"Update available: v{latest} (current: v{__version__})")
                self.btn_update_action.setText("Update Now")
            else:
                self.lbl_update_msg.setText(f"New GitHub release: v{latest} (current: v{__version__})")
                self.btn_update_action.setText("Open Release")
            notes_raw = str(info.get("notes") or "").strip()
            notes_preview = self._format_update_notes_preview(notes_raw)
            if notes_preview:
                self.lbl_update_notes.setText(notes_preview)
                self.lbl_update_notes.setVisible(True)
                self.update_banner.setToolTip(notes_raw[:1500])
            else:
                self.lbl_update_notes.clear()
                self.lbl_update_notes.setVisible(False)
                self.update_banner.setToolTip("")
            self.btn_update_action.setEnabled(True)
            self.update_banner.setVisible(True)
            self.overlay_manager.set_update_available(latest)
            self._notify_system_tray_update(latest)
            self.append_log(f"[*] Update available: v{latest} -> {info.get('release_url')}")
        else:
            self._update_info = None
            self.lbl_update_notes.clear()
            self.lbl_update_notes.setVisible(False)
            self.update_banner.setToolTip("")
            self.update_banner.setVisible(False)
            self.overlay_manager.set_update_available(None)
            if self._manual_update_check:
                self.lbl_settings_status.setText("Up to date")
                self.append_log(f"[✓] FischFlow v{__version__} is up to date.")

    @staticmethod
    def _format_update_notes_preview(notes: str, max_lines: int = 3, max_chars: int = 260) -> str:
        """Return a compact plain-text summary of GitHub release notes for the update banner."""
        if not notes:
            return ""
        lines = []
        for raw in notes.splitlines():
            ln = raw.strip()
            if not ln:
                continue
            if ln.startswith("#"):
                ln = ln.lstrip("#").strip()
            if not ln:
                continue
            lines.append(ln)
            if len(lines) >= max_lines:
                break
        if not lines:
            return ""
        preview = "\n".join(lines)
        if len(preview) > max_chars:
            preview = preview[: max_chars - 1].rstrip() + "…"
        elif sum(1 for raw in notes.splitlines() if raw.strip()) > max_lines:
            preview += "…"
        return preview

    def _notify_system_tray_update(self, latest_version):
        if not self._persist_settings or self._notified_update_version == latest_version:
            return
        self._notified_update_version = latest_version
        try:
            if not QSystemTrayIcon.isSystemTrayAvailable():
                return
            if self._tray_icon is None:
                tray = QSystemTrayIcon(self.style().standardIcon(QStyle.SP_ArrowUp), self)
                tray.setToolTip(f"FischFlow v{__version__}")
                tray.messageClicked.connect(self._bring_to_front_for_update)
                tray.show()
                self._tray_icon = tray
            if QSystemTrayIcon.supportsMessages():
                action_hint = "klik Update Now" if can_self_update_exe() else "buka Releases"
                self._tray_icon.showMessage(
                    "FischFlow Update Available",
                    f"Versi v{latest_version} tersedia — buka FischFlow dan {action_hint}.",
                    QSystemTrayIcon.Information,
                    6000,
                )
        except Exception:
            pass

    def _bring_to_front_for_update(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def dismiss_update_banner(self):
        self.update_banner.setVisible(False)
        self.overlay_manager.set_update_available(None)

    def on_update_action_clicked(self):
        info = self._update_info or {}
        if can_self_update_exe() and info.get("download_url"):
            if self._update_download_thread is not None and self._update_download_thread.isRunning():
                return
            if getattr(self.worker, "running", False):
                self.worker.pause_macro()
            self.btn_update_action.setEnabled(False)
            self.btn_update_dismiss.setEnabled(False)
            self.btn_update_action.setText("Downloading...")
            self.lbl_update_msg.setText(f"Downloading FischFlow v{info.get('latest_version', '?')}...")
            dl_thread = _UpdateDownloadThread(info["download_url"])
            dl_thread.sig_progress.connect(self.on_update_download_progress)
            dl_thread.sig_done.connect(self.on_update_download_finished)
            dl_thread.sig_error.connect(self.on_update_download_error)
            dl_thread.finished.connect(lambda: self._clear_update_thread("_update_download_thread", dl_thread))
            self._update_download_thread = dl_thread
            dl_thread.start()
        else:
            webbrowser.open(info.get("release_url") or GITHUB_RELEASES_URL)

    def on_update_download_progress(self, downloaded, total):
        if total > 0:
            pct = min(100, int((downloaded * 100) / total))
            self.btn_update_action.setText(f"{pct}%")
        else:
            mb = downloaded / (1024 * 1024)
            self.btn_update_action.setText(f"{mb:.1f} MB")

    def on_update_download_finished(self, staged_exe_path):
        self.lbl_update_msg.setText("Applying update and restarting...")
        self.append_log(f"[✓] Update downloaded. Restarting FischFlow from {staged_exe_path}...")
        try:
            launch_windows_self_replace(staged_exe_path)
            self.close()
            app = QApplication.instance()
            if app is not None:
                app.quit()
        except Exception as exc:
            self.on_update_download_error(f"Restart failed: {exc}")

    def on_update_download_error(self, error_msg):
        self.btn_update_action.setEnabled(True)
        self.btn_update_dismiss.setEnabled(True)
        self.btn_update_action.setText("Retry Update")
        self.lbl_update_msg.setText(f"Update download failed: {error_msg}")
        self.append_log(f"[!] Auto-update failed: {error_msg}")

    def closeEvent(self, event):
        self._stop_fairy_key_capture()
        if self._persist_settings:
            self.update_config_settings()
            settings_manager.save_settings()
        self.overlay_manager.close()
        if getattr(self, "_tray_icon", None) is not None:
            try:
                self._tray_icon.hide()
            except Exception:
                pass
        for t_attr in ("_update_check_thread", "_update_download_thread"):
            t = getattr(self, t_attr, None)
            if t is not None and t.isRunning():
                t.wait(1000)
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

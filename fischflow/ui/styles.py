"""
Shared PyQt5 QSS theme and icon path resolution for FischFlow Desktop GUI.
"""

import os
import sys


def get_asset_url(filename: str) -> str:
    """Resolve an icon asset path cleanly in both source and PyInstaller frozen builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = os.path.join(meipass, "fischflow", "ui", "assets", filename)
        if os.path.exists(bundled):
            return bundled.replace("\\", "/")
    icon_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "assets",
        filename,
    )
    return icon_path.replace("\\", "/")


def get_check_icon_url() -> str:
    return get_asset_url("check.png")


def build_main_stylesheet() -> str:
    check_url = get_asset_url("check_dark.png")
    arrow_up_url = get_asset_url("arrow_up.png")
    arrow_down_url = get_asset_url("arrow_down.png")
    return f"""
        QMainWindow {{
            background-color: #141414;
            color: #e6e6e6;
            font-family: 'Inter', 'Segoe UI', 'Sans Serif', sans-serif;
            font-size: 12px;
        }}
        QFrame#card {{
            background-color: #1d1d1d;
            border: none;
            border-radius: 8px;
        }}
        QFrame#tuning_box {{
            background-color: transparent;
            border: none;
        }}
        QLabel {{ color: #e6e6e6; }}
        QLabel#section_title {{
            color: #8a8a8a;
            font-size: 11px;
            font-weight: bold;
            letter-spacing: 0.6px;
        }}
        QLabel#muted {{ color: #8a8a8a; font-size: 11px; }}
        QTextEdit {{
            background-color: #141414;
            border: 1px solid #2b2b2b;
            border-radius: 6px;
            color: #b8b8b8;
            font-family: 'JetBrains Mono', 'Monospace', monospace;
            font-size: 11px;
            padding: 6px;
        }}
        QPushButton {{
            background-color: #e0a030;
            color: #141414;
            border: none;
            border-radius: 6px;
            font-weight: bold;
            padding: 9px 14px;
            font-size: 12px;
        }}
        QPushButton:hover {{ background-color: #ebb14d; }}
        QPushButton#btn_pause {{
            background-color: #262626;
            color: #e6e6e6;
            border: 1.5px solid #d4d4d4;
        }}
        QPushButton#btn_pause:hover {{
            background-color: #303030;
            border-color: #ffffff;
        }}
        QPushButton#btn_stop {{
            background-color: #242424;
            color: #b8b8b8;
            border: 1px solid #343434;
            padding: 8px 12px;
            font-size: 11px;
            font-weight: 600;
        }}
        QPushButton#btn_stop:hover {{
            background-color: #261616;
            border-color: #e5534b;
            color: #e5534b;
        }}
        QPushButton#btn_accordion {{
            background-color: transparent;
            color: #8a8a8a;
            border: none;
            padding: 2px 0px;
            font-size: 11px;
            font-weight: 600;
            text-align: left;
        }}
        QPushButton#btn_accordion:hover {{
            color: #e0a030;
        }}
        QPushButton#btn_ghost {{
            background-color: #242424;
            color: #e6e6e6;
            border: 1px solid #343434;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 600;
        }}
        QPushButton#btn_ghost:hover {{
            background-color: #2c2c2c;
            border-color: #e0a030;
            color: #ffffff;
        }}
        QPushButton#btn_mode_active {{
            background-color: #2c2210;
            color: #e0a030;
            border: 1px solid #e0a030;
            padding: 4px 10px;
            font-size: 11px;
            font-weight: 700;
        }}
        QPushButton#btn_bind_active {{
            background-color: #2c2210;
            color: #e0a030;
            border: 1px solid #e0a030;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 700;
        }}
        QCheckBox {{ color: #e6e6e6; spacing: 8px; font-size: 12px; }}
        QCheckBox::indicator {{
            width: 16px;
            height: 16px;
            border-radius: 4px;
            border: 1px solid #3a3a3a;
            background-color: #141414;
        }}
        QCheckBox::indicator:hover {{
            border-color: #e0a030;
        }}
        QCheckBox::indicator:checked {{
            background-color: #e0a030;
            border-color: #e0a030;
            image: url("{check_url}");
        }}
        QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox {{
            background-color: #141414;
            border: 1px solid #343434;
            border-radius: 6px;
            color: #e6e6e6;
            padding: 3px 7px;
            min-height: 22px;
            font-size: 12px;
        }}
        QDoubleSpinBox, QSpinBox {{
            padding-right: 20px;
        }}
        QDoubleSpinBox::up-button, QSpinBox::up-button {{
            subcontrol-origin: border;
            subcontrol-position: top right;
            width: 18px;
            border-left: 1px solid #343434;
            border-top-right-radius: 6px;
            background-color: #222222;
        }}
        QDoubleSpinBox::down-button, QSpinBox::down-button {{
            subcontrol-origin: border;
            subcontrol-position: bottom right;
            width: 18px;
            border-left: 1px solid #343434;
            border-top: 1px solid #2c2c2c;
            border-bottom-right-radius: 6px;
            background-color: #222222;
        }}
        QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover,
        QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {{
            background-color: #2e2e2e;
        }}
        QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
            image: url("{arrow_up_url}");
            width: 8px;
            height: 6px;
        }}
        QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
            image: url("{arrow_down_url}");
            width: 8px;
            height: 6px;
        }}
        QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus, QComboBox:focus {{
            border-color: #e0a030;
        }}
        QComboBox {{
            combobox-popup: 0;
        }}
        QComboBox QLineEdit {{
            border: none;
            background: transparent;
            padding: 0px;
        }}
        QComboBox QAbstractItemView {{
            background-color: #1d1d1d;
            color: #e6e6e6;
            selection-background-color: #e0a030;
            selection-color: #141414;
            border: 1px solid #343434;
            outline: 0;
        }}
        QComboBox QAbstractItemView::item {{
            background-color: #1d1d1d;
            color: #e6e6e6;
            padding: 4px 8px;
            min-height: 20px;
        }}
        QComboBox QAbstractItemView::item:selected,
        QComboBox QAbstractItemView::item:hover {{
            background-color: #e0a030;
            color: #141414;
        }}
        QScrollBar:vertical {{
            background: #141414;
            width: 8px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background: #3a3a3a;
            border-radius: 4px;
            min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: #555555;
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: none;
            height: 0px;
        }}
    """

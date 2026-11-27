"""
Shared PyQt5 QSS theme and icon path resolution for FischFlow Desktop GUI.
"""

import os
import sys


def get_check_icon_url() -> str:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = os.path.join(meipass, "fischflow", "ui", "assets", "check.png")
        if os.path.exists(bundled):
            return bundled.replace("\\", "/")
    icon_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "assets",
        "check.png",
    )
    return icon_path.replace("\\", "/")


def build_main_stylesheet() -> str:
    check_url = get_check_icon_url()
    return f"""
        QMainWindow {{
            background-color: #0b0e13;
            color: #e2e8f0;
            font-family: 'Inter', 'Segoe UI', 'Sans Serif', sans-serif;
            font-size: 12px;
        }}
        QFrame#card {{
            background-color: #111620;
            border: 1px solid #1e293b;
            border-radius: 10px;
        }}
        QFrame#kpi_tile {{
            background-color: #0e131c;
            border: 1px solid #1e293b;
            border-radius: 8px;
        }}
        QFrame#tuning_box {{
            background-color: #0d121b;
            border: 1px solid #1e293b;
            border-radius: 8px;
        }}
        QLabel {{ color: #cbd5e1; }}
        QLabel#section_title {{
            color: #94a3b8;
            font-size: 11px;
            font-weight: bold;
            letter-spacing: 0.6px;
        }}
        QLabel#muted {{ color: #64748b; font-size: 11px; }}
        QTextEdit {{
            background-color: #0a0d12;
            border: 1px solid #1e293b;
            border-radius: 8px;
            color: #94a3b8;
            font-family: 'JetBrains Mono', 'Monospace', monospace;
            font-size: 11px;
            padding: 6px;
        }}
        QPushButton {{
            background-color: #14b8a6;
            color: #041311;
            border: none;
            border-radius: 8px;
            font-weight: bold;
            padding: 9px 14px;
            font-size: 12px;
        }}
        QPushButton:hover {{ background-color: #2dd4bf; }}
        QPushButton#btn_stop {{
            background-color: #1e293b;
            color: #f87171;
            border: 1px solid #334155;
        }}
        QPushButton#btn_stop:hover {{
            background-color: #2c1a20;
            border-color: #ef4444;
        }}
        QPushButton#btn_ghost {{
            background-color: #161d2b;
            color: #cbd5e1;
            border: 1px solid #263244;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 600;
        }}
        QPushButton#btn_ghost:hover {{
            background-color: #1e293b;
            border-color: #38bdf8;
            color: #f8fafc;
        }}
        QCheckBox {{ color: #cbd5e1; spacing: 8px; font-size: 12px; }}
        QCheckBox::indicator {{
            width: 16px;
            height: 16px;
            border-radius: 4px;
            border: 1px solid #334155;
            background-color: #0b0e13;
        }}
        QCheckBox::indicator:hover {{
            border-color: #14b8a6;
        }}
        QCheckBox::indicator:checked {{
            background-color: #14b8a6;
            border-color: #14b8a6;
            image: url("{check_url}");
        }}
        QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox {{
            background-color: #0b0e13;
            border: 1px solid #263244;
            border-radius: 6px;
            color: #f1f5f9;
            padding: 5px 8px;
            font-size: 12px;
        }}
        QDoubleSpinBox, QSpinBox {{
            padding-right: 20px;
        }}
        QDoubleSpinBox::up-button, QSpinBox::up-button {{
            subcontrol-origin: border;
            subcontrol-position: top right;
            width: 18px;
            border-left: 1px solid #263244;
            border-top-right-radius: 6px;
            background-color: #131a26;
        }}
        QDoubleSpinBox::down-button, QSpinBox::down-button {{
            subcontrol-origin: border;
            subcontrol-position: bottom right;
            width: 18px;
            border-left: 1px solid #263244;
            border-top: 1px solid #1e293b;
            border-bottom-right-radius: 6px;
            background-color: #131a26;
        }}
        QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover,
        QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {{
            background-color: #1e293b;
        }}
        QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
            width: 0px;
            height: 0px;
            border-left: 4px solid transparent;
            border-right: 4px solid transparent;
            border-bottom: 5px solid #94a3b8;
        }}
        QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
            width: 0px;
            height: 0px;
            border-left: 4px solid transparent;
            border-right: 4px solid transparent;
            border-top: 5px solid #94a3b8;
        }}
        QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus, QComboBox:focus {{
            border-color: #14b8a6;
        }}
        QComboBox QAbstractItemView {{
            background-color: #111620;
            color: #f1f5f9;
            selection-background-color: #14b8a6;
            selection-color: #041311;
            border: 1px solid #1e293b;
        }}
    """

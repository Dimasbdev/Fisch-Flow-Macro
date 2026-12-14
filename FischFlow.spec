# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller specification for building the standalone Windows executable (FischFlow.exe).
Run on Windows via: pyinstaller FischFlow.spec --noconfirm
"""

from PyInstaller.utils.hooks import collect_submodules

block_cipher = None

hidden_imports = (
    collect_submodules("fischflow")
    + [
        "pynput.keyboard._win32",
        "pynput.mouse._win32",
        "pynput.keyboard._xorg",
        "pynput.mouse._xorg",
        "mss",
        "mss.windows",
        "cv2",
        "numpy",
        "PyQt5.sip",
    ]
)

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=[],
    datas=[
        ("fischflow/ui/assets/check.png", "fischflow/ui/assets"),
        ("fischflow/ui/assets/check_dark.png", "fischflow/ui/assets"),
        ("fischflow/ui/assets/arrow_up.png", "fischflow/ui/assets"),
        ("fischflow/ui/assets/arrow_down.png", "fischflow/ui/assets"),
    ],
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "PyQt5.QtWebEngine",
        "PyQt5.QtWebEngineCore",
        "PyQt5.QtWebEngineWidgets",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="FischFlow",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

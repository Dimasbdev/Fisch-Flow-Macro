# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller specification for building the standalone Windows executable (FischFlow.exe).
Run on Windows via: pyinstaller FischFlow.spec --noconfirm
"""

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

block_cipher = None

rapidocr_datas, rapidocr_bins, rapidocr_hidden = collect_all("rapidocr_onnxruntime")
# Avoid collect_all("onnxruntime"): onnxruntime.quantization crashes PyInstaller's
# isolated subprocess on Windows. RapidOCR only needs onnxruntime + onnxruntime.capi.
ort_datas = collect_data_files("onnxruntime", includes=["capi/*"])
ort_bins = collect_dynamic_libs("onnxruntime")
ort_hidden = [
    "onnxruntime",
    "onnxruntime.capi",
    "onnxruntime.capi._pybind_state",
    "onnxruntime.capi.build_and_package_info",
    "onnxruntime.capi.onnxruntime_inference_collection",
    "onnxruntime.capi.onnxruntime_pybind11_state",
    "onnxruntime.capi.onnxruntime_validation",
]

hidden_imports = (
    collect_submodules("fischflow")
    + rapidocr_hidden
    + ort_hidden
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
        "shapely",
        "pyclipper",
        "yaml",
    ]
)

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=[] + rapidocr_bins + ort_bins,
    datas=[
        ("fischflow/ui/assets/check.png", "fischflow/ui/assets"),
        ("fischflow/ui/assets/check_dark.png", "fischflow/ui/assets"),
        ("fischflow/ui/assets/arrow_up.png", "fischflow/ui/assets"),
        ("fischflow/ui/assets/arrow_down.png", "fischflow/ui/assets"),
    ] + rapidocr_datas + ort_datas,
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
        "onnxruntime.quantization",
        "onnxruntime.transformers",
        "onnxruntime.tools",
        "onnxruntime.datasets",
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

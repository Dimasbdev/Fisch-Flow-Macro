"""
FischFlow — Root Launcher
Run `python3 main.py` for Desktop GUI, `--cli` for terminal mode, or `--check` for diagnostics.
"""

import sys

# Load onnxruntime before PyQt5 on Windows so PyQt5's older bundled msvcp140.dll
# cannot preempt system C++ runtime initialization for onnxruntime.capi.
if sys.platform == "win32":
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        pass

from fischflow.app.cli import (
    FischFlowCLI,
    entry_point,
    resolve_cli_rod,
    run_cli,
    run_display_check,
)

__all__ = [
    "FischFlowCLI",
    "resolve_cli_rod",
    "run_display_check",
    "run_cli",
    "entry_point",
]

if __name__ == "__main__":
    entry_point()

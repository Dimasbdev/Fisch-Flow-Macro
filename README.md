# FischFlow

**FischFlow** is an open-source, cross-platform (**Linux-first** + **Windows**) computer-vision fishing automation utility for **Roblox Fisch**, featuring real-time PD + PWM center-lock bar tracking, a minimalist click-through HUD, and full support for 15+ special rods.

---

## Download (Windows)

For Windows users who just want to run the app without installing Python:

- **Direct Download:** [**FischFlow.exe (Latest Release)**](https://github.com/Dimasbdev/FischFlow/releases/latest/download/FischFlow.exe)
- **All Releases & Changelogs:** [**GitHub Releases**](https://github.com/Dimasbdev/FischFlow/releases)

Quick start with `FischFlow.exe`:
1. Place `FischFlow.exe` in its own normal user folder (e.g. `Desktop\FischFlow` or `Documents\FischFlow` — avoid protected system folders like `C:\Program Files\` so `fischflow_settings.json` and built-in auto-updates can write cleanly without Admin permissions).
2. Double-click `FischFlow.exe` *(if Windows SmartScreen shows a warning because the binary is unsigned, click **More info -> Run anyway**)*.
3. Open Roblox Fisch (**1920×1080 Fullscreen**, **100% display scale**), hold your fishing rod, enable UI Navigation (`\`), and press **`F5`** to start/pause.
4. **Built-in Auto-Updater:** When a newer release is available, FischFlow notifies you via a top banner, Mini HUD indicator, and Windows tray toast — just click **`Update Now`** (or use **`Check Update`**) to update in-place while keeping your `fischflow_settings.json`.

---

## Project Layout

```text
FischFlow/
├── main.py                  # Launcher (`--cli`, `--check`, or Desktop GUI)
├── pyproject.toml           # Package metadata & dependencies
├── requirements.txt
├── README.md
├── fischflow/
│   ├── app/                 # CLI launcher, unified engine loop, JSON settings
│   ├── core/                # Config constants, rod registry, PD controllers
│   ├── platform/            # OS backends (`linux_x11.py`, `windows.py`)
│   ├── ui/                  # Modern dark GUI, styles/assets, minimalist HUD & overlay
│   └── vision/              # Computer-vision facade & per-rod detector modules
├── tools/
│   └── screen_diag.py       # Live capture & bar calibration diagnostic tool
└── tests/                   # Automated unit test suite
```

---

## Key Features

- **Linux-First + Windows Cross-Platform Architecture**
  - **Linux (X11 / Sober / XWayland)**: Sub-millisecond XTest input injection, `wmctrl` + `xwininfo` + `xprop` window/fullscreen detection, and transparent click-through PyQt5 overlays.
  - **Windows**: Native Win32 `SendInput` fast input, DPI-awareness scaling detection, client-rect window tracking, and layered click-through overlays.
- **Minimalist On-Screen HUD & Precision Bar Overlay**
  - Compact 2-line floating pill showing active rod profile, state, runtime stopwatch, and session stats (`✓`, `✕`, rate).
  - Direct click-through minigame bar tracker rendered strictly below the CV capture region.
- **Safety & AFK Handlers**
  - **Hold Rod First**: Automatically verifies your hotbar state and requires you to hold/equip your rod first before starting.
  - **Live Display & Window Sync**: Auto-tracks scaling (`100%` recommended), resolution (`1920×1080` fullscreen / `1920×1060` or custom windowed), and fullscreen state.
  - **Focus Guard**: Automatically releases held inputs and pauses if Roblox loses active window focus.
  - **AFK Auto-Retry & Safety Pause**: Runs a configurable safety cooldown + auto-retry cycle (`25s`, max `3x`) for transient lag/popups before pausing permanently on persistent failures or window close.
- **Persistent Settings**
  - Save and restore timings (`Cast Hold`, `Bobber Wait`, `Restart Delay`, `Cooldown`, `Max Retries`), safety toggles, rod profiles, and per-rod tuning (including custom **Black Fairy** keybind) in `fischflow_settings.json`.
- **Supported Rod Profiles**
  - **Standard Rod (Default)**: Use this for **any rod with a normal white minigame bar** (Carbon, Steady, Rapid, Depths, Trident, Seraphic, Heaven's, No-Life, etc.).
  - **Special Rods** *(select only if you are using one of these specific rods)*: **Stellarwave Melody** (Zodiac Wheel sign auto-click), **Black Fairy** (customizable ability keybind via preset/Bind Key), **Bellona's Waraxe**, **Astraeus Serenade**, **Tryhard Rod**, **Ruinous Oath**, **Sanguine Spire**, **Rainbow Cluster**, **Toxinburst**, **Fabulous Rod**, **Dreambreaker**, **Igneous Rupturer**, **Evil Pitchfork**, **Toxic Spire**, **Onirifalx**, **Verdant Oath**, **Blade of Glorp**, and **Halibut Harpoon**.

---

## Global Hotkeys

- **`F5`** — Start / Pause (toggle)
- **`F6`** — Exit safely and release all inputs

---

## Installation & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   On Linux X11, ensure `wmctrl`, `xwininfo`, and `xprop` are installed.

2. Prepare Roblox Fisch:
   - Open Roblox Fisch (recommended: **1920×1080 Fullscreen** at **100% display scale**).
   - **Hold / equip your fishing rod in your hand first**.
   - Point your camera slightly downward toward the water.
   - Enable Roblox **UI Navigation** by pressing **`\`** once.

3. Launch FischFlow:
   ```bash
   python3 main.py          # Desktop GUI
   python3 main.py --cli    # Terminal CLI mode
   python3 main.py --check  # Display & Window Diagnostic Check
   python3 tools/screen_diag.py  # Bar crop & detection diagnostic
   ```

---

## Building Windows `.exe` (GitHub Actions)

FischFlow includes [`.github/workflows/build-windows.yml`](.github/workflows/build-windows.yml) and [`FischFlow.spec`](FischFlow.spec) to run the full test suite on Linux & Windows and automatically build a standalone `FischFlow.exe` artifact:

- Push to `main` / `master`, trigger **Run workflow** manually under GitHub **Actions**, or push a `v*` tag to auto-attach `FischFlow.exe` to a GitHub Release.
- Settings (`fischflow_settings.json`) and any startup crash log (`fischflow_crash.log`) are saved right alongside `FischFlow.exe`.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

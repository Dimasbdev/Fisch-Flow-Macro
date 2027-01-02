<h1 align="center">FischFlow - Roblox Fisch Macro (Windows & Linux)</h1>

<p align="center">
  <a href="https://github.com/Dimasbdev/Fisch-Flow-Macro/releases/latest"><img src="https://img.shields.io/github/v/release/Dimasbdev/Fisch-Flow-Macro?style=flat-square&color=f59e0b" alt="Latest Release" /></a>
  <a href="https://github.com/Dimasbdev/Fisch-Flow-Macro/actions"><img src="https://img.shields.io/github/actions/workflow/status/Dimasbdev/Fisch-Flow-Macro/build-windows.yml?branch=main&style=flat-square&label=CI%20%26%20Build" alt="Build & Tests" /></a>
  <a href="#key-features"><img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20(X11%20%2F%20Sober)-2563eb?style=flat-square" alt="Platform" /></a>
  <a href="#installation--usage-from-source"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-16a34a?style=flat-square" alt="License: GPL-3.0" /></a>
</p>

**FischFlow** is an open-source, cross-platform **Roblox Fisch macro** for **Windows** and **Linux (X11 / Sober / XWayland)**. It combines **Auto Fishing** (real-time PD + PWM center-lock bar tracking for 20+ special rods), **Auto Appraise** (visual RapidOCR for Standard, Drowned, and **Shady Appraiser `S$`**), and **Auto Shake**, all using pure screen capture and standard OS input without reading or injecting into game memory.

<p align="center">
  <img src="docs/preview_gui.jpg" alt="FischFlow Desktop GUI showing Auto Appraise, live Lullaby Metronome session log, and 1920x1080 Roblox status" width="820" />
  <br />
  <sub><b>FischFlow Desktop GUI:</b> Auto Appraise mutation filters, live session log, and automatic Roblox window sync.</sub>
</p>

---

## Download (Windows `.exe`)

For Windows users who want to run the **Fisch macro** without installing Python:

- **Download `FischFlow.exe`:** [**Latest Release & Changelogs**](https://github.com/Dimasbdev/Fisch-Flow-Macro/releases/latest)
- **All Releases:** [**GitHub Releases**](https://github.com/Dimasbdev/Fisch-Flow-Macro/releases)

Quick start with `FischFlow.exe`:
1. Place `FischFlow.exe` in its own normal folder (avoid protected system folders like `C:\Program Files\` so `fischflow_settings.json` and built-in auto-updates can write cleanly without Admin permissions).
2. Double-click `FischFlow.exe` *(if Windows SmartScreen prompts because the binary is unsigned, click **More info -> Run anyway**)*.
3. Open Roblox Fisch (works across resolutions and fullscreen/windowed modes; **1920x1080 Fullscreen** at **100% display scale** is recommended), apply the [Recommended In-Game Setup](#recommended-in-game-setup) (point camera straight down underwater + turn off screen/minigame shake), hold your rod (or stand by an Appraiser holding a fish), enable UI Navigation (`\`) for fishing, and press **`F5`** to start/pause.
4. **Built-in Auto-Updater:** When a newer release is published, FischFlow notifies you via a top banner, Mini HUD indicator, and Windows tray toast. Click **`Update Now`** (or **`Check Update`**) to update in-place while keeping your `fischflow_settings.json`.

---

## 3 Automation Modes

| Mode | What It Automates | Highlights |
| :--- | :--- | :--- |
| **Auto Fishing** | Full cast -> shake -> reel minigame loop | Real-time PD + PWM tracking, Standard Rod + 20+ Special Rods, unstick & AFK safety auto-retry |
| **Auto Appraise** | Visual RapidOCR NPC fish appraisal | Supports **Standard / Drowned (`C$`)** & **Shady Appraiser (`S$`)**, multi-mutation targets, Alpha/Shiny/Sparkling, Big/Giant, Min Weight, Max Rolls/Budget & pre-click anti-overwrite guard |
| **Auto Shake** | Manual fishing shake helper | Fast `Enter` spam with optional `\` navigation toggle, auto-pause on bite & configurable resume delay |

<p align="center">
  <img src="docs/preview_fishing.jpg" alt="FischFlow live AFK fishing session with 631 catches, 0 fails, 100 percent rate, underwater camera view, and 119 FPS bar overlay" width="820" />
  <br />
  <sub><b>Live AFK Fishing Session:</b> <b>631 catches / 0 fails / 100% catch rate</b> over 1h05m with the click-through bar overlay and underwater camera setup.</sub>
</p>

---

## Key Features

- **Pure Vision + OS Input (No Memory Touching)**
  - Reads only screen pixels (`mss` + OpenCV / RapidOCR) and sends standard OS mouse/keyboard input without reading or injecting into Roblox process memory.
- **Linux-First + Windows Cross-Platform Architecture**
  - **Linux (X11 / Sober / XWayland)**: Sub-millisecond XTest input injection, `wmctrl` + `xwininfo` + `xprop` window/fullscreen detection, and transparent click-through PyQt5 overlays.
  - **Windows**: Native Win32 `SendInput` fast input, DPI-awareness scaling detection, client-rect window tracking, and layered click-through overlays.
- **Minimalist On-Screen HUD & Precision Bar Overlay**
  - Compact 2-line floating pill showing active rod profile, state, runtime stopwatch, and session stats (`✓`, `✕`, catch rate).
  - Click-through minigame bar tracker rendered strictly below the CV capture region so captures stay completely uncontaminated.
- **Smart Auto Appraise (Standard & Shady Appraiser)**
  - Auto-detects currency (**`C$`** or **Shady Scrips `S$`**) or lets you lock the Appraiser NPC mode in the UI.
  - Filters by target mutations (with typo/non-appraisable warnings), `Alpha`, `Shiny`, `Sparkling`, `Big`/`Giant`, minimum weight (`kg`), `ANY` vs `ALL` match mode, max rolls, and max budget.
  - Pre-click anti-overwrite guard catches late-arriving toasts before clicking re-appraise again.
- **Safety & AFK Handlers**
  - **Verify rod on start** is off by default. Equip your rod before starting Auto Fishing. Enable this check to pause if the hotbar looks empty. It can miss a highlight and cannot identify the selected item. If you previously edited `require_equipped_rod` manually, use the new checkbox to opt in again.
  - **Live Display & Window Sync**: Auto-tracks scaling (`100%` recommended), resolution (`1920×1080` fullscreen / `1920×1060` or custom windowed), and fullscreen state.
  - **Focus Guard**: Automatically releases held inputs and pauses if Roblox loses active window focus.
  - **AFK Auto-Retry & Safety Pause**: Runs configurable safety cooldown + auto-retry cycles (`25s`, max `3x`) for transient lag/popups before pausing cleanly on persistent failures or window close.
- **Persistent Settings**
  - Saves timings, safety toggles, rod profiles, per-rod tuning (including custom **Black Fairy** keybind), and Auto Appraise / Auto Shake preferences in `fischflow_settings.json`.
- **Supported Rod Profiles (20+ Special Rods)**
  - **Standard Rod (Default)**: Use this for **any rod with a normal white minigame bar** (Carbon, Steady, Rapid, Depths, Trident, Seraphic, Heaven's, No-Life, etc.).
  - **Special Rods** *(select only if you use one of these)*: **Pinion's Aria** (Dual-Coverage + timed gravity falling-note intercept), **Duskwire** (dark/dimmed gradient + `♪` emblem width-calibrated tracker), **Lullaby** (Metronome beat auto-click across modes), **Stellarwave Melody** (Zodiac Wheel sign auto-click), **Black Fairy** (customizable ability keybind via preset/Bind Key), **Bellona's Waraxe**, **Astraeus Serenade**, **Tryhard Rod**, **Ruinous Oath**, **Sanguine Spire**, **Rainbow Cluster**, **Toxinburst**, **Fabulous Rod**, **Dreambreaker**, **Igneous Rupturer**, **Evil Pitchfork**, **Toxic Spire**, **Onirifalx**, **Verdant Oath**, **Blade of Glorp**, and **Halibut Harpoon**.

---

## Global Hotkeys

- **`F5`**: Start / Pause (rebindable in UI)
- **`F6`**: Exit safely and release all inputs (rebindable in UI)

---

## Recommended In-Game Setup

For the highest bar/fish detection accuracy and zero background interference:

1. **Point Your Camera Straight Down Underwater:** Aim the camera downward into uniform dark water (as shown in the Live AFK Fishing Session screenshot above) rather than across snow, bright sand, docks, lanterns, or other players. A dark, clean underwater backdrop gives the minigame bar maximum contrast.
2. **Disable Shake Effects in Fisch Settings (`Menu -> Settings -> Appearance -> Accessibility`):**
   - Set **`Camera Shake`** to **OFF**.
   - Set **`Fishing Minigame Shake`** to **`0`** (drag slider all the way left).
   - *(Recommended: keep **`Wind Shake`** OFF and **`Allow Shake Button Misclicking`** ON.)*

<p align="center">
  <img src="docs/settings_shake.jpg" alt="Roblox Fisch Settings showing Camera Shake disabled and Fishing Minigame Shake set to 0" width="760" />
  <br />
  <sub><b>Recommended Fisch Settings:</b> Turn off <b>Camera Shake</b> and slide <b>Fishing Minigame Shake</b> all the way to <code>0</code> so the bar stays steady on screen.</sub>
</p>

---

## Installation & Usage (From Source)

1. Install dependencies (Python **3.10+**):
   ```bash
   pip install -r requirements.txt
   ```
   On Linux X11, ensure `wmctrl`, `xwininfo`, and `xprop` are installed (`sudo apt install wmctrl x11-utils`).

2. Prepare Roblox Fisch:
   - Open Roblox Fisch (works on other resolutions and windowed modes too; **1920x1080 Fullscreen** at **100% display scale** is recommended).
   - For **Auto Fishing**: hold/equip your rod, point the camera straight down underwater, turn off **Camera Shake** & set **Fishing Minigame Shake** to `0`, and press **`\`** once to enable Roblox **UI Navigation**.
   - For **Auto Appraise**: stand near the Appraiser (or **Shady Appraiser** inside The Shady Bazaar) while holding your target fish.

3. Launch FischFlow:
   ```bash
   python3 main.py               # Desktop GUI
   python3 main.py --cli         # Terminal CLI mode
   python3 main.py --check       # Display & Window Diagnostic Check
   python3 tools/screen_diag.py  # Live capture & bar calibration diagnostic
   ```

---

## Project Layout

```text
FischFlow/
├── main.py                  # Launcher (`--cli`, `--check`, or Desktop GUI)
├── pyproject.toml           # Package metadata & dependencies
├── requirements.txt
├── README.md
├── fischflow/
│   ├── app/                 # CLI launcher, fishing/appraise/shake engines, JSON settings, updater
│   ├── core/                # Config constants, rod registry, PD/PWM controllers
│   ├── platform/            # OS backends (`linux_x11.py`, `windows.py`)
│   ├── ui/                  # Dark PyQt5 GUI, appraise/shake panels, minimalist HUD & overlay
│   └── vision/              # Computer-vision facade, per-rod detectors & RapidOCR appraiser
├── tools/
│   └── screen_diag.py       # Live capture & bar calibration diagnostic tool
└── tests/                   # Automated unit test suite (450 unit tests)
```

---

## Building Windows `.exe` (GitHub Actions)

FischFlow includes [`.github/workflows/build-windows.yml`](.github/workflows/build-windows.yml) and [`FischFlow.spec`](FischFlow.spec) to run the full test suite on Linux & Windows and automatically build a standalone `FischFlow.exe`:

- Push to `main` / `master`, trigger **Run workflow** manually under GitHub **Actions**, or push a `v*` tag to auto-attach `FischFlow.exe` to a GitHub Release.
- Settings (`fischflow_settings.json`) and any startup crash log (`fischflow_crash.log`) are saved right alongside `FischFlow.exe`.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

---

## Troubleshooting & Reporting Bugs

If something isn't detecting properly or crashes:

1. **Quick checks first:**
   - Run `python3 main.py --check` (or check the top-left pill in the GUI) to verify Roblox window detection and display scaling (**100%** recommended; works across fullscreen and windowed resolutions).
   - For bar-tracking issues, capture a live diagnostic frame with `python3 tools/screen_diag.py`.
   - For **Auto Appraise**, ensure the Roblox window is focused and the Appraiser dialog isn't covered by chat/inventory UI.
2. **Open a GitHub Issue:** [**Report a Bug**](https://github.com/Dimasbdev/Fisch-Flow-Macro/issues/new) and include:
   - **OS & Environment:** Windows 10/11 or Linux (distro, X11/Wayland/Sober) + `.exe` or Python source.
   - **Display & Mode:** Screen resolution, display scaling (`100%`), mode (`Auto Fishing` / `Auto Appraise` / `Auto Shake`), and active **Rod Profile** or **Appraiser NPC**.
   - **Logs & Screenshot:** Output of `python3 main.py --check`, `fischflow_crash.log` (if generated alongside `FischFlow.exe`), and a screenshot of the issue (plus `tools/screen_diag.py` output if bar-related).

---

## License


This project is licensed under the **GNU General Public License v3.0 (`GPL-3.0`)**. See [LICENSE](LICENSE) for the full text.

"""
Lightweight cross-platform auto-updater for FischFlow using GitHub Releases.
Checks `releases/latest` without third-party dependencies, and on frozen Windows
builds (`FischFlow.exe`) streams the replacement binary and performs a safe
detached `.bat` self-replace + relaunch while preserving `fischflow_settings.json`.
"""

import json
import ntpath
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Callable, Optional

from fischflow import __app_name__, __version__

GITHUB_OWNER = "Dimasbdev"
GITHUB_REPO = "Fisch-Flow-Macro"
GITHUB_RELEASES_URL = f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/releases"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest"


def parse_semver(version_str: str) -> tuple:
    """Parse version/tag string (e.g. 'v1.2.3') into a comparable tuple of ints."""
    if not version_str:
        return (0,)
    cleaned = str(version_str).strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:]
    core = cleaned.split("-", 1)[0].split("+", 1)[0]
    nums = [int(tok) for tok in re.findall(r"\d+", core)]
    return tuple(nums) if nums else (0,)


def is_newer_version(remote_version: str, current_version: str = __version__) -> bool:
    """Return True if `remote_version` is strictly newer than `current_version`."""
    r = parse_semver(remote_version)
    c = parse_semver(current_version)
    length = max(len(r), len(c))
    r_pad = r + (0,) * (length - len(r))
    c_pad = c + (0,) * (length - len(c))
    return r_pad > c_pad


def can_self_update_exe() -> bool:
    """Return True when running as a packaged Windows `.exe` eligible for in-place swap."""
    return bool(
        getattr(sys, "frozen", False)
        and sys.platform == "win32"
        and str(getattr(sys, "executable", "")).lower().endswith(".exe")
    )


def _select_windows_exe_asset(release_payload: dict) -> tuple:
    """Return `(download_url, asset_size)` for the Windows `.exe` asset if attached."""
    assets = release_payload.get("assets") or []
    for asset in assets:
        name = str(asset.get("name", "")).strip().lower()
        if name == "fischflow.exe" or name.endswith(".exe"):
            url = asset.get("browser_download_url")
            if url:
                return str(url), int(asset.get("size") or 0)
    return None, 0


def check_for_updates(
    current_version: str = __version__,
    api_url: str = GITHUB_LATEST_RELEASE_API,
    timeout: float = 6.0,
) -> dict:
    """
    Query GitHub latest release metadata and compare against `current_version`.
    Always returns a structured dict and never raises on network failures.
    """
    headers = {
        "User-Agent": f"{__app_name__}/{current_version}",
        "Accept": "application/vnd.github+json",
    }
    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
        return {
            "ok": False,
            "update_available": False,
            "current_version": current_version,
            "latest_version": current_version,
            "tag_name": "",
            "release_url": GITHUB_RELEASES_URL,
            "download_url": None,
            "asset_size": 0,
            "notes": "",
            "error": str(exc),
        }

    tag_name = str(payload.get("tag_name") or "").strip()
    latest_ver = tag_name.lstrip("vV") if tag_name else current_version
    dl_url, asset_size = _select_windows_exe_asset(payload)
    release_url = str(payload.get("html_url") or GITHUB_RELEASES_URL)
    notes = str(payload.get("body") or "").strip()

    return {
        "ok": True,
        "update_available": is_newer_version(tag_name or latest_ver, current_version),
        "current_version": current_version,
        "latest_version": latest_ver,
        "tag_name": tag_name,
        "release_url": release_url,
        "download_url": dl_url,
        "asset_size": asset_size,
        "notes": notes,
        "error": None,
    }


def download_update_binary(
    download_url: str,
    dest_path: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    timeout: float = 60.0,
) -> str:
    """
    Stream a release binary to `dest_path` (default `<exe>.new`) and verify PE header
    + minimum file size before returning the staged file path.
    """
    if not download_url:
        raise ValueError("Missing download URL for update.")

    if dest_path is None:
        base_exe = os.path.abspath(sys.executable)
        dest_path = f"{base_exe}.new"

    parent = os.path.dirname(os.path.abspath(dest_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    tmp_part = f"{dest_path}.part"
    req = urllib.request.Request(
        download_url,
        headers={"User-Agent": f"{__app_name__}/{__version__}"},
    )
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_part, "wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None:
                    progress_cb(downloaded, total)

        if downloaded < 1024:
            raise ValueError(f"Downloaded file too small ({downloaded} bytes)")
        if str(dest_path).lower().endswith((".exe", ".exe.new")):
            with open(tmp_part, "rb") as check_f:
                magic = check_f.read(2)
            if magic != b"MZ":
                raise ValueError("Downloaded binary is not a valid Windows executable")

        os.replace(tmp_part, dest_path)
        return dest_path
    except Exception:
        try:
            if os.path.exists(tmp_part):
                os.remove(tmp_part)
        except OSError:
            pass
        raise


def build_clean_subprocess_env(base_env: Optional[dict] = None) -> dict:
    """
    Return a copy of `base_env` (default `os.environ`) stripped of PyInstaller
    bootloader variables (`_MEIPASS*`, `_PYI_*`) so a relaunched `.exe` starts fresh.
    """
    src = os.environ if base_env is None else base_env
    return {
        k: v
        for k, v in src.items()
        if not k.startswith(("_MEIPASS", "_PYI_"))
    }


def cleanup_stale_update_files(target_exe_path: Optional[str] = None) -> None:
    """Best-effort cleanup of leftover `.old` / `.part` updater files after restart."""
    base = os.path.abspath(target_exe_path or sys.executable)
    for suffix in (".old", ".new.part", ".new"):
        candidate = f"{base}{suffix}"
        if os.path.exists(candidate):
            try:
                os.remove(candidate)
            except OSError:
                pass


def _resolve_windows_path(path_str: str) -> str:
    """Resolve `path_str` cleanly across Linux tests and native Windows runtime."""
    raw = str(path_str)
    if (len(raw) >= 2 and raw[1] == ":") or raw.startswith("\\\\"):
        return ntpath.normpath(raw)
    return os.path.abspath(raw)


def build_windows_replace_script(
    new_exe_path: str,
    target_exe_path: str,
    pid: int,
    log_path: Optional[str] = None,
    include_path_vars: bool = True,
) -> str:
    """
    Build the Windows batch script that waits for `pid` + bootloader cleanup,
    renames the running `.exe` aside (`*.old`) so the target path unlocks cleanly,
    moves `.new` into place (waiting for antivirus/Defender scans up to 30s),
    and relaunches inside the application folder.

    When `include_path_vars` is False, the script stays pure 7-bit ASCII and reads
    all path variables from the UTF-16 CreateProcessW environment block, avoiding
    cmd.exe OEM codepage corruption (mojibake) on emoji or non-ASCII folder names.
    """
    target = _resolve_windows_path(target_exe_path)
    use_nt = (len(target) >= 2 and target[1] == ":") or target.startswith("\\\\")
    p_mod = ntpath if use_nt else os.path
    target_dir = p_mod.dirname(target)
    target_name = p_mod.basename(target)
    target_old_name = f"{target_name}.old"
    old_full = p_mod.join(target_dir, target_old_name)
    new_bin = _resolve_windows_path(new_exe_path)
    upd_log = _resolve_windows_path(log_path or p_mod.join(tempfile.gettempdir(), "fischflow_update.log"))

    if include_path_vars:
        env_block = (
            f'set "TARGET={target}"\r\n'
            f'set "TARGETDIR={target_dir}"\r\n'
            f'set "TARGETNAME={target_name}"\r\n'
            f'set "TARGETOLDNAME={target_old_name}"\r\n'
            f'set "NEWFILE={new_bin}"\r\n'
            f'set "OLDFILE={old_full}"\r\n'
            f'set "UPDLOG={upd_log}"\r\n'
        )
        ren_old_stmt = f'    if exist "%TARGET%" ren "%TARGET%" "{target_old_name}" >> "%UPDLOG%" 2>&1\r\n'
    else:
        env_block = ""
        ren_old_stmt = '    if exist "%TARGET%" ren "%TARGET%" "%TARGETOLDNAME%" >> "%UPDLOG%" 2>&1\r\n'

    return (
        "@echo off\r\n"
        "chcp 65001 >NUL\r\n"
        "setlocal\r\n"
        f"{env_block}"
        'set "_MEIPASS2="\r\n'
        'echo [FischFlow Updater] Starting swap for "%TARGET%" > "%UPDLOG%" 2>&1\r\n'
        "for /L %%i in (1,1,20) do (\r\n"
        f'    tasklist /FI "PID eq {int(pid)}" 2>NUL | find "{int(pid)}" >NUL\r\n'
        "    if errorlevel 1 goto after_pid\r\n"
        "    ping -n 2 127.0.0.1 >NUL\r\n"
        ")\r\n"
        ":after_pid\r\n"
        "ping -n 3 127.0.0.1 >NUL\r\n"
        'if exist "%OLDFILE%" del /F /Q "%OLDFILE%" >NUL 2>&1\r\n'
        "for /L %%r in (1,1,30) do (\r\n"
        f"{ren_old_stmt}"
        '    if not exist "%TARGET%" (\r\n'
        '        move /Y "%NEWFILE%" "%TARGET%" >> "%UPDLOG%" 2>&1\r\n'
        "        if not errorlevel 1 goto launch\r\n"
        "    )\r\n"
        "    ping -n 2 127.0.0.1 >NUL\r\n"
        ")\r\n"
        'echo [FischFlow Updater] Swap retries exhausted, rolling back if needed >> "%UPDLOG%"\r\n'
        'if not exist "%TARGET%" if exist "%OLDFILE%" ren "%OLDFILE%" "%TARGETNAME%" >> "%UPDLOG%" 2>&1\r\n'
        ":launch\r\n"
        'if exist "%OLDFILE%" del /F /Q "%OLDFILE%" >NUL 2>&1\r\n'
        'echo [FischFlow Updater] Launching "%TARGET%" >> "%UPDLOG%"\r\n'
        'start "" /D "%TARGETDIR%" "%TARGET%"\r\n'
        'del "%~f0"\r\n'
    )


def launch_windows_self_replace(
    new_exe_path: str,
    target_exe_path: Optional[str] = None,
    pid: Optional[int] = None,
) -> str:
    """Write and spawn a hidden helper batch script to replace the running `.exe` and restart it."""
    target = _resolve_windows_path(target_exe_path or os.path.abspath(sys.executable))
    use_nt = (len(target) >= 2 and target[1] == ":") or target.startswith("\\\\")
    p_mod = ntpath if use_nt else os.path
    target_dir = p_mod.dirname(target)
    target_name = p_mod.basename(target)
    target_old_name = f"{target_name}.old"
    old_full = p_mod.join(target_dir, target_old_name)
    new_bin = _resolve_windows_path(new_exe_path)
    cur_pid = int(os.getpid() if pid is None else pid)
    temp_dir = tempfile.gettempdir()
    log_path = _resolve_windows_path(p_mod.join(temp_dir, "fischflow_update.log"))

    # Pass all paths in the UTF-16 CreateProcessW environment block and emit a pure-ASCII
    # batch script so cmd.exe never corrupts emoji or Unicode folder names (e.g. CP437 mojibake).
    script_text = build_windows_replace_script(
        new_bin,
        target,
        cur_pid,
        log_path=log_path,
        include_path_vars=False,
    )
    proc_env = build_clean_subprocess_env()
    proc_env.update({
        "TARGET": target,
        "TARGETDIR": target_dir,
        "TARGETNAME": target_name,
        "TARGETOLDNAME": target_old_name,
        "NEWFILE": new_bin,
        "OLDFILE": old_full,
        "UPDLOG": log_path,
    })

    bat_path = os.path.join(temp_dir, f"fischflow_update_{cur_pid}.bat")
    with open(bat_path, "w", encoding="ascii", errors="strict", newline="") as f:
        f.write(script_text)

    # Use CREATE_NO_WINDOW alone (combining with DETACHED_PROCESS is invalid in Win32)
    # and redirect standard streams to DEVNULL so GUI apps without a console never raise WinError 6.
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    comspec = os.environ.get("COMSPEC", "cmd.exe")
    subprocess.Popen(
        [comspec, "/c", bat_path],
        cwd=temp_dir,
        env=proc_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
        close_fds=True,
    )
    return bat_path

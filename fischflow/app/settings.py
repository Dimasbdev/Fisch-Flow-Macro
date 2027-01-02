"""
Persistent settings manager for FischFlow.
Saves and loads user-modified timings, safety toggles, overlay options,
and rod-specific calibration parameters to/from JSON.
"""

import json
import os
import sys
from fischflow.core import config
from fischflow.core.controller import normalize_fairy_key, normalize_hotkey
from fischflow.core.rods import resolve_rod_name


def get_runtime_base_dir() -> str:
    """
    Return the persistent base directory for user files (settings & logs).
    When packaged as a frozen executable (PyInstaller), save alongside the `.exe`
    rather than inside the ephemeral `_MEIPASS` temporary extraction directory.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


DEFAULT_SETTINGS_PATH = os.path.join(get_runtime_base_dir(), "fischflow_settings.json")

# Mapping from JSON key -> (config attribute name, type converter, min_val, max_val)
_SETTING_SCHEMA = {
    "special_rod": ("SPECIAL_ROD", str, None, None),
    "cast_hold_duration": ("CAST_HOLD_DURATION", float, 0.1, 10.0),
    "bobber_wait_delay": ("BOBBER_WAIT_DELAY", float, 0.1, 10.0),
    "restart_delay": ("RESTART_DELAY", float, 0.1, 10.0),
    "shake_spam_interval": ("SHAKE_SPAM_INTERVAL", float, 0.005, 0.5),
    "shake_timeout": ("SHAKE_TIMEOUT", float, 3.0, 120.0),
    "minigame_timeout": ("MINIGAME_TIMEOUT", float, 5.0, 300.0),
    "no_shake": ("NO_SHAKE", bool, None, None),
    "enable_screen_overlay": ("ENABLE_SCREEN_OVERLAY", bool, None, None),
    "enable_bar_overlay": ("ENABLE_BAR_OVERLAY", bool, None, None),
    "always_on_top": ("ALWAYS_ON_TOP", bool, None, None),
    "auto_check_updates": ("AUTO_CHECK_UPDATES", bool, None, None),
    "focus_guard_enabled": ("FOCUS_GUARD_ENABLED", bool, None, None),
    # Older GUIs forced require_equipped_rod=True on save. Only a new opt-in should block startup.
    "verify_rod_on_start": ("REQUIRE_EQUIPPED_ROD", bool, None, None),
    "max_consecutive_fails": ("MAX_CONSECUTIVE_FAILS", int, 2, 50),
    "safety_auto_retry": ("SAFETY_AUTO_RETRY", bool, None, None),
    "safety_retry_cooldown": ("SAFETY_RETRY_COOLDOWN", float, 5.0, 300.0),
    "safety_max_retries": ("SAFETY_MAX_RETRIES", int, 1, 20),
    "unstick_after": ("UNSTICK_AFTER", int, 1, 20),
    "kp": ("KP", float, 0.05, 5.0),
    "kd": ("KD", float, 0.0, 5.0),
    "velocity_smoothing": ("VELOCITY_SMOOTHING", float, 0.05, 0.95),
    "stopping_distance_multiplier": ("STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Tryhard Rod
    "tryhard_bar_colors": ("TRYHARD_BAR_COLORS", str, None, None),
    "tryhard_bar_tolerance": ("TRYHARD_BAR_TOLERANCE", int, 0, 255),
    "tryhard_fish_colors": ("TRYHARD_FISH_COLORS", str, None, None),
    "tryhard_fish_tolerance": ("TRYHARD_FISH_TOLERANCE", int, 0, 255),
    "tryhard_track_colors": ("TRYHARD_TRACK_COLORS", str, None, None),
    "tryhard_track_tolerance": ("TRYHARD_TRACK_TOLERANCE", int, 0, 255),
    "tryhard_stopping_distance_multiplier": ("TRYHARD_STOPPING_DISTANCE_MULTIPLIER", float, 1.0, 10.0),
    # Astraeus Serenade
    "astraeus_bar_left_colors": ("ASTRAEUS_BAR_LEFT_COLORS", str, None, None),
    "astraeus_bar_right_colors": ("ASTRAEUS_BAR_RIGHT_COLORS", str, None, None),
    "astraeus_fish_colors": ("ASTRAEUS_FISH_COLORS", str, None, None),
    "astraeus_bar_tolerance": ("ASTRAEUS_BAR_TOLERANCE", int, 0, 255),
    "astraeus_fish_tolerance": ("ASTRAEUS_FISH_TOLERANCE", int, 0, 255),
    # Black Fairy
    "fairy_key": ("FAIRY_KEY", str, None, None),
    "fairy_key_ms": ("FAIRY_KEY_MS", int, -500, 500),
    # Global Hotkeys
    "hotkey_start_pause": ("HOTKEY_START_PAUSE", str, None, None),
    "hotkey_exit": ("HOTKEY_EXIT", str, None, None),
    # Dreambreaker
    "dreambreaker_stopping_distance_multiplier": ("DREAMBREAKER_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    "dreambreaker_invert_progress": ("DREAMBREAKER_INVERT_PROGRESS", float, 0.05, 0.95),
    # Igneous Rupturer
    "igneous_stopping_distance_multiplier": ("IGNEOUS_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Stellarwave Melody
    "stellarwave_click_signs": ("STELLARWAVE_CLICK_SIGNS", bool, None, None),
    "stellarwave_stopping_distance_multiplier": ("STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Lullaby
    "lullaby_stopping_distance_multiplier": ("LULLABY_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Duskwire
    "duskwire_stopping_distance_multiplier": ("DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Santa's Wishkeeper
    "wishkeeper_collect_gifts": ("WISHKEEPER_COLLECT_GIFTS", bool, None, None),
    "wishkeeper_gift_hold_s": ("WISHKEEPER_GIFT_HOLD_S", float, 0.52, 3.55),
    "wishkeeper_stopping_distance_multiplier": ("WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Requiem
    "requiem_rhythm_tap": ("REQUIEM_RHYTHM_TAP", bool, None, None),
    "requiem_action_delay_ms": ("REQUIEM_ACTION_DELAY_MS", int, 150, 350),
    "requiem_stopping_distance_multiplier": ("REQUIEM_STOPPING_DISTANCE_MULTIPLIER", float, 0.5, 10.0),
    # Auto Appraise
    "app_mode": ("APP_MODE", str, None, None),
    "appraise_npc_mode": ("APPRAISE_NPC_MODE", str, None, None),
    "appraise_target_mutations": ("APPRAISE_TARGET_MUTATIONS", str, None, None),
    "appraise_require_alpha": ("APPRAISE_REQUIRE_ALPHA", bool, None, None),
    "appraise_require_shiny": ("APPRAISE_REQUIRE_SHINY", bool, None, None),
    "appraise_require_sparkling": ("APPRAISE_REQUIRE_SPARKLING", bool, None, None),
    "appraise_size_mode": ("APPRAISE_SIZE_MODE", str, None, None),
    "appraise_min_weight_kg": ("APPRAISE_MIN_WEIGHT_KG", float, 0.0, 1000000.0),
    "appraise_match_mode": ("APPRAISE_MATCH_MODE", str, None, None),
    "appraise_max_rolls": ("APPRAISE_MAX_ROLLS", int, 0, 100000),
    "appraise_max_budget": ("APPRAISE_MAX_BUDGET", int, 0, 1000000000),
    "appraise_roll_delay": ("APPRAISE_ROLL_DELAY", float, 0.25, 5.0),
    # Auto Shake
    "shake_only_interval_ms": ("SHAKE_ONLY_INTERVAL_MS", int, 5, 500),
    "shake_only_pause_on_bite": ("SHAKE_ONLY_PAUSE_ON_BITE", bool, None, None),
    "shake_only_resume_delay": ("SHAKE_ONLY_RESUME_DELAY", float, 0.0, 10.0),
    "shake_only_send_backslash": ("SHAKE_ONLY_SEND_BACKSLASH", bool, None, None),
}

# Capture clean defaults at import time before any user file is loaded
DEFAULT_CONFIG_SNAPSHOT = {
    key: getattr(config, attr)
    for key, (attr, _, _, _) in _SETTING_SCHEMA.items()
    if hasattr(config, attr)
}


def snapshot_config() -> dict:
    """Return a JSON-serializable dict of current configurable settings."""
    data = {}
    for key, (attr, typ, _, _) in _SETTING_SCHEMA.items():
        if hasattr(config, attr):
            val = getattr(config, attr)
            data[key] = typ(val) if val is not None else DEFAULT_CONFIG_SNAPSHOT.get(key)
    return data


def apply_settings_dict(data: dict) -> dict:
    """Validate and apply a settings dictionary onto `config`."""
    if not isinstance(data, dict):
        return {}
    applied = {}
    for key, (attr, typ, min_v, max_v) in _SETTING_SCHEMA.items():
        if key not in data:
            continue
        raw = data[key]
        try:
            if typ is bool:
                val = bool(raw)
            elif typ is int:
                val = int(round(float(raw)))
            elif typ is float:
                val = float(raw)
            else:
                val = str(raw).strip()
        except (ValueError, TypeError):
            continue

        if min_v is not None and isinstance(val, (int, float)):
            val = max(min_v, val)
        if max_v is not None and isinstance(val, (int, float)):
            val = min(max_v, val)

        if key == "special_rod":
            val = resolve_rod_name(val)
        elif key == "fairy_key":
            val = normalize_fairy_key(val)
        elif key == "hotkey_start_pause":
            val = normalize_hotkey(val, default="F5")
        elif key == "hotkey_exit":
            val = normalize_hotkey(val, default="F6")
        elif key == "app_mode":
            low_mode = val.lower()
            val = low_mode if low_mode in ("fishing", "appraise", "shake") else "fishing"
        elif key == "appraise_npc_mode":
            low_npc = val.lower()
            val = low_npc if low_npc in ("auto", "standard", "shady") else "auto"
        elif key == "appraise_match_mode":
            val = "all" if val.lower() == "all" else "any"
        elif key == "appraise_size_mode":
            if val not in ("Any", "Big or Giant", "Giant Only"):
                val = "Any"

        setattr(config, attr, val)
        applied[key] = val

    return applied


def save_settings(path: str = None) -> bool:
    """Persist current `config` settings to disk as JSON."""
    target = path or DEFAULT_SETTINGS_PATH
    try:
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = snapshot_config()
        tmp_path = f"{target}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp_path, target)
        return True
    except Exception:
        return False


def load_settings(path: str = None) -> dict:
    """Load settings from JSON if present and apply them to `config`."""
    target = path or DEFAULT_SETTINGS_PATH
    if not os.path.exists(target):
        return {}
    try:
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
        return apply_settings_dict(data)
    except Exception:
        return {}


def reset_to_defaults(path: str = None, persist: bool = True) -> dict:
    """Restore default settings in `config` and optionally update saved JSON."""
    applied = apply_settings_dict(DEFAULT_CONFIG_SNAPSHOT)
    if persist:
        save_settings(path=path)
    return applied

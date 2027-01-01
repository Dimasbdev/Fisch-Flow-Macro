"""
FischFlow Configuration
Cross-platform defaults (Linux-first & Windows) for screen regions, color profiles,
PD controller parameters, timing delays, safety handlers, and minimalist HUD geometry.
"""

import math
import sys

# Screen & Window Dimensions (1920x1080 Fullscreen / Dynamic Windowed e.g. 1920x1060)
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
WINDOW_X = 0
WINDOW_Y = 0

# Minigame Bar Bounding Box (scaled proportionally to target window/screen)
BAR_LEFT = int(round(SCREEN_WIDTH / 3.3160))      # ~579
BAR_RIGHT = int(round(SCREEN_WIDTH / 1.4317))     # ~1341
BAR_TOP = int(round(SCREEN_HEIGHT / 1.1871))      # ~910
BAR_BOTTOM = int(round(SCREEN_HEIGHT / 1.1512))   # ~938
BAR_WIDTH = BAR_RIGHT - BAR_LEFT                  # ~762
BAR_HEIGHT = BAR_BOTTOM - BAR_TOP                 # ~28

# Capture region (includes 18px overhead for top fish markers / Tryhard indicator)
BAR_TOP_EXTRA = 18
MONITOR_BAR = {
    "left": BAR_LEFT,
    "top": BAR_TOP - BAR_TOP_EXTRA,
    "width": BAR_WIDTH,
    "height": BAR_HEIGHT + BAR_TOP_EXTRA,
}

# Extended capture region for standard/themed rods (covers classic ~910 and newer ~937..976 bar positions)
STANDARD_BAR_BOTTOM_EXTRA = int(round(44 * (SCREEN_HEIGHT / 1080.0)))
MONITOR_BAR_STANDARD = {
    "left": BAR_LEFT,
    "top": BAR_TOP - BAR_TOP_EXTRA,
    "width": BAR_WIDTH,
    "height": BAR_HEIGHT + BAR_TOP_EXTRA + STANDARD_BAR_BOTTOM_EXTRA,
}

# Ruinous Oath capture region (excludes lower white progress bar at y~978)
MONITOR_BAR_RUINOUS = {
    "left": BAR_LEFT,
    "top": BAR_TOP - BAR_TOP_EXTRA,
    "width": BAR_WIDTH,
    "height": BAR_HEIGHT + BAR_TOP_EXTRA + int(round(12 * (SCREEN_HEIGHT / 1080.0))),
}

BAR_LOST_TIMEOUT = 0.75   # Consecutive bar-absent duration before minigame ends (seconds)
NO_BAR_TIMEOUT = 2.0      # Failsafe duration without bar detection before aborting (seconds)
MINIGAME_TIMEOUT = 50.0   # Maximum single minigame loop duration failsafe (seconds)

# Reference RGB Colors
COLOR_FISH = (67, 75, 91)
COLOR_FISH_TOLERANCE = 15

COLOR_BAR = (241, 241, 241)
COLOR_BAR_TOLERANCE = 25

COLOR_ARROW = (132, 133, 135)
COLOR_ARROW_TOLERANCE = 15

# Active Special Rod Profile
SPECIAL_ROD = "None"

# Ruinous Oath Parameters
RUINOUS_MIN_BAR_WIDTH = 8
RUINOUS_STOPPING_DISTANCE_MULTIPLIER = 3.2

# Special Rod Stopping Distance Multipliers
SANGUINE_STOPPING_DISTANCE_MULTIPLIER = 2.0
RAINBOW_STOPPING_DISTANCE_MULTIPLIER = 2.4
TOXINBURST_STOPPING_DISTANCE_MULTIPLIER = 2.2
FABULOUS_STOPPING_DISTANCE_MULTIPLIER = 2.6
EVIL_PITCHFORK_STOPPING_DISTANCE_MULTIPLIER = 2.4
TOXIC_SPIRE_STOPPING_DISTANCE_MULTIPLIER = 2.3
ONIRIFALX_STOPPING_DISTANCE_MULTIPLIER = 2.4
VERDANT_OATH_STOPPING_DISTANCE_MULTIPLIER = 2.6
# Standard Stopping Distance Multipliers & Special Rod Parameters
BLADE_GLORP_STOPPING_DISTANCE_MULTIPLIER = 2.6
HALIBUT_HARPOON_STOPPING_DISTANCE_MULTIPLIER = 2.6
WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER = 2.6
WISHKEEPER_COLLECT_GIFTS = True
WISHKEEPER_GIFT_HOLD_S = 0.75       # Max safe margin-aware charge burst (0.5s/gift + slash margin, max 3.5s = 7 gifts)
WISHKEEPER_GIFT_COOLDOWN_S = 1.3    # Minimum pause between gift charge bursts
WISHKEEPER_GIFT_AIRTIME_S = 1.05    # Verified live release -> landing airtime (~1.00-1.10s)
WISHKEEPER_SKY_HEIGHT_1080 = 520    # Tall sky band above BAR_TOP so falling gifts are tracked ~0.4-0.5s before landing
YARNCASTER_STOPPING_DISTANCE_MULTIPLIER = 2.6
REQUIEM_STOPPING_DISTANCE_MULTIPLIER = 2.5
REQUIEM_ACTION_DELAY_MS = 180     # Minimum interval (ms) between press & release to prevent reel snap
REQUIEM_RHYTHM_TAP = True         # Cooldown-safe asymmetric rhythm taps for +5%/+2% edge progress
STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER = 3.0
STELLARWAVE_CLICK_SIGNS = True

# Lullaby Parameters & Overhead Metronome Capture Box
LULLABY_STOPPING_DISTANCE_MULTIPLIER = 2.4
LULLABY_SECTOR_FOCUS = "sides"  # Prioritize left/right turnaround sectors (auto-fallback for single/center modes)
LULLABY_LEAD_S = 0.012 if sys.platform == "win32" else 0.056  # Compensate X11/Sober capture-to-input latency (~56ms)
LULLABY_CAPTURE_TOP = max(WINDOW_Y, BAR_TOP - int(round(max(SCREEN_HEIGHT * 0.165, BAR_WIDTH * 0.22))))
# Extra bottom margin covers both standard hotbar-visible bar (y~901..947) and collapsed-hotbar bar (y~953..1017)
LULLABY_BAR_BOTTOM_EXTRA = int(round(90 * (SCREEN_HEIGHT / 1080.0)))
MONITOR_LULLABY = {
    "left": BAR_LEFT,
    "top": LULLABY_CAPTURE_TOP,
    "width": BAR_WIDTH,
    "height": min(SCREEN_HEIGHT - LULLABY_CAPTURE_TOP, max(60, (BAR_BOTTOM + int(round(88 * (SCREEN_HEIGHT / 1080.0)))) - LULLABY_CAPTURE_TOP)),
}

# Pinion's Aria Parameters & Unified Falling-Note Corridor Capture Box
PINION_STOPPING_DISTANCE_MULTIPLIER = 2.2
PINION_BAR_MARGIN_X = max(16, int(round(SCREEN_WIDTH * 0.02)))
# Extra bottom margin covers both standard hotbar-visible bar (y~901..947) and collapsed-hotbar bar (y~952..997)
PINION_BAR_BOTTOM_EXTRA = int(round(72 * (SCREEN_HEIGHT / 1080.0)))
MONITOR_PINION = {
    "left": max(WINDOW_X, BAR_LEFT - PINION_BAR_MARGIN_X),
    "top": WINDOW_Y,
    "width": min(SCREEN_WIDTH, BAR_WIDTH + 2 * PINION_BAR_MARGIN_X),
    "height": min(SCREEN_HEIGHT, (BAR_BOTTOM - WINDOW_Y) + int(round(68 * (SCREEN_HEIGHT / 1080.0)))),
}

# Duskwire Parameters & Extended Track Capture Box
DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER = 2.8
DUSKWIRE_MARGIN_X = max(12, int(round(SCREEN_WIDTH * 0.00625)))
DUSKWIRE_BAR_BOTTOM_EXTRA = int(round(70 * (SCREEN_HEIGHT / 1080.0)))
_DUSKWIRE_TOP = max(WINDOW_Y, BAR_TOP - int(round(24 * (SCREEN_HEIGHT / 1080.0))))
MONITOR_DUSKWIRE = {
    "left": max(WINDOW_X, BAR_LEFT - DUSKWIRE_MARGIN_X),
    "top": _DUSKWIRE_TOP,
    "width": min(SCREEN_WIDTH, BAR_WIDTH + 2 * DUSKWIRE_MARGIN_X),
    "height": min(SCREEN_HEIGHT - (_DUSKWIRE_TOP - WINDOW_Y), BAR_HEIGHT + int(round(90 * (SCREEN_HEIGHT / 1080.0)))),
}

# Halibut Harpoon Extended Overhead (!) Badge Capture Box (shares STANDARD_BAR_BOTTOM_EXTRA)
_HALIBUT_TOP = max(WINDOW_Y, BAR_TOP - int(round(92 * (SCREEN_HEIGHT / 1080.0))))
MONITOR_HALIBUT = {
    "left": BAR_LEFT,
    "top": _HALIBUT_TOP,
    "width": BAR_WIDTH,
    "height": min(SCREEN_HEIGHT - (_HALIBUT_TOP - WINDOW_Y), (BAR_BOTTOM + STANDARD_BAR_BOTTOM_EXTRA) - _HALIBUT_TOP),
}

# Santa's Wishkeeper Sky + Bar Capture Box (tracks real flying/falling presents strictly above the sack)
_WISHKEEPER_TOP = max(WINDOW_Y, BAR_TOP - int(round(WISHKEEPER_SKY_HEIGHT_1080 * (SCREEN_HEIGHT / 1080.0))))
MONITOR_WISHKEEPER = {
    "left": BAR_LEFT,
    "top": _WISHKEEPER_TOP,
    "width": BAR_WIDTH,
    "height": min(SCREEN_HEIGHT - (_WISHKEEPER_TOP - WINDOW_Y), (BAR_BOTTOM + STANDARD_BAR_BOTTOM_EXTRA) - _WISHKEEPER_TOP),
}

# Nico's Yarncaster Extended Overhead Cat-Face Capture Box (captures cat head + full pastel rainbow bar)
_YARNCASTER_TOP = max(WINDOW_Y, BAR_TOP - int(round(78 * (SCREEN_HEIGHT / 1080.0))))
MONITOR_YARNCASTER = {
    "left": BAR_LEFT,
    "top": _YARNCASTER_TOP,
    "width": BAR_WIDTH,
    "height": min(SCREEN_HEIGHT - (_YARNCASTER_TOP - WINDOW_Y), (BAR_BOTTOM + STANDARD_BAR_BOTTOM_EXTRA) - _YARNCASTER_TOP),
}

# Requiem Capture Box (captures overhead emerald fish + protruding needle caps, cropping out lower progress bar)
_REQUIEM_TOP = max(WINDOW_Y, BAR_TOP - int(round(56 * (SCREEN_HEIGHT / 1080.0))))
_REQUIEM_BOT = min(WINDOW_Y + SCREEN_HEIGHT, BAR_BOTTOM + int(round(22 * (SCREEN_HEIGHT / 1080.0))))
MONITOR_REQUIEM = {
    "left": BAR_LEFT,
    "top": _REQUIEM_TOP,
    "width": BAR_WIDTH,
    "height": max(48, _REQUIEM_BOT - _REQUIEM_TOP),
}

# Stellarwave Melody capture box (12 overhead stars + 12 shuffled track slots)
STELLARWAVE_BAR_LEFT = WINDOW_X + int(round(SCREEN_WIDTH * 0.220))
STELLARWAVE_BAR_RIGHT = WINDOW_X + int(round(SCREEN_WIDTH * 0.780))
STELLARWAVE_CAPTURE_TOP = WINDOW_Y + int(round(SCREEN_HEIGHT * 0.715))
STELLARWAVE_CAPTURE_BOTTOM = WINDOW_Y + int(round(SCREEN_HEIGHT * 0.915))
MONITOR_STELLARWAVE = {
    "left": STELLARWAVE_BAR_LEFT,
    "top": STELLARWAVE_CAPTURE_TOP,
    "width": max(100, STELLARWAVE_BAR_RIGHT - STELLARWAVE_BAR_LEFT),
    "height": max(60, STELLARWAVE_CAPTURE_BOTTOM - STELLARWAVE_CAPTURE_TOP),
}

# Tryhard Rod Parameters
TRYHARD_BAR_COLORS = ""
TRYHARD_BAR_TOLERANCE = 20
TRYHARD_FISH_COLORS = ""
TRYHARD_FISH_TOLERANCE = 14
TRYHARD_TRACK_COLORS = ""
TRYHARD_TRACK_TOLERANCE = 20
TRYHARD_STOPPING_DISTANCE_MULTIPLIER = 3.0

BAR_BOTTOM_EXTRA = 65

MONITOR_BAR_DREAMBREAKER = {
    "left": BAR_LEFT,
    "top": BAR_TOP - BAR_TOP_EXTRA,
    "width": BAR_WIDTH,
    "height": BAR_HEIGHT + BAR_TOP_EXTRA + BAR_BOTTOM_EXTRA,
}


# Astraeus Serenade Parameters
ASTRAEUS_BAR_LEFT_COLOR = (216, 197, 91)
ASTRAEUS_BAR_RIGHT_COLOR = (158, 89, 255)
ASTRAEUS_BAR_TOLERANCE = 10
ASTRAEUS_BAR_LEFT_COLORS = "0xD8C55B, 0xCCC19A"
ASTRAEUS_BAR_RIGHT_COLORS = "0x9E59FF, 0x845AC0"

ASTRAEUS_FISH_COLOR = (152, 129, 110)
ASTRAEUS_FISH_TOLERANCE = 20
ASTRAEUS_FISH_COLORS = "0x98816E, 0x8C7A7E, 0x434B5B"

ASTRAEUS_ARROW_COLOR = (132, 133, 135)
ASTRAEUS_ARROW_TOLERANCE = 15
ASTRAEUS_STAR_CORE_COLOR = (225, 189, 251)

TRACK_LEFT_OFFSET = 70
TRACK_RIGHT_OFFSET = 692

# Bellona's Waraxe Parameters (90% screen width dual-bar layout)
BELLONA_LEFT_PCT = 0.05
BELLONA_RIGHT_PCT = 0.95
BELLONA_BAR_LEFT = int(round(SCREEN_WIDTH * BELLONA_LEFT_PCT))
BELLONA_BAR_RIGHT = int(round(SCREEN_WIDTH * BELLONA_RIGHT_PCT))
BELLONA_BAR_WIDTH = BELLONA_BAR_RIGHT - BELLONA_BAR_LEFT
BELLONA_BAR_TOP = BAR_TOP
BELLONA_BAR_BOTTOM = BAR_BOTTOM
BELLONA_BAR_HEIGHT = BAR_HEIGHT

MONITOR_BAR_BELLONA = {
    "left": BELLONA_BAR_LEFT,
    "top": BELLONA_BAR_TOP - BAR_TOP_EXTRA,
    "width": BELLONA_BAR_WIDTH,
    "height": BELLONA_BAR_HEIGHT + BAR_TOP_EXTRA,
}

BELLONA_STEP = 4
BELLONA_BASE_DUTY = 0.463
BELLONA_KP_BASE = 0.0122
BELLONA_KD_BASE = 0.00488
BELLONA_MAX_BIAS = 0.2
BELLONA_ZONE_E = 36
BELLONA_ZONE_REL = 120
BELLONA_FAILSAFE_NO_STRONG = 150
BELLONA_FAILSAFE_LOST = 8

# Black Fairy Parameters (positive ms presses the ability key earlier)
FAIRY_KEY_MS = 40
FAIRY_KEY = "shift"
FAIRY_STAR_MAROON_DIFF = 4
FAIRY_CHECK_MAROON = False


def fairy_track_top(screen_width=None, screen_height=None):
    w = screen_width if screen_width is not None else SCREEN_WIDTH
    h = screen_height if screen_height is not None else SCREEN_HEIGHT
    return 0.88251 * h - 14.63 - 0.01548 * w


def fairy_top_y(screen_width=None, screen_height=None):
    w = screen_width if screen_width is not None else SCREEN_WIDTH
    h = screen_height if screen_height is not None else SCREEN_HEIGHT
    y = fairy_track_top(w, h) - 0.2154 * w
    return max(0.0, y)


FAIRY_NOTE_H = int(math.ceil(BAR_TOP - fairy_top_y(SCREEN_WIDTH, SCREEN_HEIGHT))) + 4
FAIRY_NOTE_TOP = max(0, BAR_TOP - FAIRY_NOTE_H)
FAIRY_NOTE_LEFT = BAR_LEFT
FAIRY_NOTE_WIDTH = BAR_WIDTH
FAIRY_NOTE_HEIGHT = FAIRY_NOTE_H

MONITOR_FAIRY_REGION = {
    "left": FAIRY_NOTE_LEFT,
    "top": FAIRY_NOTE_TOP,
    "width": FAIRY_NOTE_WIDTH,
    "height": FAIRY_NOTE_HEIGHT,
}

MONITOR_FAIRY_COMBINED = {
    "left": BAR_LEFT,
    "top": FAIRY_NOTE_TOP,
    "width": BAR_WIDTH,
    "height": max(BAR_HEIGHT + BAR_TOP_EXTRA, (BAR_BOTTOM - FAIRY_NOTE_TOP)),
}


def get_fairy_monitor(screen_width=None, screen_height=None, bar_top=None, bar_left=None, bar_width=None):
    w = screen_width if screen_width is not None else SCREEN_WIDTH
    h = screen_height if screen_height is not None else SCREEN_HEIGHT
    bt = bar_top if bar_top is not None else BAR_TOP
    bl = bar_left if bar_left is not None else BAR_LEFT
    bw = bar_width if bar_width is not None else BAR_WIDTH
    top_y = fairy_top_y(w, h)
    nh = int(math.ceil(bt - top_y)) + 4
    nt = max(0, bt - nh)
    return {
        "left": bl,
        "top": nt,
        "width": bw,
        "height": nh,
    }


def update_screen_resolution(width=None, height=None, window_x=0, window_y=0):
    """
    Dynamically update target screen/window resolution and recalculate all
    minigame bar and special-rod capture bounding boxes.
    """
    global SCREEN_WIDTH, SCREEN_HEIGHT, WINDOW_X, WINDOW_Y
    global BAR_LEFT, BAR_RIGHT, BAR_TOP, BAR_BOTTOM, BAR_WIDTH, BAR_HEIGHT, MONITOR_BAR
    global STANDARD_BAR_BOTTOM_EXTRA, MONITOR_BAR_STANDARD, MONITOR_BAR_RUINOUS
    global BAR_BOTTOM_EXTRA, MONITOR_BAR_DREAMBREAKER, MONITOR_BAR_BELLONA
    global BELLONA_BAR_LEFT, BELLONA_BAR_RIGHT, BELLONA_BAR_WIDTH, BELLONA_BAR_TOP, BELLONA_BAR_BOTTOM, BELLONA_BAR_HEIGHT
    global STELLARWAVE_BAR_LEFT, STELLARWAVE_BAR_RIGHT, STELLARWAVE_CAPTURE_TOP, STELLARWAVE_CAPTURE_BOTTOM, MONITOR_STELLARWAVE
    global LULLABY_CAPTURE_TOP, LULLABY_BAR_BOTTOM_EXTRA, MONITOR_LULLABY
    global PINION_BAR_MARGIN_X, PINION_BAR_BOTTOM_EXTRA, MONITOR_PINION
    global DUSKWIRE_MARGIN_X, DUSKWIRE_BAR_BOTTOM_EXTRA, MONITOR_DUSKWIRE
    global MONITOR_HALIBUT
    global FAIRY_NOTE_H, FAIRY_NOTE_TOP, FAIRY_NOTE_LEFT, FAIRY_NOTE_WIDTH, FAIRY_NOTE_HEIGHT, MONITOR_FAIRY_REGION, MONITOR_FAIRY_COMBINED
    global CAST_POS_X, CAST_POS_Y

    if width is not None and width > 0:
        SCREEN_WIDTH = int(width)
    if height is not None and height > 0:
        SCREEN_HEIGHT = int(height)
    WINDOW_X = int(window_x)
    WINDOW_Y = int(window_y)

    w = SCREEN_WIDTH
    h = SCREEN_HEIGHT

    BAR_LEFT = WINDOW_X + int(round(w / 3.3160))
    BAR_RIGHT = WINDOW_X + int(round(w / 1.4317))
    BAR_TOP = WINDOW_Y + int(round(h / 1.1871))
    BAR_BOTTOM = WINDOW_Y + int(round(h / 1.1512))
    BAR_WIDTH = BAR_RIGHT - BAR_LEFT
    BAR_HEIGHT = BAR_BOTTOM - BAR_TOP

    # Keep exact 1920x1080 crop dimensions and BAR_LEFT alignment (e.g. Black Fairy)
    # unchanged while padding smaller / non-16:9 captures where track edges & bar height
    # resist shrinking proportionally.
    bar_x_pad = 0 if w >= 1920 else min(18, max(8, int(round((1920 - w) * 0.05))))
    bar_bot_extra = 0 if (w == 1920 and h == 1080) else max(0, 36 - BAR_HEIGHT)
    cap_left = max(WINDOW_X, BAR_LEFT - bar_x_pad)
    cap_width = min(w - (cap_left - WINDOW_X), (BAR_RIGHT + bar_x_pad) - cap_left)
    cap_top = max(WINDOW_Y, BAR_TOP - BAR_TOP_EXTRA)

    MONITOR_BAR = {
        "left": BAR_LEFT,
        "top": cap_top,
        "width": BAR_WIDTH,
        "height": min(h - (cap_top - WINDOW_Y), (BAR_TOP - cap_top) + BAR_HEIGHT + bar_bot_extra),
    }

    STANDARD_BAR_BOTTOM_EXTRA = int(round(44 * (h / 1080.0)))
    MONITOR_BAR_STANDARD = {
        "left": cap_left,
        "top": cap_top,
        "width": cap_width,
        "height": min(h - (cap_top - WINDOW_Y), (BAR_TOP - cap_top) + BAR_HEIGHT + bar_bot_extra + STANDARD_BAR_BOTTOM_EXTRA),
    }

    MONITOR_BAR_RUINOUS = {
        "left": cap_left,
        "top": cap_top,
        "width": cap_width,
        "height": min(h - (cap_top - WINDOW_Y), (BAR_TOP - cap_top) + BAR_HEIGHT + bar_bot_extra + int(round(12 * (h / 1080.0)))),
    }

    MONITOR_BAR_DREAMBREAKER = {
        "left": BAR_LEFT,
        "top": cap_top,
        "width": BAR_WIDTH,
        "height": min(h - (cap_top - WINDOW_Y), (BAR_TOP - cap_top) + BAR_HEIGHT + bar_bot_extra + BAR_BOTTOM_EXTRA),
    }

    BELLONA_BAR_LEFT = WINDOW_X + int(round(w * BELLONA_LEFT_PCT))
    BELLONA_BAR_RIGHT = WINDOW_X + int(round(w * BELLONA_RIGHT_PCT))
    BELLONA_BAR_WIDTH = BELLONA_BAR_RIGHT - BELLONA_BAR_LEFT
    BELLONA_BAR_TOP = BAR_TOP
    BELLONA_BAR_BOTTOM = BAR_BOTTOM
    BELLONA_BAR_HEIGHT = BAR_HEIGHT

    MONITOR_BAR_BELLONA = {
        "left": BELLONA_BAR_LEFT,
        "top": BELLONA_BAR_TOP - BAR_TOP_EXTRA,
        "width": BELLONA_BAR_WIDTH,
        "height": BELLONA_BAR_HEIGHT + BAR_TOP_EXTRA,
    }

    STELLARWAVE_BAR_LEFT = WINDOW_X + int(round(w * 0.220))
    STELLARWAVE_BAR_RIGHT = WINDOW_X + int(round(w * 0.780))
    STELLARWAVE_CAPTURE_TOP = WINDOW_Y + int(round(h * 0.715))
    STELLARWAVE_CAPTURE_BOTTOM = WINDOW_Y + int(round(h * 0.915))
    MONITOR_STELLARWAVE = {
        "left": STELLARWAVE_BAR_LEFT,
        "top": STELLARWAVE_CAPTURE_TOP,
        "width": max(100, STELLARWAVE_BAR_RIGHT - STELLARWAVE_BAR_LEFT),
        "height": max(60, STELLARWAVE_CAPTURE_BOTTOM - STELLARWAVE_CAPTURE_TOP),
    }

    LULLABY_CAPTURE_TOP = max(WINDOW_Y, BAR_TOP - int(round(max(h * 0.165, BAR_WIDTH * 0.22))))
    LULLABY_BAR_BOTTOM_EXTRA = int(round(90 * (h / 1080.0)))
    MONITOR_LULLABY = {
        "left": BAR_LEFT,
        "top": LULLABY_CAPTURE_TOP,
        "width": BAR_WIDTH,
        "height": min(h - (LULLABY_CAPTURE_TOP - WINDOW_Y), max(60, (BAR_BOTTOM + int(round(88 * (h / 1080.0)))) - LULLABY_CAPTURE_TOP)),
    }

    PINION_BAR_MARGIN_X = max(16, int(round(w * 0.02)))
    PINION_BAR_BOTTOM_EXTRA = int(round(72 * (h / 1080.0)))
    MONITOR_PINION = {
        "left": max(WINDOW_X, BAR_LEFT - PINION_BAR_MARGIN_X),
        "top": WINDOW_Y,
        "width": min(w, BAR_WIDTH + 2 * PINION_BAR_MARGIN_X),
        "height": min(h, (BAR_BOTTOM - WINDOW_Y) + int(round(68 * (h / 1080.0)))),
    }

    DUSKWIRE_MARGIN_X = max(12, int(round(w * 0.00625)))
    DUSKWIRE_BAR_BOTTOM_EXTRA = int(round(70 * (h / 1080.0)))
    duskwire_top = max(WINDOW_Y, BAR_TOP - int(round(24 * (h / 1080.0))))
    MONITOR_DUSKWIRE = {
        "left": max(WINDOW_X, BAR_LEFT - DUSKWIRE_MARGIN_X),
        "top": duskwire_top,
        "width": min(w, BAR_WIDTH + 2 * DUSKWIRE_MARGIN_X),
        "height": min(h - (duskwire_top - WINDOW_Y), BAR_HEIGHT + int(round(90 * (h / 1080.0)))),
    }

    halibut_top = max(WINDOW_Y, BAR_TOP - int(round(92 * (h / 1080.0))))
    MONITOR_HALIBUT = {
        "left": BAR_LEFT,
        "top": halibut_top,
        "width": BAR_WIDTH,
        "height": min(h - (halibut_top - WINDOW_Y), (BAR_BOTTOM + STANDARD_BAR_BOTTOM_EXTRA) - halibut_top),
    }

    wk_top = max(WINDOW_Y, BAR_TOP - int(round(WISHKEEPER_SKY_HEIGHT_1080 * (h / 1080.0))))
    MONITOR_WISHKEEPER = {
        "left": BAR_LEFT,
        "top": wk_top,
        "width": BAR_WIDTH,
        "height": min(h - (wk_top - WINDOW_Y), (BAR_BOTTOM + STANDARD_BAR_BOTTOM_EXTRA) - wk_top),
    }

    yarn_top = max(WINDOW_Y, BAR_TOP - int(round(78 * (h / 1080.0))))
    MONITOR_YARNCASTER = {
        "left": BAR_LEFT,
        "top": yarn_top,
        "width": BAR_WIDTH,
        "height": min(h - (yarn_top - WINDOW_Y), (BAR_BOTTOM + STANDARD_BAR_BOTTOM_EXTRA) - yarn_top),
    }

    req_top = max(WINDOW_Y, BAR_TOP - int(round(56 * (h / 1080.0))))
    req_bot = min(WINDOW_Y + h, BAR_BOTTOM + int(round(22 * (h / 1080.0))))
    MONITOR_REQUIEM = {
        "left": BAR_LEFT,
        "top": req_top,
        "width": BAR_WIDTH,
        "height": max(48, req_bot - req_top),
    }

    top_y = fairy_top_y(w, h)
    FAIRY_NOTE_H = int(math.ceil(int(round(h / 1.1871)) - top_y)) + 4
    FAIRY_NOTE_TOP = max(WINDOW_Y, BAR_TOP - FAIRY_NOTE_H)
    FAIRY_NOTE_LEFT = BAR_LEFT
    FAIRY_NOTE_WIDTH = BAR_WIDTH
    FAIRY_NOTE_HEIGHT = FAIRY_NOTE_H

    MONITOR_FAIRY_REGION = {
        "left": FAIRY_NOTE_LEFT,
        "top": FAIRY_NOTE_TOP,
        "width": FAIRY_NOTE_WIDTH,
        "height": FAIRY_NOTE_HEIGHT,
    }

    MONITOR_FAIRY_COMBINED = {
        "left": BAR_LEFT,
        "top": FAIRY_NOTE_TOP,
        "width": BAR_WIDTH,
        "height": max(BAR_HEIGHT + BAR_TOP_EXTRA, (BAR_BOTTOM - FAIRY_NOTE_TOP)),
    }

    CAST_POS_X = WINDOW_X + int(w * 0.5)
    CAST_POS_Y = WINDOW_Y + int(h * 0.5)

    return {
        "width": w,
        "height": h,
        "window_x": WINDOW_X,
        "window_y": WINDOW_Y,
        "bar_left": BAR_LEFT,
        "bar_top": BAR_TOP,
        "bar_width": BAR_WIDTH,
        "bar_height": BAR_HEIGHT,
        "monitor_bar": MONITOR_BAR,
        "monitor_fairy": MONITOR_FAIRY_REGION,
    }


update_resolution = update_screen_resolution


def detect_roblox_window():
    """Detect Roblox / Sober window geometry via cross-platform backend."""
    from fischflow.platform import detect_roblox_window as _detect_win
    return _detect_win()


def auto_detect_resolution(update_config=True):
    """
    Auto-detect target resolution: prioritizes active Roblox/Sober window,
    falling back to primary monitor dimensions via MSS.
    """
    win = detect_roblox_window()
    if win is not None:
        if update_config:
            update_screen_resolution(
                width=win["width"],
                height=win["height"],
                window_x=win["x"],
                window_y=win["y"],
            )
        return win
    try:
        import mss
        sct_factory = getattr(mss, "MSS", mss.mss)
        with sct_factory() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            if update_config:
                update_screen_resolution(
                    width=mon["width"],
                    height=mon["height"],
                    window_x=mon["left"],
                    window_y=mon["top"],
                )
            return {
                "x": mon["left"],
                "y": mon["top"],
                "width": mon["width"],
                "height": mon["height"],
            }
    except Exception:
        pass
    return {"x": 0, "y": 0, "width": SCREEN_WIDTH, "height": SCREEN_HEIGHT}


# Black Fairy Color & Velocity Thresholds
FAIRY_NEEDLE_GREEN_GB_DIFF = 28
FAIRY_NEEDLE_GREEN_GR_DIFF = 8
FAIRY_KNIFE_CORE_MAX = 75
FAIRY_STAR_DARK_MAX = 16
FAIRY_STAR_WIDE_DARK_MAX = 20
FAIRY_STAR_WIDE_BRIGHT_MIN = 50
FAIRY_NOMINAL_SPEED_FAST = 443.0
FAIRY_NOMINAL_SPEED_SLOW = 221.5
FAIRY_SPEED_THRESHOLD = 313.0

# PD Controller Tuning Parameters
KP = 0.5
KD = 0.05
VELOCITY_SMOOTHING = 0.55
STOPPING_DISTANCE_MULTIPLIER = 3.0
DREAMBREAKER_STOPPING_DISTANCE_MULTIPLIER = 3.0
IGNEOUS_STOPPING_DISTANCE_MULTIPLIER = 3.0
DREAMBREAKER_INVERT_PROGRESS = 0.40
STOPPING_DISTANCE_SCALE = 0.032
SMITH_LEAD_S = 0.090  # In-flight input predictor horizon (s) for Roblox/Sober/Windows pipeline lag
SIDE_BAR_RATIO = 0.8

# Camera Behavior
AUTO_LOOK_DOWN_CAMERA = False
AUTO_ZOOM_CAMERA = False

# Action Timings & Delays (seconds)
RESTART_DELAY = 1.0
CAST_HOLD_DURATION = 1.0
BOBBER_WAIT_DELAY = 1.0
SHAKE_SPAM_INTERVAL = 0.010
SHAKE_TIMEOUT = 25.0
NO_SHAKE = False
UNSTICK_AFTER = 2

# Safety & Usability Handlers
AUTO_EQUIP_ON_START = False      # Require user to hold/equip their rod first instead of blindly pressing Slot 1
REQUIRE_EQUIPPED_ROD = False     # Optional startup check for a hotbar selection
FOCUS_GUARD_ENABLED = True       # Auto-pause & release inputs if Roblox loses window focus
MAX_CONSECUTIVE_FAILS = 6        # Safety fail threshold (unstick / disconnect / no-water guard)
SAFETY_AUTO_RETRY = True         # Cool down and auto-retry before permanent Safety Pause (for long AFK)
SAFETY_RETRY_COOLDOWN = 25.0     # Cooldown wait (seconds) before auto-retrying
SAFETY_MAX_RETRIES = 3           # Consecutive cooldown-retry cycles without a catch before Safety Pause
ALWAYS_ON_TOP = True
AUTO_CHECK_UPDATES = True        # Non-blocking GitHub Releases check on startup

# Set a distinct bag key to opt into swapping when the configured rod slot is highlighted.
ROD_SLOT_KEY = "1"
BAG_SLOT_KEY = ""
SLOT_SWAP_DELAY_1 = 0.20
SLOT_SWAP_DELAY_2 = 0.35

# Safe Cast Cursor Position
CAST_POS_X = int(SCREEN_WIDTH * 0.5)
CAST_POS_Y = int(SCREEN_HEIGHT * 0.5)

# Global Hotkeys
HOTKEY_START_PAUSE = "F5"
HOTKEY_EXIT = "F6"

# Minimalist On-Screen HUD & Minigame Bar Overlay
ENABLE_SCREEN_OVERLAY = True
ENABLE_BAR_OVERLAY = True
OVERLAY_HUD_X = 18
OVERLAY_HUD_Y = 38
OVERLAY_HUD_WIDTH = 240
OVERLAY_HUD_HEIGHT = 56

# Auto Appraise (Visual OCR Mode)
APP_MODE = "fishing"  # "fishing" | "appraise" | "shake"
APPRAISE_NPC_MODE = "auto"  # "auto" | "standard" | "shady"
APPRAISE_TARGET_MUTATIONS = ""
APPRAISE_REQUIRE_ALPHA = False
APPRAISE_REQUIRE_SHINY = False
APPRAISE_REQUIRE_SPARKLING = False
APPRAISE_SIZE_MODE = "Any"  # "Any" | "Big or Giant" | "Giant Only"
APPRAISE_MIN_WEIGHT_KG = 0.0
APPRAISE_MATCH_MODE = "any"  # "any" | "all"
APPRAISE_MAX_ROLLS = 100
APPRAISE_MAX_BUDGET = 0  # 0 = unlimited C$ / S$
APPRAISE_ROLL_DELAY = 0.75

# Auto Shake (Manual Fishing Helper — Enter Spam)
SHAKE_ONLY_INTERVAL_MS = 15
SHAKE_ONLY_PAUSE_ON_BITE = False
SHAKE_ONLY_RESUME_DELAY = 0.0
SHAKE_ONLY_SEND_BACKSLASH = False

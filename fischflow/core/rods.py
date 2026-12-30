"""
Central Rod Registry for FischFlow.
Consolidates all fishing rod profiles, CLI aliases, GUI labels, controller tuning
attributes, and overlay visual themes in a single declarative structure.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
from fischflow.core import config


@dataclass(frozen=True)
class RodProfile:
    name: str
    gui_label: str
    cli_flags: Tuple[str, ...]
    match_tokens: Tuple[str, ...]
    stop_mult_attr: str = "STOPPING_DISTANCE_MULTIPLIER"
    accent_hex: str = "#14b8a6"
    fill_rgba: Tuple[int, int, int, int] = (20, 184, 166, 55)
    gradient_stops: Optional[Tuple[Tuple[float, Tuple[int, int, int, int]], ...]] = None
    status_label: str = ""
    has_tuning_panel: Optional[str] = None
    is_bellona: bool = False
    is_fairy: bool = False
    is_astraeus: bool = False
    is_tryhard: bool = False
    is_ruinous: bool = False
    is_dreambreaker: bool = False
    is_stellarwave: bool = False
    is_lullaby: bool = False
    is_pinion: bool = False
    is_duskwire: bool = False
    is_halibut: bool = False
    is_wishkeeper: bool = False
    is_requiem: bool = False


ROD_PROFILES: Tuple[RodProfile, ...] = (
    RodProfile(
        name="None",
        gui_label="Standard Rod (Default — All Normal White-Bar Rods)",
        cli_flags=(),
        match_tokens=("none", "standard", "default"),
        accent_hex="#10b981",
        fill_rgba=(16, 185, 129, 50),
        status_label="Standard Tracking",
    ),
    RodProfile(
        name="Black Fairy",
        gui_label="Black Fairy",
        cli_flags=("--fairy", "--blackfairy"),
        match_tokens=("fairy",),
        accent_hex="#10b981",
        fill_rgba=(16, 185, 129, 55),
        status_label="Black Fairy",
        has_tuning_panel="fairy",
        is_fairy=True,
    ),
    RodProfile(
        name="Bellona's Waraxe",
        gui_label="Bellona's Waraxe",
        cli_flags=("--bellona", "--waraxe"),
        match_tokens=("bellona", "waraxe"),
        accent_hex="#f59e0b",
        fill_rgba=(245, 158, 11, 60),
        status_label="Bellona: Side 1 [LClick] | Side 2 [RClick]",
        has_tuning_panel="bellona",
        is_bellona=True,
    ),
    RodProfile(
        name="Astraeus Serenade",
        gui_label="Astraeus Serenade",
        cli_flags=("--astraeus", "--astra"),
        match_tokens=("astra",),
        accent_hex="#d8c55b",
        fill_rgba=(216, 197, 91, 75),
        gradient_stops=((0.0, (216, 197, 91, 85)), (1.0, (158, 89, 255, 85))),
        status_label="Astraeus: Dual-Edge Gradient",
        has_tuning_panel="astraeus",
        is_astraeus=True,
    ),
    RodProfile(
        name="Tryhard Rod",
        gui_label="Tryhard Rod",
        cli_flags=("--tryhard",),
        match_tokens=("tryhard",),
        stop_mult_attr="TRYHARD_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#f43f5e",
        fill_rgba=(244, 63, 94, 60),
        status_label="Tryhard: Precision Tracking",
        has_tuning_panel="tryhard",
        is_tryhard=True,
    ),
    RodProfile(
        name="Ruinous Oath",
        gui_label="Ruinous Oath",
        cli_flags=("--ruinous", "--oath"),
        match_tokens=("ruinous",),
        stop_mult_attr="RUINOUS_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#fb7185",
        fill_rgba=(244, 63, 94, 55),
        status_label="Ruinous Oath: Perfect Tracking",
        is_ruinous=True,
    ),
    RodProfile(
        name="Sanguine Spire",
        gui_label="Sanguine Spire",
        cli_flags=("--sanguine", "--spire"),
        match_tokens=("sanguine",),
        stop_mult_attr="SANGUINE_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#dc143c",
        fill_rgba=(150, 12, 22, 85),
        status_label="Sanguine Spire: Crimson Tracking",
    ),
    RodProfile(
        name="Rainbow Cluster",
        gui_label="Rainbow Cluster",
        cli_flags=("--rainbow", "--cluster"),
        match_tokens=("rainbow", "cluster"),
        stop_mult_attr="RAINBOW_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#e8dff5",
        fill_rgba=(218, 194, 145, 85),
        gradient_stops=(
            (0.0, (237, 144, 141, 95)),
            (0.35, (218, 194, 145, 95)),
            (0.65, (178, 220, 227, 95)),
            (1.0, (147, 129, 199, 95)),
        ),
        status_label="Rainbow Cluster: Pastel Gradient",
    ),
    RodProfile(
        name="Toxinburst",
        gui_label="Toxinburst",
        cli_flags=("--toxinburst", "--toxin"),
        match_tokens=("toxin",),
        stop_mult_attr="TOXINBURST_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#ce93d8",
        fill_rgba=(156, 62, 245, 70),
        status_label="Toxinburst: Toxic Purple",
    ),
    RodProfile(
        name="Fabulous Rod",
        gui_label="Fabulous Rod",
        cli_flags=("--fabulous", "--fab"),
        match_tokens=("fabulous",),
        stop_mult_attr="FABULOUS_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#f48fb1",
        fill_rgba=(248, 187, 208, 90),
        gradient_stops=((0.0, (248, 187, 208, 95)), (1.0, (206, 147, 216, 95))),
        status_label="Fabulous Rod: Lilac Burst",
    ),
    RodProfile(
        name="Dreambreaker",
        gui_label="Dreambreaker",
        cli_flags=("--dreambreaker", "--dream"),
        match_tokens=("dream", "dreambreaker"),
        stop_mult_attr="DREAMBREAKER_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#8b5cf6",
        fill_rgba=(139, 92, 246, 55),
        status_label="Normal <40%",
        is_dreambreaker=True,
    ),
    RodProfile(
        name="Igneous Rupturer",
        gui_label="Igneous Rupturer",
        cli_flags=("--igneous-rupturer", "--igneous", "--rupturer"),
        match_tokens=("igneous", "rupturer"),
        stop_mult_attr="IGNEOUS_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#f97316",
        fill_rgba=(249, 115, 22, 70),
        gradient_stops=((0.0, (254, 142, 68, 95)), (1.0, (241, 241, 241, 95))),
        status_label="Igneous: Magma Burst",
    ),
    RodProfile(
        name="Evil Pitchfork",
        gui_label="Evil Pitchfork",
        cli_flags=("--evil-pitchfork", "--pitchfork", "--evil"),
        match_tokens=("pitchfork", "evil"),
        stop_mult_attr="EVIL_PITCHFORK_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#ef4444",
        fill_rgba=(183, 28, 28, 85),
        status_label="Evil Pitchfork: Crimson & Claws",
    ),
    RodProfile(
        name="Toxic Spire",
        gui_label="Toxic Spire",
        cli_flags=("--toxic-spire", "--toxicspire", "--toxic"),
        match_tokens=("toxic",),
        stop_mult_attr="TOXIC_SPIRE_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#b388ff",
        fill_rgba=(124, 77, 255, 85),
        status_label="Toxic Spire: Violet Tracking",
    ),
    RodProfile(
        name="Onirifalx",
        gui_label="Onirifalx",
        cli_flags=("--onirifalx", "--oni"),
        match_tokens=("oniri",),
        stop_mult_attr="ONIRIFALX_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#81d4fa",
        fill_rgba=(180, 222, 246, 95),
        gradient_stops=((0.0, (180, 222, 246, 95)), (1.0, (125, 161, 200, 95))),
        status_label="Onirifalx: Sky-Blue Gradient",
    ),
    RodProfile(
        name="Verdant Oath",
        gui_label="Verdant Oath",
        cli_flags=("--verdant-oath", "--verdantoath", "--verdant"),
        match_tokens=("verdant",),
        stop_mult_attr="VERDANT_OATH_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#4ade80",
        fill_rgba=(56, 142, 60, 85),
        status_label="Verdant Oath: Emerald & Blossom",
    ),
    RodProfile(
        name="Blade of Glorp",
        gui_label="Blade of Glorp",
        cli_flags=("--blade-of-glorp", "--glorp", "--blade"),
        match_tokens=("glorp", "blade"),
        stop_mult_attr="BLADE_GLORP_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#bef264",
        fill_rgba=(175, 232, 95, 85),
        status_label="Blade of Glorp: Alien Lime",
    ),
    RodProfile(
        name="Halibut Harpoon",
        gui_label="Halibut Harpoon",
        cli_flags=("--halibut-harpoon", "--halibut", "--harpoon"),
        match_tokens=("halibut", "harpoon"),
        stop_mult_attr="HALIBUT_HARPOON_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#7c6cf0",
        fill_rgba=(81, 66, 150, 90),
        status_label="Halibut Harpoon: Indigo Harpoon",
        is_halibut=True,
    ),
    RodProfile(
        name="Santa's Wishkeeper",
        gui_label="Santa's Wishkeeper",
        cli_flags=("--wishkeeper", "--santas-wishkeeper", "--santa"),
        match_tokens=("wishkeeper", "santa"),
        stop_mult_attr="WISHKEEPER_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#ef4444",
        fill_rgba=(219, 45, 54, 85),
        status_label="Wishkeeper: Gift Collect",
        has_tuning_panel="wishkeeper",
        is_wishkeeper=True,
    ),
    RodProfile(
        name="Nico's Yarncaster",
        gui_label="Nico's Yarncaster",
        cli_flags=("--yarncaster", "--nicos-yarncaster", "--nico"),
        match_tokens=("yarncaster", "yarn", "nico"),
        stop_mult_attr="YARNCASTER_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#f472b6",
        fill_rgba=(244, 114, 182, 85),
        gradient_stops=(
            (0.0, (244, 143, 177, 95)),
            (0.5, (170, 214, 244, 95)),
            (1.0, (248, 209, 152, 95)),
        ),
        status_label="Yarncaster: Pastel Yarn",
    ),
    RodProfile(
        name="Stellarwave Melody",
        gui_label="Stellarwave Melody",
        cli_flags=("--stellarwave", "--stellar", "--melody"),
        match_tokens=("stellar", "melody"),
        stop_mult_attr="STELLARWAVE_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#a78bfa",
        fill_rgba=(186, 148, 224, 85),
        gradient_stops=(
            (0.0, (165, 220, 239, 95)),
            (0.5, (216, 155, 208, 95)),
            (1.0, (134, 100, 168, 95)),
        ),
        status_label="Stellarwave: Zodiac Wheel",
        has_tuning_panel="stellarwave",
        is_stellarwave=True,
    ),
    RodProfile(
        name="Lullaby",
        gui_label="Lullaby",
        cli_flags=("--lullaby", "--lull"),
        match_tokens=("lullaby", "lull"),
        stop_mult_attr="LULLABY_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#f9a8d4",
        fill_rgba=(255, 212, 200, 85),
        gradient_stops=(
            (0.0, (255, 212, 200, 95)),
            (0.5, (251, 234, 192, 95)),
            (1.0, (211, 245, 253, 95)),
        ),
        status_label="Lullaby: Metronome",
        is_lullaby=True,
    ),
    RodProfile(
        name="Pinion's Aria",
        gui_label="Pinion's Aria",
        cli_flags=("--pinion-aria", "--pinion"),
        match_tokens=("pinion", "aria"),
        stop_mult_attr="PINION_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#c084fc",
        fill_rgba=(162, 215, 252, 85),
        gradient_stops=(
            (0.0, (162, 215, 252, 95)),
            (1.0, (212, 168, 255, 95)),
        ),
        status_label="Pinion's Aria: Note Intercept",
        is_pinion=True,
    ),
    RodProfile(
        name="Duskwire",
        gui_label="Duskwire",
        cli_flags=("--duskwire",),
        match_tokens=("duskwire",),
        stop_mult_attr="DUSKWIRE_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#f87171",
        fill_rgba=(220, 60, 75, 85),
        gradient_stops=(
            (0.0, (248, 113, 113, 95)),
            (1.0, (30, 12, 18, 95)),
        ),
        status_label="Duskwire: Narrow Track",
        is_duskwire=True,
    ),
    RodProfile(
        name="Requiem",
        gui_label="Requiem",
        cli_flags=("--requiem", "--req"),
        match_tokens=("requiem",),
        stop_mult_attr="REQUIEM_STOPPING_DISTANCE_MULTIPLIER",
        accent_hex="#28cf89",
        fill_rgba=(40, 207, 137, 85),
        gradient_stops=(
            (0.0, (48, 224, 152, 105)),
            (0.5, (14, 48, 36, 95)),
            (1.0, (48, 224, 152, 105)),
        ),
        status_label="Requiem: Anti-Snap Rhythm",
        has_tuning_panel="requiem",
        is_requiem=True,
    ),
)

_BY_NAME = {p.name: p for p in ROD_PROFILES}


def list_rod_profiles() -> List[RodProfile]:
    return list(ROD_PROFILES)


def resolve_rod_name(raw_name: Optional[str]) -> str:
    """Resolve any rod string/alias/GUI label into the canonical rod profile name."""
    if not raw_name:
        return "None"
    raw_l = str(raw_name).strip().lower()
    if not raw_l or raw_l in ("none", "standard", "standard rod", "default"):
        return "None"

    # Specific disambiguation rules (Toxic Spire vs Sanguine Spire, Verdant Oath vs Ruinous Oath)
    if "toxic" in raw_l and "burst" not in raw_l:
        return "Toxic Spire"
    if "verdant" in raw_l:
        return "Verdant Oath"
    if "ruinous" in raw_l or ("oath" in raw_l and "verdant" not in raw_l):
        return "Ruinous Oath"
    if "sanguine" in raw_l or ("spire" in raw_l and "toxic" not in raw_l):
        return "Sanguine Spire"

    for profile in ROD_PROFILES:
        if raw_l == profile.name.lower() or raw_l == profile.gui_label.lower():
            return profile.name
        for tok in profile.match_tokens:
            if tok and tok in raw_l:
                return profile.name

    return str(raw_name).strip()


def get_rod_profile(rod_name: Optional[str]) -> RodProfile:
    canonical = resolve_rod_name(rod_name)
    return _BY_NAME.get(canonical, ROD_PROFILES[0])


def get_stopping_multiplier(rod_name: Optional[str]) -> float:
    profile = get_rod_profile(rod_name)
    default_mult = getattr(config, "STOPPING_DISTANCE_MULTIPLIER", 3.0)
    return float(getattr(config, profile.stop_mult_attr, default_mult))

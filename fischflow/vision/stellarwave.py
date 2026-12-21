"""
Stellarwave Melody vision detection and Zodiac Wheel sequence solver.

Detects:
  1. Pastel cyan -> pink -> purple gradient catching bar (`bar_left`, `bar_right`, `bar_center`).
  2. Vertical icy-lavender fish needle + overhead orange music note head (`fish_x`).
  3. Zodiac Wheel minigame phase (`zodiac_active`):
     - 12 overhead Zodiac stars (`lit_count` 0..12 from Aries to Pisces).
     - Shuffled Zodiac symbols across 12 track slots via foreground mask extraction
       against the bar gradient + dark track background, scored using normalized
       cross-correlation against 16x16 Zodiac glyph templates + appearance onset order.
"""

import time
import numpy as np
from fischflow.core import config
from fischflow.vision.common import find_row_runs

ZODIAC_NAMES = (
    "Aries",
    "Taurus",
    "Gemini",
    "Cancer",
    "Leo",
    "Virgo",
    "Libra",
    "Scorpio",
    "Sagittarius",
    "Capricorn",
    "Aquarius",
    "Pisces",
)

# 12 x 16x16 normalized glyph intensity templates (Aries .. Pisces)
_ZODIAC_TPL_HEX = (
    "E9E3E2EDECBB6C0F0000051497EBE3D6C6BAB9B7C9F0CD8315000EB1EDC3B8C0C3ECF3E5C0BBEEC5762F91E9BAC5EFFDDFE0AABAEEC2C0F6B3ACEDC0C0F0C1B7E9BA63177BEFBAD3F6F2D6BBF3B77020E2BC4B0008AFD9B9F8F7B9D9D3870900CCCF54000031EBB8D8DBB9F4A1380B3AC6D54C000001C0CCBDBDCCE28D455C5CD1800D00000073E0B7B7E4C166455C5C09020000000036EDB7B7F1A62E01174500000000000016EFB8BAF59C1D06030000000000000005E9BAC4E993020B070400000000000000DDC4CDDE87060F0D0A00000403000000C9C8D4D6720A12100D00000505020000C5C4D5D07207131412000407070703009AD0E0C65F09141212"
    "007F4642720300000000000DA361265900595B169E33010000000444C5414534001A8F18569C47140C195BD667287606000064693257B2BEB5D5D7823C563600000008AA883C3148665945436A740200000006AAA448314E615E514064A0130000002D933A48ADB2949FB588365B76010005742540A853120B0D2D78622A822F002068159F4E06000000032D6F4C3079004A3E389C1900000000001051651F9500533F5591060000000000084B661F9F004F413AA01800000000000B50682095002D6211A1480200000001276D4E387B0006711F4CA54F0A0506287F602D802F00002C7E3B4EB1A78FA6BC8E3C55750300000155A74A33507A695543657C0F00"
    "C9B07E5F43493B3F4144648BB3D2C4378AC3BFB7B5B8B1B0C7C5C1BFC090763A04246BC6CFA3A7B9A5B5CA7A344A321B01020E85E03C4245438CEE40351F090600010773DE2A3B0E0363EE40330D05040001066FDD2835030050EE41320B040300010672DE2A3004014FEE41320B040400010580DD282F05024FEF42320A050500010584DD292D040253F04B320A050600010580DD2A2F040255F159300A060600010575DE2A2F050259F05A2E08060600010576DE2A36090367F15B2F09050600020586DF2F3C342D93EF5B300E0605020835BADC85949C96A8D866342B0F0957A9BBC3B8B7B9BBBDBDC1B387624326D8BBB49B858A7178818FB5C3D3C8B449"
    "083084B4977155504D4B4B4B5069767C60B58E554A7091A8ABACAFA7926D2D86B2644F4DB2B77D3A322C2E4669A7A55B5A514F494CA84F0A0100000513717B3A6497BCAF613B8A0F0100002F939C8E838D392F76C9447725020034C67554494A68130A11D0705844060ECA6D4C93BCC061160C24D46C59430852BD32914D1F479A543D9FCB407C24078187407D08040860A4C2B05D3A750D017F8D3B8F14040E68534E444B8519040045C2398571386D8498988D5C140601000BC1794F87B4AE0D2029130C0A0301000164DD8E644B47096096754C3721182055A5D6D07E44440CC2646F87A2C0C4C8BF9E7C564471980796856C544D4C4C4A4744627C8E541C"
    "0000000007489A75899883494F0E010000000000249670ACC8C6CDAD3454010001010008637C8A7D260B43DC63550C000101000B8E73813C0401029E8C4E280001020202AD6B872102010089895C2C0002020209C46E782B020103B26B6921000202075CBE795355080028C05F7702000116829E7C7641712F1CAE797042000002689579B9C7953D87B2AB60790800000AA6689C989FD95A89C7648B2300000014B950878594D35DB48971610000000000A6705C94A7B456B65D8521010000000041BE7E7E8E6497A54B620D04010100000153AAA099A1C98C5658100870312F0000010F2E2F33A39F3E77435EC738480000000203020339C6596BA1AA7A5631"
    "9E93A8B07E6864857B625D757595624485AD9A967B8C7567648C7A5D86C19A385B95AB8FB39E955C94B49C51BAD2AE26587DB396A3919655A48C9B66A1C0B33A567BB39E807BA14F8B5793788DBBB654557AB39D6E6EA75A875098798CBCB8545679B4986C6EA660854BA0798CC5B02E557DB4966570A2597E48AC788FC8AE2E567EB4965F6E9B567A49AF7891CDA734567FB5965E6B9D57774AB17899CB983D5682B4975A77A15A694BB0789BC079425783B4905668A1586451B07987A55340587FB48B514AA458614BAF7F6E9C3D2D577BA691422790846032B38C6E72541E29444818100F1F271666A4906F876A2603030201030104071FA47957789B962F"
    "0000000C70A69C917B74666F4808000000001EAD987A6C7F83937E604C680C00000EB1854B606B473F54A0B06B3D670201709A3C6D3301000102095EC14F5B3503BD584D45000000000000029996315E20B5416E0F000000000000004BB8286720B4406B100000000000000041B92A6A05C252533900000000000001819B2F6A31BE8B2F7503000000000012BD5D5677869CAA6240320000000003898F4C7C837A7B7B7B24410000000003B57C7C7B7B7678787753150000000100528186888A0101010100000000000200000414181C010101000100000001020101000000006769686767666563625550504E4C4C4E7D7B7C7D7D7D7D7D7D7D7D7C7C7E7D7C"
    "A59EB4A09F9DB79D9934450F00000000D5A362A1E0A77081E47E343300000000B6B62798DDBC326FD3C71C5200000000A2A32688D3C52468BCDE1F5007000000A19C2A6DBCC523659CE8314F0E000000A29B3568BBC5236591E9394D0E000000A39B3763C1C5246496E8394E0E000000A49B365FBFC72463A6E1264E0E000000A49C365CBDD324639DDA1F4E0C000000A49C365ABBD424629ED9215009000000A39C3956B3D4255FACD921560B010000959D39478DD525569CD8214E32715A395C875827339D523F4DE56C596FE19E1B03121302020C150408C3C1949DA5A2530101010101010000001A9EB3B2AB967101010101000000000000022BA6DC8A2E"
    "0202010001010C1CB0B1B19C9C9C9E9E020201000101081179E7F0D5F2CCA79E02020101010002040E3A9FCCD6A6A2AE02020101010000000C1190D6B29CE8BB02020101010002070F5EECB59EBADABD030302010102090F57E7C6A2B793C7BD2C202A1C070D1359E7C2B3B68F78B6BF47C8DFA0784E84EAC1B1D4896E486CB972C7BFEABCC8EDBCAED8A56A231F356250DDBABFF2F3BBA9D8A67D1600010B1F3B95E8B9BBB8ACD8A8811E00000101023A5CECE2ACAAD8C98E5C0200000001023C8FECBCB4B2BCD4976E08010000010277E1BAB9EDEAB4BCC48C310101000101DDB9B9F0C7D8E6B3BBA5570301010101BBB8E8B08B76A3D4C48E2D0302010001"
    "8873535A6393ABA98F61371302000001B88E9889AEA592ADB37B681A0A000001BDBD9FC0AB8779558FA5642B1001000162B6BFBC8583372767B16339140201025684C0B28954221F5DAC663E160302035670C1A19422171B69A95E39150402035667B4A29214131A66AD603C160A06065660B49D7C12131B6EA36C471B2C261C565CAC9765100F1C6D97757682A49A714C4C67681C060E1C6CA789AC9E9CBAB80602010102010D1A66AEA2927F6A8FD70101010002010E1949B8A47876275AD2010101010204161B54AD976D6D4471D00101010B1E25254395A9A59F839CB5B400012353516578A2A26990A0A9A89F5D00005076A9ACB0996F6825243D4D432A"
    "000000000000010000000000000000004938110200040A090A080300010002059BA1903F1B202761543C1208043C8169C3C09D9B3D46A8ACA85C4F0F1DC3C3C49CC4C68E81ABA561B79F473E9FA58BC99486C6A1A3C86B5954C45D84C654438B706F9ACDB4955D2B1B7FB6A68C35191B6663678E704F371D15174E62441A090A9897917137282E4C5341160E0D387354C5C090913B46B6B3A650460F21B9C6C3A4CBC48867A7AD67B4944A3091B296D2958FC9A09BCF685A6CC44E84C6703F99736DA5C8B19E522B1AA4ADA49539182C1A4D64968356310F0F1663784F1D08050007274623100701010507090905010000000000000001000000000001000201"
    "28C35257470300000000000162B544810CB38934741F010000000029C46C51780324D2712E6A0501000003A48F448A2903036EB7376D1E0301003DC251735309030217DB663C520401029C92408B2007040420C6982584240826DD625D85250A1E6082C6AE3082968CA2DD566396835F9C9677786F686C75797B746B6E664C6B90A686897D5C718384898866688479871A4E7EBEB92A969B8D9DE55278A78446050413B79A2C8323072DDC615277150804030AD46F3858040003AC9036791305040342CC4C632B0200005EB943752C060505AE8F2C770A02000113CD7240640E0549C2524F3F03010001037FA942693414C376337409020302010119C879356F"
)

# 64-bin RGB gradient along the Stellarwave catching bar (left cyan -> mid pink -> right purple)
_BAR_GRAD_HEX = (
    "EDDEACEADBADE8D7B1E6D2B3E3CBB7E3C8BBE1C3BDDFBEC0DDBAC3DBB4C5D8B0C8D6ACC9D1A5C9CFA0CBCB9BCBC997CCC693CEC18CCEBF89D0BC84D0B87DD2B7"
    "7AD1B779CEB778CCB776C9B875C6B773C2B672C0B671BCB570B8B56FB5B46DB2B46CAFB36BACB36AA8B369A6B165A0AF639CAE6298AE6095AB5E90AB5D8DA9"
    "5C8AA95A86A75982A6577EA55579A35377A25476A15375A054759F54759E55739C54729C54729B547099547097546E93536A9153698D52668A5265875262855360"
)

_ZODIAC_TPL = np.frombuffer(bytes.fromhex(_ZODIAC_TPL_HEX), dtype=np.uint8).reshape(12, 16, 16).astype(np.float32) / 255.0
_BAR_GRAD_RGB = np.frombuffer(bytes.fromhex(_BAR_GRAD_HEX), dtype=np.uint8).reshape(64, 3)[:, ::-1].astype(np.int16)

# Precomputed 9 shifted versions (dy, dx in -1..1) of each template for fast vectorized scoring
_ZODIAC_TPL_SHIFTS = np.stack(
    [
        np.roll(np.roll(_ZODIAC_TPL, dy, axis=1), dx, axis=2)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    ],
    axis=1,  # shape (12, 9, 16, 16)
)


class StellarwaveState:
    """Temporal state for Stellarwave Melody tracking and Zodiac Wheel sign sequencing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_bar_l = None
        self.last_bar_r = None
        self.last_bar_w = 0
        self.last_bar_top = None
        self.last_fish_x = -1
        self.fish_lost_age = 0
        self.zodiac_active = False
        self.lit_count = 0
        self.slot_first_t = [0.0] * 12
        self.clicked_slots = set()
        self.phase_started_t = 0.0

    def reset_zodiac_phase(self, now=None):
        self.zodiac_active = True
        self.slot_first_t = [0.0] * 12
        self.clicked_slots.clear()
        self.phase_started_t = time.perf_counter() if now is None else float(now)


def _select_best_bar_run(runs, w, last_bar_l=None, last_bar_w=0, min_w=80, max_w=900):
    candidates = [r for r in runs if min_w <= (r[1] - r[0] + 1) <= max_w]
    if not candidates:
        return None
    if last_bar_l is not None and last_bar_w > 0:
        best_r = None
        best_score = -1e9
        for r in candidates:
            rw = r[1] - r[0] + 1
            dist_pen = abs(r[0] - last_bar_l) * 0.5
            w_pen = abs(rw - last_bar_w) * 1.2
            score = rw - dist_pen - w_pen
            if score > best_score:
                best_score = score
                best_r = r
        return best_r
    return max(candidates, key=lambda r: r[1] - r[0] + 1)


_SUB_Y = np.array([0.25, 0.25, 0.75, 0.75], dtype=np.float32)
_SUB_X = np.array([0.25, 0.75, 0.25, 0.75], dtype=np.float32)
_GRID_IDX = np.arange(16, dtype=np.float32)


def _extract_slot_mask_vec(frame_rgb, y0_sym, x0_sym, cell, bar_l, bar_r, bar_c, fx, sb, dark_bg):
    """Vectorized 16x16 foreground glyph mask extraction for one Zodiac slot."""
    h_in, w_in = frame_rgb.shape[:2]
    ys = np.rint(y0_sym + cell * (_GRID_IDX[:, None] + _SUB_Y[None, :])).astype(np.int32)  # (16, 4)
    xs = np.rint(x0_sym + cell * (_GRID_IDX[:, None] + _SUB_X[None, :])).astype(np.int32)  # (16, 4)

    valid_y = (ys >= 0) & (ys < h_in)
    valid_x = (xs >= 0) & (xs < w_in)
    ys_c = np.clip(ys, 0, h_in - 1)
    xs_c = np.clip(xs, 0, w_in - 1)

    bar_w = float(max(1, bar_r - bar_l))
    u = (xs.astype(np.float32) - bar_l) / bar_w
    skip_piano = np.abs(xs - bar_c) <= (24.0 * sb)
    skip_fish = np.abs(xs - fx) <= (9.0 * sb)
    skip_border = ((u < 0.03) & (xs >= bar_l - 6.0 * sb)) | ((u > 0.97) & (xs <= bar_r + 6.0 * sb))
    valid_col = valid_x & (~skip_piano) & (~skip_fish) & (~skip_border)  # (16, 4)

    # Pair (_SUB_Y[m], _SUB_X[m]) for m in 0..3: shape (16, 16, 4)
    yy_4 = ys_c[:, None, :]  # (16, 1, 4)
    xx_4 = xs_c[None, :, :]  # (1, 16, 4)
    valid_4 = valid_y[:, None, :] & valid_col[None, :, :]  # (16, 16, 4)

    in_bar = (u >= 0.03) & (u <= 0.97)  # (16, 4)
    bidx = np.clip((u * 64.0).astype(np.int32), 0, 63)
    exp_col = np.where(in_bar[:, :, None], _BAR_GRAD_RGB[bidx], dark_bg[None, None, :])  # (16, 4, 3)

    sampled = frame_rgb[yy_4, xx_4].astype(np.int16)  # (16, 16, 4, 3)
    diff = np.max(np.abs(sampled - exp_col[None, :, :, :]), axis=3)  # (16, 16, 4)
    hits = np.sum((diff >= 38) & valid_4, axis=2)  # (16, 16)
    kc = np.sum(valid_4, axis=2)  # (16, 16)

    known_16 = kc >= 2
    mask_16 = np.zeros((16, 16), dtype=np.float32)
    mask_16[known_16] = hits[known_16] / kc[known_16].astype(np.float32)
    return mask_16, known_16


def _score_slot_against_templates(mask_16, known_16):
    """Return length-12 array of best 3x3-shifted Pearson correlations for one slot."""
    n = int(known_16.sum())
    if n < 24:
        return np.full(12, -9.0, dtype=np.float32)

    a = mask_16[known_16].astype(np.float32)
    sa = float(a.sum())
    saa = float(np.dot(a, a))
    var_a = saa - (sa * sa) / n
    if var_a <= 1e-6:
        return np.full(12, -9.0, dtype=np.float32)

    # b shape: (12, 9, n)
    b = _ZODIAC_TPL_SHIFTS[:, :, known_16]
    sb = b.sum(axis=2)
    sbb = np.sum(b * b, axis=2)
    sab = np.tensordot(b, a, axes=([2], [0]))  # shape (12, 9)

    den = var_a * (sbb - (sb * sb) / n)
    valid = den > 1e-6
    corr = np.full((12, 9), -9.0, dtype=np.float32)
    corr[valid] = (sab[valid] - (sa * sb[valid]) / n) / np.sqrt(den[valid])
    return np.max(corr, axis=1)


def _read_zodiac_stars(frame_rgb, off_x, off_y, win_w, win_h):
    """
    Detect the 12 overhead Zodiac stars row (`Aries` .. `Pisces`) when screen dims.
    Returns `(stars_valid, lit_count)`.
    """
    h_in, w_in = frame_rgb.shape[:2]
    sb = min(win_h / 1440.0, win_w / 2560.0)
    star_pitch = 0.0625 * win_h
    star_y = int(round(0.7398 * win_h - off_y))
    half_y = max(6, int(round(12 * sb)))
    half_x = max(7, int(round(14 * sb)))
    if star_y - half_y < 0 or star_y + half_y >= h_in:
        return False, 0

    center_x = win_w / 2.0 - off_x
    lit_flags = []
    purple_counts = []
    min_lit_px = max(35, int(round(180 * (sb ** 2))))
    min_star_px = max(12, int(round(55 * (sb ** 2))))

    for i in range(12):
        sx = int(round(center_x + (i - 5.5) * star_pitch))
        x0 = max(0, sx - half_x)
        x1 = min(w_in, sx + half_x + 1)
        if x1 - x0 < 5:
            return False, 0
        patch = frame_rgb[star_y - half_y : star_y + half_y + 1, x0:x1].astype(np.int16)
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        lum = (r + g + b) // 3
        lit_px = int(np.sum(lum >= 205))
        # Unlit 4-point star stroke has soft lavender/purple glow over near-black background
        outline_px = int(np.sum((b >= 70) & (r >= 45) & ((b - g) >= 12)))
        lit_flags.append(lit_px >= min_lit_px)
        purple_counts.append(lit_px + outline_px >= min_star_px)

    # All 12 star locations must show either a lit white star or the unlit star outline
    if sum(1 for ok in purple_counts if ok) < 10:
        return False, 0

    # Lit count is contiguous from Aries (index 0)
    lit_count = 0
    for is_lit in lit_flags:
        if is_lit:
            lit_count += 1
        else:
            break
    return True, lit_count


def detect_stellarwave(frame_rgb, state=None):
    """
    Detect Stellarwave Melody bar, fish needle, and Zodiac Wheel slot target.
    Supports both full-window RGB frames (`1920x1080`) and cropped `MONITOR_STELLARWAVE` frames.
    """
    if state is None:
        state = StellarwaveState()

    win_w = int(getattr(config, "SCREEN_WIDTH", 1920) or 1920)
    win_h = int(getattr(config, "SCREEN_HEIGHT", 1080) or 1080)
    win_x = int(getattr(config, "WINDOW_X", 0) or 0)
    win_y = int(getattr(config, "WINDOW_Y", 0) or 0)

    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim < 3:
        return {
            "active": False,
            "bar_found": False,
            "bar_left": -1,
            "bar_right": -1,
            "bar_center": -1,
            "fish_found": False,
            "fish_x": -1,
            "target_x": -1,
            "frame_width": 0,
            "special_rod": "Stellarwave Melody",
            "zodiac_active": False,
            "lit_count": 0,
            "click_slot": -1,
            "click_screen_x": -1,
            "click_screen_y": -1,
            "target_sign": "",
        }

    h_in, w_in = frame_rgb.shape[:2]
    # Infer whether input is full-window (offline tests/diagnostics) or cropped MONITOR_STELLARWAVE
    is_cropped = h_in <= int(win_h * 0.50)
    if is_cropped:
        off_x = int(getattr(config, "STELLARWAVE_BAR_LEFT", int(round(win_w * 0.220)))) - win_x
        off_y = int(getattr(config, "STELLARWAVE_CAPTURE_TOP", int(round(win_h * 0.715)))) - win_y
    else:
        off_x = 0
        off_y = 0

    sb = min(win_h / 1440.0, win_w / 2560.0)
    now = time.perf_counter()

    res = {
        "active": False,
        "bar_found": False,
        "bar_left": -1,
        "bar_right": -1,
        "bar_center": -1,
        "fish_found": False,
        "fish_x": -1,
        "target_x": -1,
        "frame_width": w_in,
        "special_rod": "Stellarwave Melody",
        "zodiac_active": False,
        "lit_count": state.lit_count,
        "click_slot": -1,
        "click_screen_x": -1,
        "click_screen_y": -1,
        "target_sign": "",
    }

    # Track horizontal bounds in input frame coordinates
    track_x0 = max(0, int(round(win_w * 0.220 - off_x)))
    track_x1 = min(w_in, int(round(win_w * 0.780 - off_x)))
    if track_x1 - track_x0 < 80:
        track_x0, track_x1 = 0, w_in

    # 1. Bar interior band detection (y ~ 0.842..0.892 * win_h)
    yb0 = max(0, min(h_in - 2, int(round(0.842 * win_h - off_y))))
    yb1 = max(yb0 + 2, min(h_in, int(round(0.892 * win_h - off_y))))
    roi_bar = frame_rgb[yb0:yb1, track_x0:track_x1].astype(np.int16)
    br, bg, bb = roi_bar[:, :, 0], roi_bar[:, :, 1], roi_bar[:, :, 2]
    chroma = np.maximum(np.maximum(br, bg), bb) - np.minimum(np.minimum(br, bg), bb)
    # Require pastel chroma >= 22 and exclude super-bright white Zodiac click halos
    is_flash_halo = (br >= 218) & (bg >= 205) & (bb >= 225) & ((bb - bg) <= 26)
    bar_fill = (bb >= 128) & (br >= 92) & (bg >= 80) & ((bb + br) >= 228) & (chroma >= 22) & (~is_flash_halo)
    col_cov = np.mean(bar_fill, axis=0)

    # Bridge across the ~28px center piano icon without jumping dark gaps onto outer Zodiac glyphs
    raw_runs = find_row_runs(col_cov >= 0.62, gap=4)
    gap_bridge = max(14, int(round(40 * sb)))
    max_bar_span = int(round(0.50 * win_w))
    bridged_runs = []
    for s, e in raw_runs:
        if bridged_runs and (s - bridged_runs[-1][1] - 1) <= gap_bridge and (e - bridged_runs[-1][0] + 1) <= max_bar_span:
            bridged_runs[-1][1] = e
        else:
            bridged_runs.append([s, e])

    # Every genuine Stellarwave bar transitions cyan -> pink -> purple, rejecting solid blue snow/water
    pink_mask = (br >= 165) & ((br - bg) >= 24) & (bb >= 150)
    col_pink = np.mean(pink_mask, axis=0) >= 0.50
    shifted_runs = []
    for s, e in bridged_runs:
        rw = e - s + 1
        if rw >= max(60, int(round(0.08 * win_w))):
            min_pink = max(8, min(24, int(round(rw * 0.14))))
            if int(np.sum(col_pink[s : e + 1])) >= min_pink:
                shifted_runs.append((s + track_x0, e + track_x0))

    best_bar = _select_best_bar_run(
        shifted_runs,
        w_in,
        last_bar_l=state.last_bar_l,
        last_bar_w=state.last_bar_w,
        min_w=max(60, int(round(0.08 * win_w))),
        max_w=max_bar_span,
    )

    if best_bar is not None:
        bl, br_x = int(best_bar[0]), int(best_bar[1])
        res["bar_found"] = True
        res["bar_left"] = bl
        res["bar_right"] = br_x
        res["bar_center"] = (bl + br_x) // 2
        res["active"] = True
        state.last_bar_l = bl
        state.last_bar_r = br_x
        state.last_bar_w = br_x - bl + 1

    # Refine frame top Y dynamically around 0.8407 * win_h (908 on 1080p)
    bar_frame_top = int(round(0.8407 * win_h - off_y))
    if res["bar_found"]:
        ft_y0 = max(0, int(round(0.830 * win_h - off_y)))
        ft_y1 = max(ft_y0 + 4, min(h_in, int(round(0.855 * win_h - off_y))))
        sample_cx = max(track_x0 + 10, min(track_x1 - 10, res["bar_center"]))
        patch_ft = frame_rgb[ft_y0:ft_y1, max(0, sample_cx - 25) : min(w_in, sample_cx + 26)].astype(np.int16)
        if patch_ft.size > 0:
            bright_row = np.mean((patch_ft[:, :, 2] >= 120) & (patch_ft[:, :, 0] >= 75), axis=1) >= 0.45
            idx_rows = np.where(bright_row)[0]
            if len(idx_rows) > 0:
                bar_frame_top = ft_y0 + int(idx_rows[0])
                state.last_bar_top = bar_frame_top
    elif state.last_bar_top is not None:
        bar_frame_top = state.last_bar_top

    # 2. Fish needle & overhead orange music note head detection
    max_needle_w = max(12, int(round(24 * sb)))
    stick_y0 = max(0, int(round(0.833 * win_h - off_y)))
    stick_y1 = max(stick_y0 + 2, int(round(0.841 * win_h - off_y)))
    fish_x = -1

    # Overhead orange music note head (y ~ 0.775..0.832 * win_h)
    note_y0 = max(0, int(round(0.775 * win_h - off_y)))
    note_y1 = max(note_y0 + 2, int(round(0.832 * win_h - off_y)))
    orange_x = -1
    if note_y1 > note_y0:
        n_roi = frame_rgb[note_y0:note_y1, track_x0:track_x1].astype(np.int16)
        nr, ng, nb = n_roi[:, :, 0], n_roi[:, :, 1], n_roi[:, :, 2]
        m_orange = (nr >= 205) & (ng >= 100) & (ng <= 190) & (nb <= 130) & ((nr - nb) >= 90)
        o_runs = find_row_runs(np.sum(m_orange, axis=0) >= max(2, int(round(3 * sb))), gap=2)
        o_runs = [r for r in o_runs if (r[1] - r[0] + 1) <= max(24, int(round(42 * sb)))]
        if o_runs:
            best_o = max(o_runs, key=lambda r: int(np.sum(m_orange[:, r[0] : r[1] + 1])))
            orange_x = track_x0 + (best_o[0] + best_o[1]) // 2

    # Needle cap just above bar frame (icy cyan-lavender vertical pill)
    if stick_y1 > stick_y0:
        s_roi = frame_rgb[stick_y0:stick_y1, track_x0:track_x1].astype(np.int16)
        sr, sgg, sbb = s_roi[:, :, 0], s_roi[:, :, 1], s_roi[:, :, 2]
        m_needle_tip = (sbb >= 185) & (sgg >= 155) & (sr >= 145) & ((sbb - sr) <= 95)
        t_runs = find_row_runs(np.mean(m_needle_tip, axis=0) >= 0.55, gap=1)
        t_runs = [(r[0] + track_x0, r[1] + track_x0) for r in t_runs if 2 <= (r[1] - r[0] + 1) <= max_needle_w]
        if t_runs:
            if orange_x >= 0:
                best_t = min(t_runs, key=lambda r: abs(((r[0] + r[1]) // 2) - orange_x))
                if abs(((best_t[0] + best_t[1]) // 2) - orange_x) <= max(22, int(round(36 * sb))):
                    fish_x = (best_t[0] + best_t[1]) // 2
            if fish_x < 0:
                if state.last_fish_x >= 0:
                    best_t = min(t_runs, key=lambda r: abs(((r[0] + r[1]) // 2) - state.last_fish_x))
                else:
                    best_t = max(t_runs, key=lambda r: int(np.sum(m_needle_tip[:, r[0] - track_x0 : r[1] - track_x0 + 1])))
                fish_x = (best_t[0] + best_t[1]) // 2

    if fish_x < 0 and orange_x >= 0:
        fish_x = max(track_x0, orange_x - int(round(3 * sb)))

    if fish_x >= 0 and res["bar_found"]:
        res["fish_found"] = True
        res["fish_x"] = int(fish_x)
        res["target_x"] = int(fish_x)
        state.last_fish_x = int(fish_x)
        state.fish_lost_age = 0
    elif res["bar_found"] and state.last_fish_x >= 0 and state.fish_lost_age < 6:
        state.fish_lost_age += 1
        res["fish_found"] = True
        res["fish_x"] = state.last_fish_x
        res["target_x"] = state.last_fish_x
    else:
        if not res["bar_found"]:
            state.last_fish_x = -1
            state.fish_lost_age = 0
        else:
            state.fish_lost_age += 1

    # 3. Zodiac Wheel phase detection (dark screen + 12 stars above bar)
    dark_y = max(0, min(h_in - 1, bar_frame_top - max(6, int(round(12 * sb)))))
    dark_sample = frame_rgb[dark_y, track_x0:track_x1 : max(1, (track_x1 - track_x0) // 24)].astype(np.int16)
    is_dark = bool(dark_sample.size > 0 and np.median(np.sum(dark_sample, axis=1)) <= 95)

    stars_valid, lit_count = _read_zodiac_stars(frame_rgb, off_x, off_y, win_w, win_h)
    zodiac_active = bool(stars_valid and is_dark and res["bar_found"])

    if zodiac_active:
        if not state.zodiac_active or (lit_count == 0 and state.lit_count > 0) or (lit_count + 1 < state.lit_count):
            state.reset_zodiac_phase(now=now)
        elif lit_count < state.lit_count:
            lit_count = state.lit_count
        state.zodiac_active = True
        state.lit_count = lit_count
        res["zodiac_active"] = True
        res["lit_count"] = lit_count

        if lit_count < 12:
            # Identify the target Zodiac glyph slot k (0..11) for sign index `lit_count`
            slot_pitch = 115.5 * (win_w / 2560.0)
            sz = 64.0 * sb
            y0_sym = bar_frame_top + 11.0 * sb
            cell = sz / 16.0
            bar_l = res["bar_left"]
            bar_r = res["bar_right"]
            bar_w = max(1, bar_r - bar_l)
            bar_c = (bar_l + bar_r) / 2.0
            fx = res["fish_x"] if res["fish_found"] else -9999
            dark_bg = np.median(dark_sample, axis=0).astype(np.int16)

            slot_scores = []
            for k in range(12):
                cx = win_w / 2.0 - off_x + (k - 5.5) * slot_pitch
                x0_sym = cx - sz / 2.0
                mask_16, known_16 = _extract_slot_mask_vec(
                    frame_rgb, y0_sym, x0_sym, cell, bar_l, bar_r, bar_c, fx, sb, dark_bg
                )

                fg_mean = float(mask_16[known_16].mean()) if known_16.any() else 0.0
                is_empty = fg_mean < 0.11
                if not is_empty and state.slot_first_t[k] == 0.0:
                    state.slot_first_t[k] = now

                if is_empty or k in state.clicked_slots:
                    continue

                corrs = _score_slot_against_templates(mask_16, known_16)
                target_sc = float(corrs[lit_count])
                best_other_idx = int(np.argmax(corrs[lit_count:])) + lit_count
                best_other_sc = float(corrs[best_other_idx])
                # Penalize lightly if another remaining sign clearly fits much better
                adj_score = target_sc
                if best_other_idx != lit_count and best_other_sc >= 0.50 and best_other_sc >= target_sc + 0.20:
                    adj_score -= 0.35
                slot_scores.append((adj_score, target_sc, -state.slot_first_t[k], k, cx))

            if slot_scores:
                slot_scores.sort(reverse=True)
                best_adj, best_raw, _, best_k, best_cx = slot_scores[0]
                if best_adj >= 0.15 and best_raw >= 0.30:
                    click_cx_scr = win_x + off_x + best_cx
                    fish_scr = (win_x + off_x + fx) if fx >= 0 else -9999.0
                    if abs(fish_scr - click_cx_scr) < 20.0 * sb:
                        click_cx_scr += (-22.0 * sb) if fish_scr >= click_cx_scr else (22.0 * sb)
                    click_cy_scr = win_y + off_y + bar_frame_top + round(36.0 * sb)
                    res["click_slot"] = int(best_k)
                    res["click_screen_x"] = int(round(click_cx_scr))
                    res["click_screen_y"] = int(round(click_cy_scr))
                    res["target_sign"] = ZODIAC_NAMES[lit_count]
    else:
        if state.zodiac_active:
            state.zodiac_active = False
            state.lit_count = 0
            state.clicked_slots.clear()
        res["lit_count"] = 0

    return res

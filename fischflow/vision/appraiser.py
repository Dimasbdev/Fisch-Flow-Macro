"""
Visual OCR detection and parsing for Fisch Auto Appraise (via RapidOCR + MSS).
Reads only screen pixels — never touches or reads game process memory.
"""

from __future__ import annotations

import difflib
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import mss
import numpy as np

from fischflow.core import config

# Official appraisable standard mutations & attributes in Fisch
APPRAISABLE_MUTATIONS = (
    "Any Mutation",
    "Abyssal",
    "Albino",
    "Amber",
    "Bioluminescent",
    "Boreal",
    "Coral",
    "Crimson",
    "Darkened",
    "Decayed",
    "Electric",
    "Entrenched",
    "Fallen",
    "Fossilized",
    "Frozen",
    "Glossy",
    "Greedy",
    "Gusty",
    "Hexed",
    "Honey",
    "Lunar",
    "Midas",
    "Mosaic",
    "Mourned",
    "Mythical",
    "Negative",
    "Petrified",
    "Poisoned",
    "Scorched",
    "Shrouded",
    "Silver",
    "Spirit",
    "Translucent",
    "Vined",
)

# Common rod/event/weather mutations excluded from standard appraisal
NON_APPRAISABLE_MUTATIONS = frozenset({
    "atlantean",
    "aurora",
    "crystalized",
    "nuclear",
    "sunken",
    "umbra",
    "astral",
    "celestial",
    "heavenly",
    "serene",
    "sinister",
    "ghastly",
    "jolly",
    "festive",
    "tentacle surge",
    "subspace",
    "blighted",
})

_CONCRETE_MUTATIONS = tuple(m for m in APPRAISABLE_MUTATIONS if m != "Any Mutation")
_MUTATION_LOWER_MAP = {m.lower(): m for m in _CONCRETE_MUTATIONS}

_DIALOG_NOISE_RE = re.compile(
    r"(nevermind|forget it|not happening|we got a deal|that'?ll run ya|done here|lemme get a look|same as normal|appraise|appraisal|who are you|price of this|how can i help|anything else|that'?ll cost|ready\?)",
    re.IGNORECASE,
)


@dataclass
class OcrLine:
    text: str
    score: float
    cx: int
    cy: int
    x0: int
    y0: int
    x1: int
    y1: int


@dataclass
class DialogState:
    kind: str = "NONE"  # INITIAL_PROMPT | CONFIRM_YES | REAPPRAISE | TYPING | NONE
    click_x: int = -1
    click_y: int = -1
    nevermind_x: int = -1
    nevermind_y: int = -1
    next_cost: Optional[int] = None
    currency: str = ""  # "" | "C$" | "S$"
    npc_name: str = ""
    raw_lines: list[str] = field(default_factory=list)


@dataclass
class AppraisalSnapshot:
    item_name: str = ""
    mutation: str = ""
    mutation_changed: bool = False
    mutation_removed: bool = False
    alpha: bool = False
    shiny: bool = False
    sparkling: bool = False
    size_tag: str = ""  # "", "Big", or "Giant"
    weight_kg: Optional[float] = None
    weight_delta_dir: str = ""  # "", "up", or "down"
    weight_delta_kg: Optional[float] = None
    spent_cost: Optional[int] = None
    currency: str = ""  # "" | "C$" | "S$"
    balance_coins: Optional[int] = None
    balance_scrips: Optional[int] = None
    toast_signature: str = ""
    toast_stack_count: int = 1
    raw_toast: list[str] = field(default_factory=list)
    raw_label: list[str] = field(default_factory=list)


@dataclass
class AppraisalTarget:
    mutations: list[str] = field(default_factory=list)
    require_alpha: bool = False
    require_shiny: bool = False
    require_sparkling: bool = False
    size_mode: str = "Any"  # "Any" | "Big or Giant" | "Giant Only"
    min_weight_kg: float = 0.0
    match_mode: str = "any"  # "any" | "all"


def parse_mutation_list(raw: str) -> list[str]:
    """Parse a comma-separated list of target mutations, preserving order."""
    if not raw:
        return []
    seen = set()
    out = []
    for part in str(raw).split(","):
        cleaned = " ".join(part.strip().split())
        if not cleaned:
            continue
        low = cleaned.lower()
        canonical = _MUTATION_LOWER_MAP.get(low, "Any Mutation" if low in ("any", "any mutation", "*") else cleaned)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            out.append(canonical)
    return out


def find_non_appraisable_targets(mutations: Iterable[str]) -> list[str]:
    """Return any user-entered target mutations known to be outside standard appraisal."""
    flagged = []
    for m in mutations:
        if m.strip().lower() in NON_APPRAISABLE_MUTATIONS:
            flagged.append(m)
    return flagged


def inspect_target_mutations(mutations: Iterable[str]) -> dict:
    """
    Classify entered mutation targets into `valid`, `non_appraisable`,
    `attribute_hint`, and `unknown` (with optional closest match suggestion).
    """
    valid: list[str] = []
    non_appraisable: list[str] = []
    attribute_hint: list[str] = []
    unknown: list[tuple[str, Optional[str]]] = []
    for raw in mutations:
        tok = (raw or "").strip()
        if not tok:
            continue
        low = tok.lower()
        if low in ("any", "any mutation", "*"):
            valid.append("Any Mutation")
        elif low in ("alpha", "shiny", "sparkling"):
            attribute_hint.append(tok.capitalize())
        elif low in _MUTATION_LOWER_MAP:
            valid.append(_MUTATION_LOWER_MAP[low])
        elif low in NON_APPRAISABLE_MUTATIONS:
            non_appraisable.append(tok)
        else:
            matches = difflib.get_close_matches(low, _MUTATION_LOWER_MAP.keys(), n=1, cutoff=0.60)
            suggestion = _MUTATION_LOWER_MAP[matches[0]] if matches else None
            unknown.append((tok, suggestion))
    return {
        "valid": valid,
        "non_appraisable": non_appraisable,
        "attribute_hint": attribute_hint,
        "unknown": unknown,
    }


def _norm_ocr_mut(text: str) -> str:
    return (text or "").lower().replace("rn", "m").replace("cl", "d")


_MUTATION_OCR_NORM_MAP = {_norm_ocr_mut(m): m for m in _CONCRETE_MUTATIONS}


def _canonicalize_mutation_token(raw_token: str) -> str:
    """Match an OCR-extracted mutation phrase against official appraisable mutations."""
    cleaned = re.sub(r"[^A-Za-z\s]", " ", raw_token or "")
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in _MUTATION_LOWER_MAP:
        return _MUTATION_LOWER_MAP[low]
    norm_low = _norm_ocr_mut(low)
    if norm_low in _MUTATION_OCR_NORM_MAP:
        return _MUTATION_OCR_NORM_MAP[norm_low]
    # Try individual words first so multi-word OCR snippets still resolve cleanly
    for word in low.split():
        if word in _MUTATION_LOWER_MAP:
            return _MUTATION_LOWER_MAP[word]
        norm_w = _norm_ocr_mut(word)
        if norm_w in _MUTATION_OCR_NORM_MAP:
            return _MUTATION_OCR_NORM_MAP[norm_w]
    # Fuzzy match for sufficiently long tokens (handles minor OCR character drops on toast)
    if len(low) >= 5:
        matches = difflib.get_close_matches(norm_low, _MUTATION_OCR_NORM_MAP.keys(), n=1, cutoff=0.78)
        if matches:
            return _MUTATION_OCR_NORM_MAP[matches[0]]
    if len(low) >= 4 and low not in ("removed", "lost", "cleared", "none", "changed", "appraised"):
        return cleaned
    return ""


def _scaled_roi(x_pct: float, y_pct: float, w_pct: float, h_pct: float) -> dict:
    wx = int(getattr(config, "WINDOW_X", 0))
    wy = int(getattr(config, "WINDOW_Y", 0))
    sw = max(320, int(getattr(config, "SCREEN_WIDTH", 1920)))
    sh = max(240, int(getattr(config, "SCREEN_HEIGHT", 1080)))
    return {
        "left": wx + int(round(sw * x_pct)),
        "top": wy + int(round(sh * y_pct)),
        "width": max(64, int(round(sw * w_pct))),
        "height": max(48, int(round(sh * h_pct))),
    }


def get_appraisal_rois() -> dict[str, dict]:
    """Return proportional capture ROIs for Appraisal dialog, toast, fish label, and coins."""
    return {
        "dialog": _scaled_roi(0.35, 0.34, 0.40, 0.32),
        "dialog_tight": _scaled_roi(0.38, 0.33, 0.32, 0.32),
        "toast": _scaled_roi(0.76, 0.62, 0.24, 0.32),
        "label": _scaled_roi(0.38, 0.48, 0.24, 0.24),
        "coins": _scaled_roi(0.80, 0.91, 0.20, 0.09),
        "prompt": _scaled_roi(0.42, 0.40, 0.24, 0.24),
    }


class RapidOcrBackend:
    """Lazy-loaded, thread-safe RapidOCR wrapper tuned for game UI ROIs."""

    def __init__(self, det_limit_side_len: int = 256):
        self.det_limit_side_len = int(det_limit_side_len)
        self._lock = threading.Lock()
        self._ocr = None

    def _ensure_engine(self):
        if self._ocr is not None:
            return self._ocr
        with self._lock:
            if self._ocr is not None:
                return self._ocr
            from rapidocr_onnxruntime import RapidOCR

            cpus = os.cpu_count() or 4
            self._ocr = RapidOCR(
                det_limit_side_len=self.det_limit_side_len,
                det_limit_type="max",
                intra_op_num_threads=min(4, max(1, cpus)),
            )
            return self._ocr

    def warmup(self) -> None:
        self._ensure_engine()

    def recognize(
        self,
        bgr_img: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        scale: float = 1.0,
    ) -> list[OcrLine]:
        if bgr_img is None or bgr_img.size == 0:
            return []
        engine = self._ensure_engine()
        with self._lock:
            res, _ = engine(bgr_img, use_cls=False)
        if not res:
            return []
        inv_s = 1.0 / max(0.1, float(scale))
        out: list[OcrLine] = []
        for item in res:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            box, text, score = item[0], item[1], item[2]
            txt = str(text or "").strip()
            if not txt:
                continue
            xs = [float(p[0]) * inv_s for p in box]
            ys = [float(p[1]) * inv_s for p in box]
            x0 = int(round(min(xs))) + offset_x
            y0 = int(round(min(ys))) + offset_y
            x1 = int(round(max(xs))) + offset_x
            y1 = int(round(max(ys))) + offset_y
            out.append(
                OcrLine(
                    text=txt,
                    score=float(score),
                    cx=(x0 + x1) // 2,
                    cy=(y0 + y1) // 2,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                )
            )
        return out


_SHADY_DIALOG_CUES = (
    "shady",
    "quiet now",
    "lemme get a look",
    "drag in",
    "holdin",
    "watcha got",
    "that'll run ya",
    "thatll run ya",
    "run ya",
    "we got a deal",
    "got a deal",
    "we done here",
    "not happening",
    "forget it",
)


def extract_currency_from_text(text: str) -> str:
    """Detect currency (`S$` for Shady Scrips or `C$` for Coins) from OCR text."""
    txt = text or ""
    if re.search(r"(?:^|[\s\d\[])(?:s\$|ss(?![a-z]))", txt, flags=re.IGNORECASE):
        return "S$"
    if re.search(r"(?:^|[\s\d\[])(?:c\$|cs(?![a-z]))", txt, flags=re.IGNORECASE):
        return "C$"
    return ""


def _extract_cost_and_currency(text: str) -> tuple[Optional[int], str]:
    """Extract numeric appraisal cost and currency (`C$` or `S$`) from dialog/toast text."""
    txt = text or ""
    m = re.search(
        r"(\d[\d,]*)\s*(?:([sS])\$|([sS]){2}(?![a-zA-Z])|([cC])\$|([cC])[sS](?![a-zA-Z]))",
        txt,
    )
    if m:
        try:
            amt = int(m.group(1).replace(",", ""))
        except ValueError:
            amt = None
        cur = "S$" if (m.group(2) or m.group(3)) else "C$"
        return amt, cur

    # Bracketed re-appraise fallback when `$` was dropped (e.g. `[349 c]`, `[1 s]`, `[349]`)
    m_brk = re.search(r"\[[^\]]*?(\d[\d,]*)\s*([cCsS])?\$?\s*\]?", txt)
    if m_brk:
        try:
            amt = int(m_brk.group(1).replace(",", ""))
        except ValueError:
            amt = None
        ch = (m_brk.group(2) or "").lower()
        cur = "S$" if ch == "s" else ("C$" if ch == "c" else extract_currency_from_text(txt))
        return amt, cur

    # Plain C fallback without `$`
    m_c = re.search(r"(\d[\d,]*)\s*[cC]\$?", txt)
    if m_c:
        try:
            return int(m_c.group(1).replace(",", "")), "C$"
        except ValueError:
            pass
    return None, extract_currency_from_text(txt)


def _extract_bracket_cost(text: str) -> Optional[int]:
    cost, _ = _extract_cost_and_currency(text)
    return cost


def parse_dialog_lines(lines: Iterable[OcrLine], scale_y: float = 1.0) -> DialogState:
    """Classify the active Appraiser NPC dialog state and clickable option coordinate."""
    line_list = list(lines)
    if not line_list:
        return DialogState()

    raw_texts = [ln.text for ln in line_list]
    npc_name = ""
    for ln in line_list:
        if "appraiser" in ln.text.lower():
            npc_name = ln.text.strip()
            break

    # Normalize each line for robust matching despite minor OCR punctuation variance
    norm_lines = [(ln, re.sub(r"\s+", " ", ln.text.lower()).strip()) for ln in line_list]
    joined = " ".join(t for _, t in norm_lines)
    inferred_currency = "S$" if any(cue in joined for cue in _SHADY_DIALOG_CUES) else ""

    # Locate the NPC prompt line so we only click option lines rendered *below* it
    # (prevents clicking the faded player speech echo above the prompt).
    header_y = -1
    for ln, low in norm_lines:
        if (
            "anything else" in low
            or "we done here" in low
            or "how can i help" in low
            or "ready?" in low
            or "that'll cost" in low
            or "will cost" in low
            or "we got a deal" in low
            or "got a deal" in low
            or "that'll run ya" in low
            or "thatll run ya" in low
            or "run ya" in low
            or "lemme get a look" in low
            or "quiet now" in low
            or "drag in" in low
            or "holdin" in low
            or "watcha got" in low
        ):
            header_y = max(header_y, ln.cy)

    def _below_prompt(ln: OcrLine) -> bool:
        if header_y >= 0:
            return ln.cy > header_y + 8
        return ln.cy >= int(round(config.WINDOW_Y + config.SCREEN_HEIGHT * 0.47))

    nm_x, nm_y = -1, -1
    for ln, low in norm_lines:
        if ("nevermind" in low or "forget it" in low) and _below_prompt(ln):
            nm_x, nm_y = ln.cx, ln.cy

    # 1. Re-appraise option ("Can you appraise it again? [349 C$]" / "[1 S$]")
    #    Collect all matches below prompt and ignore faded player speech echo above the options
    #    (in Shady Appraiser the echo sits around ~0.43*H below the ~0.36*H NPC header).
    #    Note: the mouse cursor hovers directly over option 1 between rolls and can occlude
    #    letters in "it" (e.g. "appraise jt again") or "appraise", so allow OCR-tolerant matching.
    re_candidates: list[tuple[int, int, OcrLine]] = []
    for ln, low in norm_lines:
        if not _below_prompt(ln):
            continue
        is_reappraise_line = (
            "appraise it again" in low
            or "appraise again" in low
            or bool(re.search(r"apprais\w*\s+\S{0,6}\s*again", low))
            or ("it again" in low and "[" in low)
            or ("again" in low and "[" in low and ("can you" in low or bool(re.search(r"\d[\d,]*\s*[cs]\$?", low))))
            or bool(re.search(r"^\s*1\.\s*\[.*\[\s*\d[\d,]*\s*[cs]\$?", low))
        )
        if is_reappraise_line:
            is_numbered = int(bool(re.match(r"^\s*\[?\s*1\s*[\.\[\"]", low)))
            re_candidates.append((is_numbered, ln.cy, ln))

    if re_candidates:
        # Prefer explicit option marker ("1. [...]") and lowest Y (below any faded player echo)
        re_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_is_numbered, _, chosen_re = re_candidates[0]
        echo_ceiling = int(round(config.WINDOW_Y + config.SCREEN_HEIGHT * 0.465))
        high_header = header_y >= 0 and header_y <= int(round(config.WINDOW_Y + config.SCREEN_HEIGHT * 0.40))
        too_far_above_nm = nm_y >= 0 and (nm_y - chosen_re.cy) >= int(round(90 * scale_y))
        is_isolated_echo = (
            len(re_candidates) == 1
            and not chosen_is_numbered
            and (too_far_above_nm or (high_header and chosen_re.cy <= echo_ceiling))
        )
        if not is_isolated_echo:
            cost, cur = _extract_cost_and_currency(chosen_re.text)
            return DialogState(
                kind="REAPPRAISE",
                click_x=chosen_re.cx,
                click_y=chosen_re.cy,
                nevermind_x=nm_x,
                nevermind_y=nm_y,
                next_cost=cost,
                currency=cur or inferred_currency,
                npc_name=npc_name,
                raw_lines=raw_texts,
            )

    # 2. Confirmation prompt
    #    - Standard/Drowned: "Sure! That'll cost X C$. Ready?" -> "1. Yes!" / "2. No"
    #    - Shady Appraiser:  "Sure, sure. That'll run ya X S$. We got a deal?" -> "1. Deal." / "2. Not happening."
    confirm_cost = None
    confirm_cur = ""
    has_confirm_header = False
    for ln, low in norm_lines:
        if (
            "ready?" in low
            or "that'll cost" in low
            or "thatll cost" in low
            or "will cost" in low
            or "we got a deal" in low
            or "got a deal" in low
            or "that'll run ya" in low
            or "thatll run ya" in low
            or "run ya" in low
        ):
            has_confirm_header = True
            c_amt, c_cur = _extract_cost_and_currency(ln.text)
            if c_amt is not None and confirm_cost is None:
                confirm_cost = c_amt
            if c_cur and not confirm_cur:
                confirm_cur = c_cur

    yes_line = None
    no_line = None
    for ln, low in norm_lines:
        if not _below_prompt(ln):
            continue
        is_yes = (
            re.search(r'(?:^|\b)1?\.?\s*[\[\"\']?\s*(?:yes|ves|wes)!?\s*[\"\'\]]?', low)
            or re.search(r'(?:yes|ves|wes)!["\'\]]*$', low)
        ) and "appraise" not in low
        is_deal = (
            (
                re.search(r'(?:^|\b)1?\.?\s*[\[\"\']?\s*deal\.?!?\s*[\"\'\]]*$', low)
                or re.search(r'^\s*1\.\s*.*deal', low)
            )
            and "not" not in low
            and "got a deal" not in low
            and ("[" in ln.text or '"' in ln.text or "'" in ln.text or bool(re.match(r"^\s*1[\.\[]", low)))
        )
        if is_deal or (is_yes and (has_confirm_header or "[" in ln.text)):
            yes_line = ln
        if (
            "not happening" in low
            or (
                re.search(r'(?:(?:^|\b)2\s*[-.\[]\s*[\[("\']*\s*n|^\s*\[?\s*"?no"?\s*\]?$)', low)
                and "not" not in low
                and "no," not in low
            )
        ):
            no_line = ln

    resolved_cur = confirm_cur or inferred_currency
    if yes_line is not None:
        return DialogState(
            kind="CONFIRM_YES",
            click_x=yes_line.cx,
            click_y=yes_line.cy,
            next_cost=confirm_cost,
            currency=resolved_cur,
            npc_name=npc_name,
            raw_lines=raw_texts,
        )
    if has_confirm_header and no_line is not None:
        # Scale-invariant vertical placement: option 1 sits ~34% of the gap above option 2 toward the prompt header.
        if header_y >= 0 and (no_line.cy - header_y) >= 18:
            click_y = no_line.cy - max(10, int(round(0.34 * (no_line.cy - header_y))))
        else:
            click_y = no_line.cy - max(14, int(round(22 * scale_y)))
        return DialogState(
            kind="CONFIRM_YES",
            click_x=no_line.cx,
            click_y=click_y,
            next_cost=confirm_cost,
            currency=resolved_cur,
            npc_name=npc_name,
            raw_lines=raw_texts,
        )

    # 3. Initial Appraiser prompt ("1. ["Can you appraise this fish?"]", Shady's "...fish..?"]", or Treasure Appraiser's "I'd like to appraise this!")
    if not has_confirm_header:
        for ln, low in norm_lines:
            if not _below_prompt(ln):
                continue
            if (
                "appraise this fish" in low
                or "appraise this" in low
                or ("you appraise" in low and "again" not in low)
                or "ise this fish" in low
                or ("fish..?" in low and "price" not in low)
            ):
                return DialogState(
                    kind="INITIAL_PROMPT",
                    click_x=ln.cx,
                    click_y=ln.cy,
                    currency=inferred_currency,
                    npc_name=npc_name,
                    raw_lines=raw_texts,
                )

    # 4. Greeting / NPC typing before options animate in
    if (
        npc_name
        or "how can i help" in joined
        or "anything else" in joined
        or "we done here" in joined
        or "sure!" in joined
        or "can you appraise" in joined
        or "quiet now" in joined
        or "lemme get a look" in joined
        or "drag in" in joined
        or "holdin" in joined
        or "watcha got" in joined
        or "that'll run ya" in joined
        or "thatll run ya" in joined
        or "we got a deal" in joined
    ):
        return DialogState(
            kind="TYPING",
            currency=inferred_currency,
            npc_name=npc_name,
            raw_lines=raw_texts,
        )

    return DialogState(currency=inferred_currency, npc_name=npc_name, raw_lines=raw_texts)


def parse_toast_lines(lines: Iterable[OcrLine]) -> dict:
    """Extract appraisal outcome fields from the bottom-right notification toast."""
    line_list = list(lines)
    out = {
        "item_name": "",
        "mutation": "",
        "mutation_changed": False,
        "mutation_removed": False,
        "alpha": False,
        "shiny": False,
        "sparkling": False,
        "size_tag": "",
        "weight_delta_dir": "",
        "weight_delta_kg": None,
        "spent_cost": None,
        "currency": "",
        "stack_count": 1,
        "raw": [ln.text for ln in line_list],
        "signature": "",
    }
    sig_parts = []
    for ln in line_list:
        txt = ln.text.strip()
        low = txt.lower()
        # Ignore unrelated UI icons at bottom corner (weather/season icons misread as `M(P` etc.)
        if len(txt) <= 4 and not any(ch.isdigit() for ch in txt):
            continue

        if low.startswith("appraised ") or "appraised " in low and "weight" not in low:
            sig_parts.append(txt)
            item_part = re.sub(r"^.*?appraised\s+", "", txt, flags=re.IGNORECASE).strip()
            m_stack = re.search(r"\((\d+)\)\s*$", item_part)
            if m_stack:
                try:
                    out["stack_count"] = max(out["stack_count"], int(m_stack.group(1)))
                except ValueError:
                    pass
                item_part = item_part[: m_stack.start()].strip()
            out["item_name"] = item_part
            _extract_inline_tags(item_part, out)
            continue

        if "weight" in low and ("appraised" in low or "depressed" in low or "kg" in low):
            sig_parts.append(txt)
            if "depressed" in low or "↓" in txt:
                out["weight_delta_dir"] = "down"
            elif "appraised" in low or "↑" in txt:
                out["weight_delta_dir"] = "up"
            m_kg = re.search(r"(\d+(?:\s*\.\s*\d+)?)\s*(?:[lLiI1|]?[kK])?[gG]\b", txt)
            if m_kg:
                try:
                    out["weight_delta_kg"] = float(re.sub(r"\s+", "", m_kg.group(1)))
                except ValueError:
                    pass
            continue

        if "mutation" in low:
            sig_parts.append(txt)
            out["mutation_changed"] = True
            if any(k in low for k in ("removed", "lost", "cleared", "gone")) or re.search(r"mutation\s*rem", low):
                out["mutation_removed"] = True
                out["mutation"] = ""
                continue
            # e.g. "Mutation Changed ↑ Darkened" or "Mutation Appraised Darkened"
            m_mut = re.search(
                r"mutation(?:\s+(?:changed|appraised|gained|added))?\s*[↑↓\|/\-]*\s*(.+)$",
                txt,
                flags=re.IGNORECASE,
            )
            if m_mut:
                cand = _canonicalize_mutation_token(m_mut.group(1))
                if cand:
                    out["mutation"] = cand
            continue

        m_cost = re.search(
            r"-\s*(\d[\d,]*)\s*(?:([sS])\$|([sS]){2}(?![a-zA-Z])|([cC])\$?|([cC])[sS](?![a-zA-Z]))",
            txt,
        )
        if m_cost:
            sig_parts.append(txt)
            try:
                out["spent_cost"] = int(m_cost.group(1).replace(",", ""))
                out["currency"] = "S$" if (m_cost.group(2) or m_cost.group(3)) else "C$"
            except ValueError:
                pass
            continue

        # Also handle toast containing Alpha/Shiny/Sparkling announcement line if formatted separately
        if "alpha" in low or "shiny" in low or "sparkling" in low:
            sig_parts.append(txt)
            _extract_inline_tags(txt, out)

    out["signature"] = "|".join(sig_parts)
    return out


def _extract_inline_tags(text: str, target_dict: dict) -> None:
    low = (text or "").lower()
    if re.search(r"\balpha\b", low):
        target_dict["alpha"] = True
    if re.search(r"\bshiny\b", low):
        target_dict["shiny"] = True
    if re.search(r"\bsparkling\b", low):
        target_dict["sparkling"] = True
    if re.search(r"\bgiant\b", low):
        target_dict["size_tag"] = "Giant"
    elif re.search(r"\bbig\b", low) and not target_dict.get("size_tag"):
        target_dict["size_tag"] = "Big"
    # Check if an inline concrete mutation word appears in item text
    for m_low, m_name in _MUTATION_LOWER_MAP.items():
        if re.search(rf"\b{re.escape(m_low)}\b", low) and not target_dict.get("mutation"):
            target_dict["mutation"] = m_name


def parse_label_lines(lines: Iterable[OcrLine]) -> dict:
    """Extract current fish attributes (weight, size, alpha/shiny/sparkling, mutation) from 3D overhead label."""
    out = {
        "weight_kg": None,
        "mutation": "",
        "alpha": False,
        "shiny": False,
        "sparkling": False,
        "size_tag": "",
        "raw": [],
    }
    for ln in lines:
        txt = ln.text.strip()
        out["raw"].append(txt)
        low = txt.lower()

        # Check weight (`2.3Kg`, `1.3kg`)
        m_w = re.search(r"(\d+(?:\.\d+)?)\s*[kK][gG]\b", txt)
        if m_w:
            try:
                out["weight_kg"] = float(m_w.group(1))
            except ValueError:
                pass
            continue

        # Handle partial bleed from option 3 (`3BigNevermind."]`, `Da3. ["Nevermind."]`) before noise skip
        if "nevermind" in low:
            if re.search(r"\bgiant", low) or "giantnevermind" in low:
                out["size_tag"] = "Giant"
            elif re.search(r"\bbig", low) or "bignevermind" in low:
                if not out["size_tag"]:
                    out["size_tag"] = "Big"
            continue

        if _DIALOG_NOISE_RE.search(txt):
            continue

        if re.search(r"\balpha\b", low):
            out["alpha"] = True
        if re.search(r"\bshiny\b", low):
            out["shiny"] = True
        if re.search(r"\bsparkling\b", low):
            out["sparkling"] = True
        if re.search(r"\bgiant\b", low):
            out["size_tag"] = "Giant"
        elif re.search(r"\bbig\b", low) and not out["size_tag"]:
            out["size_tag"] = "Big"

        # Exact whole-word mutation match only on 3D label (no fuzzy guessing over noisy snow/NPC backgrounds)
        cleaned = re.sub(r"[^A-Za-z\s]", " ", txt).strip()
        for word in cleaned.split():
            w_low = word.lower()
            if w_low in _MUTATION_LOWER_MAP:
                out["mutation"] = _MUTATION_LOWER_MAP[w_low]
                break

    return out


def parse_coins_lines(lines: Iterable[OcrLine], currency: str = "C$") -> Optional[int]:
    """Parse current C$ or S$ balance from bottom-right HUD."""
    cur = (currency or "C$").upper()
    pattern = (
        r"(\d[\d,]*)\s*(?:[sS]\$|[sS]{2}(?![a-zA-Z]))"
        if cur == "S$"
        else r"(\d[\d,]{2,})\s*(?:[cC]\$?|[cC][sS](?![a-zA-Z]))"
    )
    best = None
    for ln in lines:
        txt = ln.text.strip()
        if txt.lstrip().startswith("-"):
            continue
        m = re.search(pattern, txt)
        if m:
            try:
                val = int(m.group(1).replace(",", ""))
                if best is None or val > best:
                    best = val
            except ValueError:
                pass
    return best


def evaluate_appraisal_target(
    snapshot: AppraisalSnapshot,
    target: AppraisalTarget,
    previous_mutation: str = "",
) -> tuple[bool, list[str]]:
    """
    Evaluate whether an `AppraisalSnapshot` satisfies `target`.
    Returns `(matched, reasons)`.
    """
    checks: list[tuple[bool, str]] = []

    if target.mutations:
        want_any = any(m.strip().lower() in ("any", "any mutation", "*") for m in target.mutations)
        if want_any:
            mut_hit = bool(snapshot.mutation)
            checks.append((mut_hit, f"Mutation: {snapshot.mutation}" if mut_hit else "Mutation"))
        else:
            want_set = {m.strip().lower() for m in target.mutations if m.strip()}
            cur_mut = (snapshot.mutation or "").strip().lower()
            hit = bool(cur_mut) and (
                cur_mut in want_set
                or (len(cur_mut) >= 4 and any(w in cur_mut or cur_mut in w for w in want_set if len(w) >= 4))
            )
            checks.append((hit, f"Mutation: {snapshot.mutation}" if hit else "Mutation"))

    if target.require_alpha:
        checks.append((bool(snapshot.alpha), "Alpha"))

    if target.require_shiny:
        checks.append((bool(snapshot.shiny), "Shiny"))

    if target.require_sparkling:
        checks.append((bool(snapshot.sparkling), "Sparkling"))

    size_mode = (target.size_mode or "Any").strip()
    if size_mode == "Giant Only":
        checks.append((snapshot.size_tag == "Giant", "Giant"))
    elif size_mode == "Big or Giant":
        checks.append((snapshot.size_tag in ("Big", "Giant"), f"Size: {snapshot.size_tag}"))

    if float(target.min_weight_kg or 0.0) > 0.0:
        w = snapshot.weight_kg
        w_ok = w is not None and w >= float(target.min_weight_kg)
        checks.append((w_ok, f"Weight: {w:.2f}kg" if w is not None else "Weight"))

    if not checks:
        return False, []

    if (target.match_mode or "any").lower() == "all":
        ok = all(hit for hit, _ in checks)
        reasons = [lbl for hit, lbl in checks if hit] if ok else []
        return ok, reasons

    reasons = [lbl for hit, lbl in checks if hit]
    return bool(reasons), reasons


class AppraisalVision:
    """High-level screen-capture + RapidOCR reader for Fisch Appraisal."""

    def __init__(self, ocr_backend=None, dialog_hires_ocr=None, sct_factory=None):
        self._ocr = ocr_backend or RapidOcrBackend(det_limit_side_len=384)
        self._dialog_hires_ocr = dialog_hires_ocr or (
            ocr_backend if ocr_backend is not None else RapidOcrBackend(det_limit_side_len=960)
        )
        self._sct_factory = sct_factory
        self._sct_local = threading.local()

    @property
    def sct(self):
        inst = getattr(self._sct_local, "sct", None)
        if inst is None:
            factory = self._sct_factory or getattr(mss, "MSS", mss.mss)
            inst = factory()
            self._sct_local.sct = inst
        return inst

    def warmup(self) -> None:
        self._ocr.warmup()
        if self._dialog_hires_ocr is not self._ocr:
            self._dialog_hires_ocr.warmup()

    def _grab_roi(self, roi: dict) -> Optional[np.ndarray]:
        try:
            raw = self.sct.grab(roi)
            frame = np.array(raw)
            if frame.ndim == 3 and frame.shape[2] >= 3:
                return frame[:, :, :3]
            return None
        except Exception:
            return None

    def read_region(self, name: str, rois: Optional[dict[str, dict]] = None) -> list[OcrLine]:
        roi_map = rois or get_appraisal_rois()
        roi = roi_map.get(name)
        if not roi:
            return []
        frame = self._grab_roi(roi)
        if frame is None:
            return []
        return self._ocr.recognize(frame, offset_x=roi["left"], offset_y=roi["top"])

    def read_dialog(self) -> DialogState:
        rois = get_appraisal_rois()
        lines = self.read_region("dialog", rois=rois)
        scale_y = max(0.5, float(getattr(config, "SCREEN_HEIGHT", 1080)) / 1080.0)
        state = parse_dialog_lines(lines, scale_y=scale_y)
        # If dialog is visible (TYPING) without detected option lines (e.g., zoomed-out camera
        # making BillboardGui text ~10-12px tall), upscale the tighter dialog box 2x and retry.
        if state.kind == "TYPING" or (
            state.kind == "NONE"
            and any(
                k in ln.text.lower()
                for ln in lines
                for k in ("appraise", "fish", "deal", "happening", "forget it", "nevermind", "price of this")
            )
        ):
            tight = rois.get("dialog_tight")
            frame = self._grab_roi(tight) if tight else None
            if frame is not None:
                import cv2
                up = cv2.resize(frame, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                hi_lines = self._dialog_hires_ocr.recognize(
                    up, offset_x=tight["left"], offset_y=tight["top"], scale=2.0
                )
                hi_state = parse_dialog_lines(hi_lines, scale_y=scale_y)
                if hi_state.kind in ("INITIAL_PROMPT", "CONFIRM_YES", "REAPPRAISE"):
                    return hi_state
                if state.kind == "NONE" and hi_state.kind == "TYPING":
                    return hi_state
        return state

    def read_toast_quick(self) -> dict:
        """Fast single-ROI read of the bottom-right toast for pre-click anti-overwrite checks."""
        rois = get_appraisal_rois()
        return parse_toast_lines(self.read_region("toast", rois=rois))

    def read_outcome(self, include_coins: bool = False) -> AppraisalSnapshot:
        rois = get_appraisal_rois()
        toast_lines = self.read_region("toast", rois=rois)
        label_lines = self.read_region("label", rois=rois)

        toast = parse_toast_lines(toast_lines)
        label = parse_label_lines(label_lines)
        coins = None
        scrips = None
        if include_coins:
            coin_lines = self.read_region("coins", rois=rois)
            coins = parse_coins_lines(coin_lines, currency="C$")
            scrips = parse_coins_lines(coin_lines, currency="S$")

        # Merge toast & 3D label carefully:
        # Toast reports `Mutation Changed ↑ X` and `Mutation Removed` reliably even when dialog 3
        # overwrites 3D label, while 3D label reports `Big` / `Giant` / `Alpha` / `Shiny` / `Sparkling` / `weight_kg`.
        if toast["mutation_removed"]:
            mutation = ""
        else:
            mutation = toast["mutation"] or label["mutation"]
        alpha = bool(toast["alpha"] or label["alpha"])
        shiny = bool(toast["shiny"] or label["shiny"])
        sparkling = bool(toast["sparkling"] or label["sparkling"])
        size_tag = label["size_tag"] or toast["size_tag"]

        return AppraisalSnapshot(
            item_name=toast["item_name"],
            mutation=mutation,
            mutation_changed=bool(toast["mutation_changed"]),
            mutation_removed=bool(toast["mutation_removed"]),
            alpha=alpha,
            shiny=shiny,
            sparkling=sparkling,
            size_tag=size_tag,
            weight_kg=label["weight_kg"],
            weight_delta_dir=toast["weight_delta_dir"],
            weight_delta_kg=toast["weight_delta_kg"],
            spent_cost=toast["spent_cost"],
            currency=toast.get("currency", ""),
            balance_coins=coins,
            balance_scrips=scrips,
            toast_signature=toast["signature"],
            toast_stack_count=int(toast.get("stack_count", 1) or 1),
            raw_toast=toast["raw"],
            raw_label=label["raw"],
        )

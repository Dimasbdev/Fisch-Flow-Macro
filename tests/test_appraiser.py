import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fischflow.app import settings as settings_manager
from fischflow.app.appraiser import AutoAppraiseEngine
from fischflow.core import config
from fischflow.ui.main_window import MainWindow
from PyQt5.QtWidgets import QApplication
from fischflow.vision.appraiser import (
    APPRAISABLE_MUTATIONS,
    AppraisalSnapshot,
    AppraisalTarget,
    DialogState,
    OcrLine,
    evaluate_appraisal_target,
    find_non_appraisable_targets,
    inspect_target_mutations,
    parse_coins_lines,
    parse_dialog_lines,
    parse_label_lines,
    parse_mutation_list,
    parse_toast_lines,
)


def _ln(text: str, cx: int = 1000, cy: int = 530, score: float = 0.98) -> OcrLine:
    return OcrLine(
        text=text,
        score=score,
        cx=cx,
        cy=cy,
        x0=cx - 40,
        y0=cy - 10,
        x1=cx + 40,
        y1=cy + 10,
    )


class AppraiserParsingTests(unittest.TestCase):
    def setUp(self):
        self._orig_res = (config.WINDOW_X, config.WINDOW_Y, config.SCREEN_WIDTH, config.SCREEN_HEIGHT)
        config.WINDOW_X, config.WINDOW_Y, config.SCREEN_WIDTH, config.SCREEN_HEIGHT = (0, 0, 1920, 1080)

    def tearDown(self):
        config.WINDOW_X, config.WINDOW_Y, config.SCREEN_WIDTH, config.SCREEN_HEIGHT = self._orig_res

    def test_parse_initial_prompt(self):
        lines = [
            _ln("Drowned Appraiser", 1107, 401),
            _ln("Aight mate! How can I help ya?", 1116, 494),
            _ln('[Can you appraise this fish?"]', 1098, 523),
            _ln('2. ["Can you tell me the price of this?"]', 1125, 550),
        ]
        dlg = parse_dialog_lines(lines)
        self.assertEqual(dlg.kind, "INITIAL_PROMPT")
        self.assertEqual((dlg.click_x, dlg.click_y), (1098, 523))

    def test_parse_confirm_yes_direct_and_particle_fallback(self):
        lines_direct = [
            _ln("appraise this fish?", 998, 451),
            _ln("Sure! That'll cost 411 C$. Ready?", 1115, 495),
            _ln('1. ["Yes!"]', 965, 549),
            _ln('2. ["No"]', 979, 578),
        ]
        dlg = parse_dialog_lines(lines_direct)
        self.assertEqual(dlg.kind, "CONFIRM_YES")
        self.assertEqual((dlg.click_x, dlg.click_y), (965, 549))

        lines_occluded = [
            _ln("appraise this fish?", 998, 451),
            _ln("Sure! That'll cost 411 C$. Ready?", 1115, 495),
            _ln('2-["No"', 979, 578),
        ]
        dlg2 = parse_dialog_lines(lines_occluded, scale_y=1.0)
        self.assertEqual(dlg2.kind, "CONFIRM_YES")
        self.assertEqual((dlg2.click_x, dlg2.click_y), (979, 550))

        # Zoomed-out camera view (compressed vertical spacing & OCR quirks like `stAVes!"]`, `2["N`)
        lines_zoomed_out = [
            _ln("Drowned Appraiser", 1021, 487),
            _ln("SurelThat'll cost 250 CS.Ready?", 1022, 521),
            _ln('stAVes!"]', 983, 543),
            _ln('2["N', 964, 555),
        ]
        dlg3 = parse_dialog_lines(lines_zoomed_out, scale_y=1.0)
        self.assertEqual(dlg3.kind, "CONFIRM_YES")
        self.assertEqual((dlg3.click_x, dlg3.click_y), (983, 543))

        lines_zoomed_no_only = [
            _ln("SurelThat'll cost 250 CS.Ready?", 1022, 521),
            _ln('2["N', 964, 555),
        ]
        dlg4 = parse_dialog_lines(lines_zoomed_no_only, scale_y=1.0)
        self.assertEqual(dlg4.kind, "CONFIRM_YES")
        self.assertEqual(dlg4.click_x, 964)
        self.assertAlmostEqual(dlg4.click_y, 543, delta=2)

    def test_parse_reappraise_ignores_echoed_speech_above_prompt(self):
        lines_typing = [
            _ln("Can you appraise it again?[286 C$]", 990, 452),
            _ln("Is there anything else I can help you with?", 1118, 495),
        ]
        dlg_typing = parse_dialog_lines(lines_typing)
        self.assertEqual(dlg_typing.kind, "TYPING")

        lines_ready = [
            _ln("Can you appraise it again?[286 C$]", 990, 452),
            _ln("Is there anything else I can help you with?", 1118, 495),
            _ln('1fCan you appraise it again? [349 c$]"]', 1139, 536),
            _ln('2.["Isn\'t this just the same as normal Appraisal?"]', 1178, 563),
            _ln('3. ["Nevermind."]', 1034, 592),
        ]
        dlg_ready = parse_dialog_lines(lines_ready)
        self.assertEqual(dlg_ready.kind, "REAPPRAISE")
        self.assertEqual((dlg_ready.click_x, dlg_ready.click_y), (1139, 536))
        self.assertEqual((dlg_ready.nevermind_x, dlg_ready.nevermind_y), (1034, 592))
        self.assertEqual(dlg_ready.next_cost, 349)

    def test_parse_toast_and_label(self):
        toast = parse_toast_lines([
            _ln("Appraised Moonstone", 1819, 759),
            _ln("Weight Depressed 0.3lkg", 1818, 783),
            _ln("Mutation Changed ↑ Darkened", 1802, 803),
            _ln("-286 C$", 1861, 916),
            _ln("M(P", 1846, 965),
        ])
        self.assertEqual(toast["item_name"], "Moonstone")
        self.assertEqual(toast["weight_delta_dir"], "down")
        self.assertAlmostEqual(toast["weight_delta_kg"], 0.3)
        self.assertTrue(toast["mutation_changed"])
        self.assertEqual(toast["mutation"], "Darkened")
        self.assertEqual(toast["spent_cost"], 286)

        label = parse_label_lines([
            _ln('3BigNevermind."]', 988, 592),
            _ln("Shiny", 962, 565),
            _ln("Moonstone", 959, 621),
            _ln("1.3Kg", 962, 649),
        ])
        self.assertEqual(label["size_tag"], "Big")
        self.assertTrue(label["shiny"])
        self.assertAlmostEqual(label["weight_kg"], 1.3)

    def test_parse_toast_mutation_removed_and_strict_matching(self):
        removed = parse_toast_lines([
            _ln("Appraised Sparkling Alpha Opal"),
            _ln("Mutation Removed"),
            _ln("-536 C$"),
        ])
        self.assertTrue(removed["mutation_removed"])
        self.assertEqual(removed["mutation"], "")
        self.assertTrue(removed["alpha"])
        self.assertFalse(removed["shiny"])
        self.assertTrue(removed["sparkling"])

        # Partial 3D label words must never fuzzy-match Albino
        noisy_label = parse_label_lines([_ln("Alpin"), _ln("Sparkling Alpha"), _ln("3.2Kg")])
        self.assertEqual(noisy_label["mutation"], "")
        self.assertTrue(noisy_label["alpha"])
        self.assertTrue(noisy_label["sparkling"])

        # Short snapshot token must not substring-match longer targets like Albino
        hit_short, _ = evaluate_appraisal_target(
            AppraisalSnapshot(mutation="no"),
            AppraisalTarget(mutations=["Albino"], match_mode="any"),
        )
        self.assertFalse(hit_short)

        # Stacked toast suffix `(2)` should be parsed into stack_count without polluting item_name
        stacked = parse_toast_lines([
            _ln("Appraised Sparkling Alpha Opal (2)"),
            _ln("Weight Appraised ↑ 1.1kg"),
            _ln("Mutation Changed ↑ Albino"),
            _ln("-261C$"),
        ])
        self.assertEqual(stacked["stack_count"], 2)
        self.assertEqual(stacked["item_name"], "Sparkling Alpha Opal")
        self.assertEqual(stacked["mutation"], "Albino")

        # RapidOCR decimal space (`1. 4kg`) must parse as 1.4 instead of 4.0
        spaced_weight = parse_toast_lines([
            _ln("Appraised Shiny Sparkling Alpha Opal"),
            _ln("Weight Appraised ↑ 1. 4kg"),
            _ln("Mutation Changed ↑ Albino"),
            _ln("-563 C$"),
        ])
        self.assertAlmostEqual(spaced_weight["weight_delta_kg"], 1.4)

    def test_parse_coins_and_mutation_helpers(self):
        coins = parse_coins_lines([
            _ln("-286 C$", 1860, 916),
            _ln("583,873,466 C$", 1810, 975),
        ])
        self.assertEqual(coins, 583873466)
        self.assertEqual(parse_coins_lines([_ln("310,910,907 Cs"), _ln("2,357sS")], currency="S$"), 2357)
        self.assertEqual(parse_coins_lines([_ln("310,910,907 Cs"), _ln("2,356 S$")], currency="C$"), 310910907)
        self.assertEqual(parse_mutation_list("abyssal, mythical, Abyssal, custom"), ["Abyssal", "Mythical", "custom"])
        self.assertEqual(find_non_appraisable_targets(["Mythical", "Aurora", "Nuclear"]), ["Aurora", "Nuclear"])

    def test_parse_shady_appraiser_dialogs_and_toast(self):
        # 1. Initial prompt with Shady greeting & 4 options
        init_lines = [
            _ln("Quiet now. Lemme get a look.", 1008, 389),
            _ln('1. ["Can you appraise this fish..?"]', 1102, 520),
            _ln('2. ["Can you tell me the price of this?"]', 1118, 548),
            _ln('3. ["Who are you?"]', 1026, 576),
            _ln('4. ["Nevermind."]', 978, 605),
        ]
        dlg_init = parse_dialog_lines(init_lines)
        self.assertEqual(dlg_init.kind, "INITIAL_PROMPT")
        self.assertEqual((dlg_init.click_x, dlg_init.click_y), (1102, 520))
        self.assertEqual(dlg_init.currency, "S$")

        # 2. Confirmation prompt ("That'll run ya 1 S$. We got a deal?" -> "1. Deal." / "2. Not happening.")
        confirm_lines = [
            _ln("Sure, sure. That'll run ya 1 S$. We got a deal?", 1007, 389),
            _ln('1. ["Deal."]', 987, 548),
            _ln('2. ["Not happening."]', 1035, 576),
        ]
        dlg_confirm = parse_dialog_lines(confirm_lines)
        self.assertEqual(dlg_confirm.kind, "CONFIRM_YES")
        self.assertEqual((dlg_confirm.click_x, dlg_confirm.click_y), (987, 548))
        self.assertEqual(dlg_confirm.next_cost, 1)
        self.assertEqual(dlg_confirm.currency, "S$")

        # 3. Player echo ("Deal." at y=455 without brackets/1.) must NOT trigger CONFIRM_YES
        echo_lines = [
            _ln("Sure, sure. That'll run ya 1 S$. We got a deal?", 1007, 389),
            _ln("Deal.", 956, 455),
        ]
        dlg_echo = parse_dialog_lines(echo_lines)
        self.assertEqual(dlg_echo.kind, "TYPING")
        self.assertEqual(dlg_echo.currency, "S$")

        # 4. Occluded "1. [Deal.]" falls back cleanly above "2. [Not happening.]"
        occluded_confirm = [
            _ln("Sure, sure. That'll run ya 12 S$. We got a deal?", 1007, 389),
            _ln('2. ["Not happening."]', 1035, 576),
        ]
        dlg_occ = parse_dialog_lines(occluded_confirm)
        self.assertEqual(dlg_occ.kind, "CONFIRM_YES")
        self.assertEqual(dlg_occ.next_cost, 12)
        self.assertEqual(dlg_occ.currency, "S$")
        self.assertLess(dlg_occ.click_y, 576)

        # 5. Reappraise prompt ("Anything else, or we done here?" -> "[1 s$]" + "3. [Forget it.]")
        re_lines = [
            _ln("Anything else, or we done here?", 1008, 390),
            _ln('1. ["Can you appraise it again? [1 s$]"]', 1118, 534),
            _ln('2. ["Isn\'t this just the same as normal Appraisal?"]', 1174, 562),
            _ln('3. ["Forget it."]', 1009, 590),
        ]
        dlg_re = parse_dialog_lines(re_lines)
        self.assertEqual(dlg_re.kind, "REAPPRAISE")
        self.assertEqual((dlg_re.click_x, dlg_re.click_y), (1118, 534))
        self.assertEqual((dlg_re.nevermind_x, dlg_re.nevermind_y), (1009, 590))
        self.assertEqual(dlg_re.next_cost, 1)
        self.assertEqual(dlg_re.currency, "S$")

        # 6. Shady toast cost parsing (-1S$, -1 S$, -15 SS)
        t1 = parse_toast_lines([_ln("Appraised Driftwood"), _ln("-1S$")])
        self.assertEqual(t1["spent_cost"], 1)
        self.assertEqual(t1["currency"], "S$")
        t2 = parse_toast_lines([_ln("Appraised Opal"), _ln("Mutation Changed ↑ Vined"), _ln("-15 SS")])
        self.assertEqual(t2["spent_cost"], 15)
        self.assertEqual(t2["currency"], "S$")
        self.assertEqual(t2["mutation"], "Vined")

        # 7. Shady reappraise must ignore faded player echo below header (y=469) and pick real option (y=532)
        echo_and_opt = [
            _ln("Anything else, or we done here?", 1008, 390),
            _ln("Can you appraise it again? [sS]", 960, 469),
            _ln('1. ["Can you appraise it again? [1 s$]"]', 1120, 532),
            _ln('3. ["Forget it."]', 1009, 590),
        ]
        dlg_re2 = parse_dialog_lines(echo_and_opt)
        self.assertEqual(dlg_re2.kind, "REAPPRAISE")
        self.assertEqual((dlg_re2.click_x, dlg_re2.click_y), (1120, 532))
        self.assertEqual(dlg_re2.next_cost, 1)

        # Isolated echo without option below it must wait as TYPING
        isolated_echo = [
            _ln("Anything else, or we done here?", 1008, 390),
            _ln("Can you appraise it again? [sS]", 960, 469),
            _ln('3. ["Forget it."]', 1009, 590),
        ]
        self.assertEqual(parse_dialog_lines(isolated_echo).kind, "TYPING")

        # 8. Partial sliding toast `MutationRem` and OCR glyph confusion `Moumed` -> `Mourned`
        partial_rem = parse_toast_lines([_ln("Appraised Big"), _ln("Weight Depressed"), _ln("MutationRem"), _ln("-1 S$")])
        self.assertTrue(partial_rem["mutation_removed"])
        self.assertEqual(partial_rem["mutation"], "")

        moumed_toast = parse_toast_lines([
            _ln("Appraised Moonstone"),
            _ln("Weight Appraised ↑0.2kg"),
            _ln("Mutation Changed ↑Moumed"),
            _ln("-1 S$"),
        ])
        self.assertEqual(moumed_toast["mutation"], "Mourned")

        # 9. Cursor-occluded "it" -> "jt" in REAPPRAISE must still match option 1
        cursor_occluded = [
            _ln("Is there anything else I can help you with?", 1066, 419),
            _ln('1.["Can you appraise jt again?[25,872 c$]]', 1148, 537),
            _ln('2.["How does\'appraising\'work?"]', 1100, 564),
            _ln('3hlnNevermind."]', 1018, 594),
        ]
        dlg_occ_re = parse_dialog_lines(cursor_occluded)
        self.assertEqual(dlg_occ_re.kind, "REAPPRAISE")
        self.assertEqual((dlg_occ_re.click_x, dlg_occ_re.click_y), (1148, 537))
        self.assertEqual(dlg_occ_re.next_cost, 25872)
        self.assertEqual(dlg_occ_re.currency, "C$")

    def test_evaluate_appraisal_target_any_and_all(self):
        snap = AppraisalSnapshot(
            mutation="Mythical",
            mutation_changed=True,
            shiny=True,
            sparkling=False,
            size_tag="Big",
            weight_kg=4.5,
        )
        ok_any, reasons_any = evaluate_appraisal_target(
            snap,
            AppraisalTarget(mutations=["Abyssal", "Mythical"], require_sparkling=True, match_mode="any"),
        )
        self.assertTrue(ok_any)
        self.assertEqual(reasons_any, ["Mutation: Mythical"])

        ok_all_fail, _ = evaluate_appraisal_target(
            snap,
            AppraisalTarget(mutations=["Mythical"], require_sparkling=True, match_mode="all"),
        )
        self.assertFalse(ok_all_fail)

        ok_all_pass, reasons_all = evaluate_appraisal_target(
            snap,
            AppraisalTarget(
                mutations=["Mythical"],
                require_shiny=True,
                size_mode="Big or Giant",
                min_weight_kg=4.0,
                match_mode="all",
            ),
        )
        self.assertTrue(ok_all_pass)
        self.assertEqual(len(reasons_all), 4)


class _DummyHost:
    def __init__(self):
        self.running = True
        self.stop_requested = False
        self.clicks = []
        self.keys = []
        self.mouse_ctrl = SimpleNamespace(
            position=(0, 0),
            press=lambda b: self.clicks.append(("press", b)),
            release=lambda b: self.clicks.append(("release", b)),
        )
        self.kb_ctrl = SimpleNamespace(
            press=lambda k: self.keys.append(("press", k)),
            release=lambda k: self.keys.append(("release", k)),
        )


class AutoAppraiseEngineTests(unittest.TestCase):
    def setUp(self):
        self._orig = settings_manager.snapshot_config()

    def tearDown(self):
        settings_manager.apply_settings_dict(self._orig)

    def test_engine_runs_initial_yes_reappraise_until_mutation_hit(self):
        config.APPRAISE_TARGET_MUTATIONS = "Abyssal, Mythical"
        config.APPRAISE_MATCH_MODE = "any"
        config.APPRAISE_MAX_ROLLS = 10
        config.APPRAISE_MAX_BUDGET = 0
        config.APPRAISE_ROLL_DELAY = 0.01

        roll_phase = {"n": 0}
        dialogs = iter([
            DialogState(kind="INITIAL_PROMPT", click_x=1098, click_y=523),
            DialogState(kind="CONFIRM_YES", click_x=965, click_y=549),
            DialogState(kind="CONFIRM_YES", click_x=965, click_y=549),  # wait_end check if needed
            DialogState(kind="REAPPRAISE", click_x=1154, click_y=537, next_cost=286),
            DialogState(kind="REAPPRAISE", click_x=1154, click_y=537, next_cost=286),
            DialogState(kind="REAPPRAISE", click_x=1154, click_y=537, next_cost=349),
        ])

        class _FakeVision:
            def warmup(self):
                pass

            def read_dialog(self):
                return next(dialogs, DialogState(kind="REAPPRAISE", click_x=1154, click_y=537, next_cost=349))

            def read_outcome(self, include_coins=False):
                if roll_phase["n"] == 0:
                    return AppraisalSnapshot(item_name="Moonstone", mutation="", weight_kg=1.6, spent_cost=411, toast_signature="t1")
                return AppraisalSnapshot(item_name="Moonstone", mutation="Abyssal", mutation_changed=True, weight_kg=2.1, spent_cost=286, toast_signature="t2")

        host = _DummyHost()
        logs = []
        states = []
        eng = AutoAppraiseEngine(
            host,
            appraisal_vision=_FakeVision(),
            on_log=logs.append,
            on_state=states.append,
        )
        eng._sleep_interruptible = lambda d, require_running=True: True

        # Iteration 1: INITIAL_PROMPT -> CONFIRM_YES -> Roll #1 (no mutation)
        eng.run_iteration()
        self.assertEqual(eng.rolls, 1)
        self.assertEqual(eng.spent_coins, 411)
        self.assertTrue(host.running)

        # Iteration 2: REAPPRAISE -> Roll #2 (Abyssal hit -> auto-pause!)
        roll_phase["n"] = 1
        eng.run_iteration()
        self.assertEqual(eng.rolls, 2)
        self.assertEqual(eng.spent_coins, 697)
        self.assertFalse(host.running)
        self.assertTrue(any("Target Hit!" in s for s in states))
        self.assertFalse(any("[OCR]" in line for line in logs))

    def test_wait_catches_late_mutation_toast_and_pre_click_guard_aborts_overwrite(self):
        config.APPRAISE_TARGET_MUTATIONS = "Albino"
        config.APPRAISE_MATCH_MODE = "any"
        config.APPRAISE_MAX_ROLLS = 20
        config.APPRAISE_MAX_BUDGET = 0
        config.APPRAISE_ROLL_DELAY = 0.01

        # 1) Late-arriving Mutation Changed line on second poll must be caught on the SAME roll
        polls = iter([
            AppraisalSnapshot(
                item_name="Sparkling Alpha Opal",
                alpha=True,
                sparkling=True,
                spent_cost=457,
                toast_signature="Appraised Sparkling Alpha Opal|-457C$",
            ),
            AppraisalSnapshot(
                item_name="Sparkling Alpha Opal",
                alpha=True,
                sparkling=True,
                mutation="Albino",
                mutation_changed=True,
                spent_cost=457,
                toast_signature="Appraised Sparkling Alpha Opal|Mutation Changed ↑ Albino|-457C$",
                raw_toast=["Appraised Sparkling Alpha Opal", "Mutation Changed ↑ Albino", "-457C$"],
            ),
        ])

        class _LateToastVision:
            def warmup(self):
                pass

            def read_dialog(self):
                return DialogState(kind="REAPPRAISE", click_x=1154, click_y=537, next_cost=261)

            def read_outcome(self, include_coins=False):
                return next(polls)

            def read_toast_quick(self):
                return {
                    "item_name": "Sparkling Alpha Opal",
                    "mutation": "Albino",
                    "mutation_changed": True,
                    "mutation_removed": False,
                    "alpha": True,
                    "shiny": False,
                    "sparkling": True,
                    "size_tag": "",
                    "weight_delta_dir": "up",
                    "weight_delta_kg": 1.1,
                    "spent_cost": 457,
                    "stack_count": 1,
                    "signature": "Appraised|Albino|-457C$",
                    "raw": ["Appraised Sparkling Alpha Opal", "Mutation Changed ↑ Albino", "-457C$"],
                }

        host = _DummyHost()
        logs = []
        eng = AutoAppraiseEngine(host, appraisal_vision=_LateToastVision(), on_log=logs.append)
        eng._sleep_interruptible = lambda d, require_running=True: True
        snap = eng._wait_for_roll_outcome(
            expected_cost=457,
            prev_sig="old",
            target=AppraisalTarget(mutations=["Albino"], match_mode="any"),
        )
        self.assertEqual(snap.mutation, "Albino")

        # 2) Pre-click anti-overwrite guard must abort the click when late target toast appears
        host2 = _DummyHost()
        logs2 = []
        eng2 = AutoAppraiseEngine(host2, appraisal_vision=_LateToastVision(), on_log=logs2.append)
        eng2._last_toast_sig = "old"
        eng2.run_iteration()
        self.assertFalse(host2.running)
        self.assertEqual(host2.clicks, [])
        self.assertTrue(any("Pre-click guard prevented overwrite" in line for line in logs2))

    def test_budget_cap_stops_before_exceeding(self):
        config.APPRAISE_TARGET_MUTATIONS = "Mythical"
        config.APPRAISE_MAX_BUDGET = 500
        config.APPRAISE_MAX_ROLLS = 50

        class _BudgetVision:
            def warmup(self):
                pass

            def read_dialog(self):
                return DialogState(kind="REAPPRAISE", click_x=1154, click_y=537, next_cost=300)

        host = _DummyHost()
        states = []
        eng = AutoAppraiseEngine(host, appraisal_vision=_BudgetVision(), on_state=states.append)
        eng.rolls = 1
        eng.spent_coins = 300
        eng.run_iteration()
        self.assertFalse(host.running)
        self.assertEqual(states[-1], "Budget Reached")

    def test_engine_shady_appraiser_auto_switches_to_shady_scrips(self):
        config.APPRAISE_NPC_MODE = "auto"
        config.APPRAISE_TARGET_MUTATIONS = "Vined"
        config.APPRAISE_MAX_ROLLS = 10
        config.APPRAISE_MAX_BUDGET = 10
        config.APPRAISE_ROLL_DELAY = 0.01

        dialogs = iter([
            DialogState(kind="INITIAL_PROMPT", click_x=1102, click_y=520, currency="S$"),
            DialogState(kind="CONFIRM_YES", click_x=987, click_y=548, next_cost=2, currency="S$"),
            DialogState(kind="REAPPRAISE", click_x=1118, click_y=534, next_cost=3, currency="S$"),
            DialogState(kind="REAPPRAISE", click_x=1118, click_y=534, next_cost=3, currency="S$"),
        ])

        class _ShadyVision:
            def warmup(self):
                pass

            def read_dialog(self):
                return next(dialogs, DialogState(kind="REAPPRAISE", click_x=1118, click_y=534, next_cost=3, currency="S$"))

            def read_outcome(self, include_coins=False):
                return AppraisalSnapshot(
                    item_name="Driftwood",
                    mutation="Vined",
                    mutation_changed=True,
                    spent_cost=2,
                    currency="S$",
                    toast_signature="Appraised Driftwood|Mutation Changed ↑ Vined|-2 S$",
                )

        host = _DummyHost()
        logs = []
        progress = []
        eng = AutoAppraiseEngine(
            host,
            appraisal_vision=_ShadyVision(),
            on_log=logs.append,
            on_progress=progress.append,
        )
        eng._sleep_interruptible = lambda d, require_running=True: True
        eng.run_iteration()
        self.assertEqual(eng.currency, "S$")
        self.assertEqual(eng.spent_coins, 2)
        self.assertFalse(host.running)
        self.assertEqual(progress[-1]["currency"], "S$")
        self.assertTrue(any("-2 S$" in line and "total: 2 S$" in line for line in logs))

    def test_start_macro_allows_no_target_when_safety_limit_set(self):
        class _WarmupVision:
            def warmup(self):
                pass

        config.APPRAISE_TARGET_MUTATIONS = ""
        config.APPRAISE_REQUIRE_ALPHA = False
        config.APPRAISE_REQUIRE_SHINY = False
        config.APPRAISE_REQUIRE_SPARKLING = False
        config.APPRAISE_SIZE_MODE = "Any"
        config.APPRAISE_MIN_WEIGHT_KG = 0.0
        config.APPRAISE_MAX_ROLLS = 10
        config.APPRAISE_MAX_BUDGET = 0

        host = _DummyHost()
        host.running = False
        logs = []
        eng = AutoAppraiseEngine(host, appraisal_vision=_WarmupVision(), on_log=logs.append)
        with patch("fischflow.app.appraiser.detect_roblox_window", return_value=None):
            eng.start_macro()
        self.assertTrue(host.running)
        self.assertTrue(any("No filter" in line for line in logs))

        host2 = _DummyHost()
        host2.running = False
        config.APPRAISE_MAX_ROLLS = 0
        config.APPRAISE_MAX_BUDGET = 0
        logs2 = []
        eng2 = AutoAppraiseEngine(host2, appraisal_vision=_WarmupVision(), on_log=logs2.append)
        eng2.start_macro()
        self.assertFalse(host2.running)
        self.assertTrue(any("Max Rolls / Max Budget" in line for line in logs2))

    def test_settings_roundtrip_appraise_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            config.APP_MODE = "appraise"
            config.APPRAISE_TARGET_MUTATIONS = "Abyssal, Mythical"
            config.APPRAISE_REQUIRE_SHINY = True
            config.APPRAISE_SIZE_MODE = "Giant Only"
            config.APPRAISE_MIN_WEIGHT_KG = 12.5
            config.APPRAISE_MATCH_MODE = "all"
            config.APPRAISE_MAX_ROLLS = 75
            config.APPRAISE_MAX_BUDGET = 25000
            self.assertTrue(settings_manager.save_settings(path))

            settings_manager.reset_to_defaults(path=path, persist=False)
            self.assertEqual(config.APP_MODE, "fishing")

            # Modify again and verify load restores cleanly
            with patch.object(config, "APP_MODE", "fishing"):
                pass
            settings_manager.apply_settings_dict({
                "app_mode": "appraise",
                "appraise_npc_mode": "shady",
                "appraise_target_mutations": "Hexed",
                "appraise_require_sparkling": True,
                "appraise_size_mode": "Big or Giant",
                "appraise_match_mode": "all",
            })
            self.assertEqual(config.APP_MODE, "appraise")
            self.assertEqual(config.APPRAISE_NPC_MODE, "shady")
            self.assertEqual(config.APPRAISE_TARGET_MUTATIONS, "Hexed")
            self.assertTrue(config.APPRAISE_REQUIRE_SPARKLING)
            self.assertEqual(config.APPRAISE_SIZE_MODE, "Big or Giant")
            self.assertEqual(config.APPRAISE_MATCH_MODE, "all")

    def test_main_window_mode_switch_and_preset_add(self):
        app = QApplication.instance() or QApplication([])
        orig_geom = (config.SCREEN_WIDTH, config.SCREEN_HEIGHT, config.WINDOW_X, config.WINDOW_Y)
        with patch.object(MainWindow, "init_global_hotkeys", lambda self: None), \
             patch.object(MainWindow, "refresh_display_check", lambda self, log_result=False: None), \
             patch("fischflow.vision.GameVision.auto_detect_resolution", lambda self: None):
            win = MainWindow(persist_settings=False)
            try:
                self.assertEqual(win.worker.app_mode, "fishing")
                self.assertFalse(win.monitor_card.isHidden())
                win.set_app_mode("appraise")
                self.assertEqual(win.worker.app_mode, "appraise")
                self.assertTrue(win.monitor_card.isHidden())
                self.assertEqual(win.left_mode_stack.currentIndex(), 1)

                # Verify GroupedSpinBox budget formatting and '.' / ',' parsing
                win.spin_appraise_budget.setValue(100000000)
                self.assertEqual(win.spin_appraise_budget.text(), "100,000,000")
                self.assertEqual(win.spin_appraise_budget.valueFromText("100.000.000"), 100000000)
                self.assertEqual(win.spin_appraise_budget.valueFromText("25,500,000"), 25500000)
                self.assertEqual(config.APPRAISE_MAX_BUDGET, 100000000)

                # Ensure containers don't apply bare universal background:transparent
                self.assertEqual(win.left_mode_stack.styleSheet(), "")
                self.assertEqual(win.appraise_page.styleSheet(), "")

                # Verify live target feedback for valid, typo, unknown, and non-appraisable mutations
                win.txt_appraise_mutations.setText("mourned")
                self.assertFalse(win.lbl_appraise_warn.isHidden())
                self.assertIn("Recognized: Mourned", win.lbl_appraise_warn.text())

                win.txt_appraise_mutations.setText("helium")
                self.assertFalse(win.lbl_appraise_warn.isHidden())
                self.assertIn("Unknown mutation: 'helium'", win.lbl_appraise_warn.text())

                win.txt_appraise_mutations.setText("abysal")
                self.assertFalse(win.lbl_appraise_warn.isHidden())
                self.assertIn("did you mean Abyssal?", win.lbl_appraise_warn.text())

                win.txt_appraise_mutations.setText("Atlantean")
                self.assertFalse(win.lbl_appraise_warn.isHidden())
                self.assertIn("Not obtainable", win.lbl_appraise_warn.text())

                win.txt_appraise_mutations.setText("alpha")
                self.assertFalse(win.lbl_appraise_warn.isHidden())
                self.assertIn("Attribute", win.lbl_appraise_warn.text())

                win.txt_appraise_mutations.clear()
                self.assertTrue(win.lbl_appraise_warn.isHidden())

                self.assertNotIn("Alpha", APPRAISABLE_MUTATIONS)
                lbl_alpha_bio = parse_label_lines([_ln("Alpha Bioluminescent Opal"), _ln("1.5Kg")])
                self.assertTrue(lbl_alpha_bio["alpha"])
                self.assertEqual(lbl_alpha_bio["mutation"], "Bioluminescent")

                hit_alpha, reasons_alpha = evaluate_appraisal_target(
                    AppraisalSnapshot(mutation="Bioluminescent", alpha=True, shiny=False),
                    AppraisalTarget(mutations=["Bioluminescent"], require_alpha=True, match_mode="all"),
                )
                self.assertTrue(hit_alpha)
                self.assertEqual(reasons_alpha, ["Mutation: Bioluminescent", "Alpha"])

                win.chk_appraise_alpha.setChecked(True)
                self.assertTrue(config.APPRAISE_REQUIRE_ALPHA)
                win.chk_appraise_alpha.setChecked(False)

                info = inspect_target_mutations(["mourned", "helium", "abysal", "Atlantean", "alpha"])
                self.assertEqual(info["valid"], ["Mourned"])
                self.assertEqual(info["non_appraisable"], ["Atlantean"])
                self.assertEqual(info["attribute_hint"], ["Alpha"])
                self.assertEqual(info["unknown"], [("helium", None), ("abysal", "Abyssal")])

                self.assertFalse(hasattr(win, "btn_appraise_add_preset"))
                idx_aby = win.combo_appraise_preset.findText("Abyssal")
                self.assertGreater(idx_aby, 0)
                win.combo_appraise_preset.setCurrentIndex(idx_aby)
                win.combo_appraise_preset.activated.emit(idx_aby)
                self.assertIn("Abyssal", win.txt_appraise_mutations.text())

                idx_hex = win.combo_appraise_preset.findText("Hexed")
                self.assertGreater(idx_hex, 0)
                win.combo_appraise_preset.setCurrentIndex(idx_hex)
                win.combo_appraise_preset.activated.emit(idx_hex)
                self.assertIn("Hexed", win.txt_appraise_mutations.text())
                self.assertEqual(config.APPRAISE_TARGET_MUTATIONS, "Abyssal, Hexed")
                win.txt_appraise_mutations.setText("Abyssal")
                self.assertEqual(config.APPRAISE_TARGET_MUTATIONS, "Abyssal")

                idx_shady = win.combo_appraise_npc.findData("shady")
                self.assertGreaterEqual(idx_shady, 0)
                win.combo_appraise_npc.setCurrentIndex(idx_shady)
                self.assertEqual(config.APPRAISE_NPC_MODE, "shady")
                self.assertEqual(win.lbl_appraise_budget.text(), "Max Budget (S$)")
                self.assertEqual(win.lbl_app_spent.text(), "0 S$")
                win.update_appraise_progress({"rolls": 3, "spent": 12, "next_cost": 4, "currency": "S$", "last": "Vined"})
                self.assertEqual(win.lbl_app_spent.text(), "12 S$")
                self.assertEqual(win.lbl_app_next.text(), "4 S$")

                win.set_app_mode("fishing")
                self.assertEqual(win.worker.app_mode, "fishing")
                self.assertFalse(win.monitor_card.isHidden())
            finally:
                win.close()
                app.processEvents()
                config.update_screen_resolution(*orig_geom)


if __name__ == "__main__":
    unittest.main()

"""D926 (2026-12-09, "Until I decide, yes don't ask for costs. Do tell me the costs"): a GPU-budget ask is no question
to him, whatever the price or the decisions in force; `plan ask` prints the cost note instead. Replays 2026-12-03 10:21:
D747's Z+4g wave 2 (10 trials) held from 11:10 to about 12:15 over "about 101 GPU-h ... from about 93 to about 114"."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

ASK_1021 = ("GPU budget: the Z+ng learning-rate rerun goes just over the 100 GPU-h D747 covers: 35 GPU-h done, the other "
            "10 trials about 66 GPU-h, about 101 GPU-h in total; depending on placement from about 93 (all on A100) to "
            "about 114 GPU-h. Your go?")
D747 = {"kind": "approve", "in_force": True, "covers": ["preproc_settle"], "said_at": None, "quote": "Rerun ..."}


def test_budget_ask_becomes_a_cost_note():
    why = plan.budget_go(ASK_1021, "preproc_settle", [("D747", D747)])
    assert "D926" in why and "93" in why and "state the cost" in why


def test_cost_note_with_no_decision_and_200_gpu_h():
    why = plan.budget_go("GPU budget: about 200 GPU-h for the sweep. Your go?", "other_entry", [])
    assert "D926" in why and "200" in why


def test_other_asks_stand():
    assert plan.budget_go("Which data?", "preproc_settle", [("D747", D747)]) == ""

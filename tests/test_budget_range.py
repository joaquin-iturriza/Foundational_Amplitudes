"""guardrails (v), D852, always on: a GPU-budget question on
work a decision of his names is no question when the price's range reaches below 100 GPU-h. Replays 2026-12-03 10:21:
D747's Z+4g wave 2 (10 trials) held from 11:10 to about 12:15 over "about 101 GPU-h ... from about 93 (all on A100) to
about 114"."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

ASK_1021 = ("GPU budget: the Z+ng learning-rate rerun goes just over the 100 GPU-h D747 covers: 35 GPU-h done, the other "
            "10 trials about 66 GPU-h, about 101 GPU-h in total; depending on placement from about 93 (all on A100) to "
            "about 114 GPU-h. Your go?")
D747 = {"kind": "approve", "in_force": True, "covers": ["preproc_settle"], "said_at": None, "quote": "Rerun ..."}


def test_incident_hold_refused_under_the_flag(monkeypatch):
    monkeypatch.setattr(plan, "item_decision", lambda eid: None)
    why = plan.budget_go(ASK_1021, "preproc_settle", [("D747", D747)])
    assert "D747" in why and "93" in why


def test_ask_stands(monkeypatch):
    monkeypatch.setattr(plan, "item_decision", lambda eid: None)
    assert plan.budget_go(ASK_1021, "other_entry", [("D747", D747)]) == ""           # no decision names the work
    assert plan.budget_go("GPU budget: about 140 GPU-h (120-160 GPU-h) for the rerun; go?", "preproc_settle",
                          [("D747", D747)]) == ""                                     # the range stays above 100
    assert plan.budget_go("Scope: 101 GPU-h (93-114)?", "preproc_settle", [("D747", D747)]) == ""


def test_60_120_range_passes(monkeypatch):
    monkeypatch.setattr(plan, "item_decision", lambda eid: None)
    assert plan.budget_go("GPU budget: 90 GPU-h (60-120 GPU-h) for the rerun D747 covers; go?", "preproc_settle", [("D747", D747)])


def test_entry_decision_not_naming_work(monkeypatch):
    monkeypatch.setattr(plan, "item_decision", lambda eid: None)
    d624 = dict(D747, quote="But this has to be settled for once, so we stop poking at this.")
    assert plan.budget_go("GPU budget: 52-64 GPU-h for the Z+1g mu-only lr grid; go?", "preproc_settle",
                          [("D624", d624)]) == ""


def test_price_low():
    assert plan.price_low(ASK_1021) == 93
    assert plan.price_low("GPU budget: 93-114 GPU-h") == 93
    assert plan.price_low("GPU budget: about 135 GPU-h above 30") == 135
    assert plan.price_low("GPU budget: Z+ng from 1 to 4 gluons, three seeds: 150 GPU-h") == 150   # a range of no price


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))

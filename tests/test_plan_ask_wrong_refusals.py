"""2026-12-14 wrong refusals of `plan ask`: a dropped (replaced) ask is no answer; a description of own stats is no proposal."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

KIT = ("Scope: drop the 30 older one-loop fine-tune cells (147 runs) from the fixed-batch reruns you asked for with 'all of them'? "
       "Their parents standardized each process with its own statistics; the newer shared-statistics fine-tunes cover every same "
       "process, D_train and arm, already rerun. Or retrain the four parents with shared statistics and run the 147 (about 65-100 GPU-h).")


def test_describing_own_statistics_is_not_settled(monkeypatch):
    monkeypatch.setattr(plan, "db", lambda: None)
    assert "target_stats" not in plan.ask_settled(KIT, "kit_twoloop_data")


def test_proposing_own_target_stats_still_refused(monkeypatch):
    monkeypatch.setattr(plan, "db", lambda: None)
    assert "target_stats" in plan.ask_settled("Scope: should the fine-tunes use own statistics for the target?", "x")
    assert "target_stats" in plan.ask_settled("Scope: set fine_tune.target_stats to own for the reruns?", "x")


def test_dropped_ask_is_not_answered_but_answered_is():
    ask = {"ask": "Scope: the two follow-ups run on V/B - U instead?", "answered_at": "t"}
    d = {"entries": [{"id": "loop_r", "asks": [dict(ask, decision="dropped"), dict(ask, decision="D828")]}]}
    assert [x["decision"] for _, x in plan.answered_asks(d)] == ["D828"]

"""`plan ask` notes every decision in force covering the entry (loop_r ask of 2026-12-14 13:14 offered 'plain V/B' against D860)."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def test_loop_r_note_lists_d860(monkeypatch):
    monkeypatch.setattr(plan, "decisions_in_force", lambda: [
        ("D860", {"covers": ["loop_r and kit_benchmark: K_L and the fitted-line target dropped"], "quote": "they are overly complicated and not better", "said_at": ""}),
        ("D1", {"covers": ["other_entry"], "quote": "x", "said_at": ""})])
    out = plan.decisions_on_entry("loop_r")
    assert out[0] == "decisions in force on loop_r: check that no option offered reverts one of these"
    assert len(out) == 2 and "D860" in out[1] and "overly complicated" in out[1]
    assert plan.decisions_on_entry("nothing") == []

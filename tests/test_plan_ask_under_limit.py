"""An ask for a go naming only GPU-h below 100 gets a note (D824/D825); 150 GPU-h or no GPU-h gets none."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def test_under_limit_note(monkeypatch):
    d = {"in_force": True, "covers": ["loop_r"]}
    monkeypatch.setattr(plan, "decision", lambda x: d if x == "D824" else None)
    monkeypatch.setattr(plan, "item_decision", lambda eid: None)
    n = plan.ask_under_limit_note
    assert "D824/D825" in n("Go to submit the searches, about 56 GPU-h?", "loop_r")
    assert not n("Go to submit the searches, about 150 GPU-h?", "loop_r")
    assert not n("Which data should the run use?", "loop_r")
    assert not n("Go to submit the searches, about 56 GPU-h?", "preproc_settle")

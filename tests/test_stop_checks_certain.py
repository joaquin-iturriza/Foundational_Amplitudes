"""Stop checks refuse only on facts read for certain (2026-12-04): the context guard's model reading and an unrecorded
question to Joaquin are notes; a message of his on no plan record still refuses; a CONTEXT GUARD refusal shows whole."""
import os, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def _guard(tmp, model, unmapped):
    import importlib, context_guard
    cg = importlib.reload(context_guard)
    os.makedirs(os.path.join(tmp, ".claude"), exist_ok=True)
    t = os.path.join(tmp, "t.jsonl")
    open(t, "w").write("{}\n")
    open(os.path.join(tmp, ".claude", ".compact_wanted"), "w").close()
    cg.pending = lambda *a, **k: list(model)
    cg.unmapped_lines = lambda *a, **k: list(unmapped)
    notes = []
    try:
        return cg.stop_items({"transcript_path": t}, repo=tmp, notes=notes), notes
    finally:
        importlib.reload(context_guard)          # other tests use the real functions


def test_closing_owner_writing_handoff_is_a_note():
    """12-04 kit_benchmark: owner marked closed while still writing its hand-off; fresh transcript is a note, stale refuses"""
    import json, datetime as dt, plan
    t = plan.now()

    def run(idle_min):
        with tempfile.TemporaryDirectory() as tmp:
            ts = (t - dt.timedelta(minutes=idle_min)).isoformat()
            open(os.path.join(tmp, "agent-abc.jsonl"), "w").write(json.dumps({"timestamp": ts, "type": "user"}) + "\n")
            old = plan.ENV.get("PLAN_AGENTS"); plan.ENV["PLAN_AGENTS"] = tmp
            n0 = len(plan.NOTES)
            try:
                e = {"id": "x", "status": "running", "owner": {"agent": "abc", "state": "closed",
                     "state_at": (t - dt.timedelta(minutes=idle_min + 1)).isoformat()},
                     "handoff": {"written": "2026-11-28T06:04"}, "next": ["do it"]}
                got = plan.owner_actions({"entries": [e]}, {}, t=t, msgs=[], events={})
                return got, plan.NOTES[n0:]
            finally:
                plan.ENV.pop("PLAN_AGENTS") if old is None else plan.ENV.__setitem__("PLAN_AGENTS", old)
    got, notes = run(2)
    assert not got and any("is closing" in n for n in notes)
    got, _ = run(30)
    assert [g[1] for g in got] == ["launch"]



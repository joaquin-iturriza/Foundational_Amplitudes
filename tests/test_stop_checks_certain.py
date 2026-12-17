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


def test_context_guard_model_items_are_notes():
    with tempfile.TemporaryDirectory() as tmp:
        got, notes = _guard(tmp, ['a question to Joaquin with no `plan ask`: "Go?"'], [])
        assert got == [] and "model's reading" in notes[0]


def test_context_guard_unmapped_message_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        um = ["a message of Joaquin's on no plan step: 2026-12-04T15:00 \"Then why did you say waiting for me?\""]
        got, _ = _guard(tmp, [], um)
        assert got and "Then why did you say" in got[0]


def test_unrecorded_question_is_a_note():
    """12-04: a question to Joaquin inside a status list went unrecorded; whether a recorded ask is the same question
    is wording, so it is listed for plan next, never refused."""
    import plan_check as pc
    turn = [{"type": "assistant", "message": {"content": [{"type": "text", "text":
            "Joaquin, status:\n- step 3 runs\n- Should those be regenerated with the mixture too?"}]}}]
    d = {"entries": [{"id": "x", "ask": "Switch the default to Muon for every new run?"}]}
    got = pc.unrecorded_questions({}, d, turn)
    assert got and "may have no plan record" in got[0] and "mixture" in got[0]
    rec = turn + [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                   "input": {"command": "python3 tools/plan.py ask x --text 'regenerate?'"}}]}}]
    assert pc.unrecorded_questions({}, d, rec) == []
    quoted = [{"type": "assistant", "message": {"content": [{"type": "text", "text":
              'Joaquin, you asked "why is slim 8x slower?" and the answer is the float64 head.'}]}}]
    assert pc.unrecorded_questions({}, d, quoted) == []


def test_context_guard_refusal_not_cut():
    """12-03/12-04: the 18 CONTEXT GUARD refusals were cut at 400 characters, before their items"""
    src = open(os.path.join(ROOT, ".claude", "hooks", "plan_check.py")).read()
    assert 'if b.startswith("CONTEXT GUARD"):\n                return b' in src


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


def test_stop_refused_without_event_waiter():
    """2026-12-17: the waiter ended and was not re-armed; the main session's stop is refused only on that fact."""
    import stop_conditions as sc
    gone = lambda: False
    got, _ = sc.waiter({}, pgrep=gone, marker="/nonexistent")
    assert got and "site events --wait --project FA" in got[0]


def test_stop_passes_with_waiter_recent_return_or_agent():
    import stop_conditions as sc, time
    assert sc.waiter({}, pgrep=lambda: True, marker="/nonexistent") == ([], [])
    assert sc.waiter({"agent_id": "a"}, pgrep=lambda: False, marker="/nonexistent") == ([], [])
    with tempfile.NamedTemporaryFile() as m:
        assert sc.waiter({}, pgrep=lambda: False, marker=m.name) == ([], [])
        assert sc.waiter({}, pgrep=lambda: False, marker=m.name, now=time.time() + 300)[0]

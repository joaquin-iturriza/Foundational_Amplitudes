#!/usr/bin/env python3
"""Tests of context_guard.compacted_agent and the SessionStart branches of context_guard.py and context_push.py
(agent_redesign next 9): a subagent's compaction fires SessionStart:compact with the main session's ids and no
agent_id; the agent gets a short note of its own, the main session's markers and push record stay untouched.
Synthetic transcripts only. CONTEXT_HOOKS points the tests at a copy of the hooks (built and tested before install).

    .venv-cpu/bin/python -m pytest tests/test_compacted_agent.py      (or: python3 tests/test_compacted_agent.py)"""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import json, os, subprocess, sys, tempfile, time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.environ.get("CONTEXT_HOOKS") or os.path.join(ROOT, ".claude", "hooks")
AGENT = "a0000000000000009"


def stamp(age):
    return datetime.fromtimestamp(time.time() - age, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def world(tmp, main_age=None, agent_age=None, agent_mtime_age=0):
    """A session laid out as Claude Code lays it out: main transcript and one agent's, each with a compact_boundary
    `age` seconds old (None: none)."""
    sub = os.path.join(tmp, "proj", "sess1", "subagents")
    os.makedirs(sub)
    main_t = os.path.join(tmp, "proj", "sess1.jsonl")
    for path, age in ((main_t, main_age), (os.path.join(sub, "agent-%s.jsonl" % AGENT), agent_age)):
        with open(path, "w") as f:
            f.write(json.dumps({"type": "user", "timestamp": stamp(9999), "message": {"content": "x"}}) + "\n")
            if age is not None:
                f.write(json.dumps({"type": "system", "subtype": "compact_boundary", "timestamp": stamp(age)}) + "\n")
    p = os.path.join(sub, "agent-%s.jsonl" % AGENT)
    os.utime(p, (time.time() - agent_mtime_age,) * 2)
    os.makedirs(os.path.join(tmp, ".claude"))
    return main_t


def inp(main_t, **k):
    d = {"hook_event_name": "SessionStart", "source": "compact", "session_id": "sess1", "transcript_path": main_t}
    d.update(k)
    return d


def cg():
    sys.path.insert(0, HOOKS)
    import importlib, context_guard
    return importlib.reload(context_guard)


def test_detection():
    m = cg()
    cases = [("agent just compacted, main long ago", dict(main_age=5000, agent_age=0.4), AGENT),
             ("agent just compacted, main never", dict(agent_age=0.4), AGENT),
             ("main just compacted, agent long ago", dict(main_age=0.4, agent_age=4000), None),
             ("main just compacted, agent never", dict(main_age=0.4), None),
             ("agent compacted 10 min ago, transcript stale", dict(main_age=0.4, agent_age=600, agent_mtime_age=600), None),
             ("both just now, main newer", dict(main_age=0.2, agent_age=0.6), None)]
    for name, w, want in cases:
        with tempfile.TemporaryDirectory() as tmp:
            got = m.compacted_agent(inp(world(tmp, **w)))
        assert got == want, "%s: got %r" % (name, got)
    assert m.compacted_agent({"agent_id": "x"}) == "x"
    assert m.compacted_agent({}) is None


def run(hook, tmp, d, *args):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=tmp)
    r = subprocess.run([sys.executable, os.path.join(HOOKS, hook)] + list(args), input=json.dumps(d),
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_guard_agent_compaction_keeps_markers():
    with tempfile.TemporaryDirectory() as tmp:
        main_t = world(tmp, main_age=5000, agent_age=0.4)
        for m in (".compact_wanted", ".compact_checked"):
            open(os.path.join(tmp, ".claude", m), "w").close()
        out = json.loads(run("context_guard.py", tmp, inp(main_t)))["hookSpecificOutput"]["additionalContext"]
        assert "your context was just compacted" in out and "THE PLAN" not in out, out
        assert all(os.path.exists(os.path.join(tmp, ".claude", m)) for m in (".compact_wanted", ".compact_checked"))


def test_guard_main_compaction_clears_markers():
    with tempfile.TemporaryDirectory() as tmp:
        main_t = world(tmp, main_age=0.4, agent_age=5000)
        open(os.path.join(tmp, ".claude", ".compact_wanted"), "w").close()
        out = json.loads(run("context_guard.py", tmp, inp(main_t)))["hookSpecificOutput"]["additionalContext"]
        assert "this context was just compacted" in out and "THE PLAN" in out, out
        assert not os.path.exists(os.path.join(tmp, ".claude", ".compact_wanted"))


def test_push_skips_agent_compaction():
    with tempfile.TemporaryDirectory() as tmp:
        main_t = world(tmp, main_age=5000, agent_age=0.4)
        out = run("context_push.py", tmp, inp(main_t), "session")
        assert "additionalContext" not in out, out


def _main(m, tmp, ev, monkey_pending, **k):
    """Run context_guard.main in-process with its markers under tmp and pending() stubbed."""
    import io
    for n in ("WANTED", "REFUSED", "CARRY", "CHECKED", "FLUSHED"):
        setattr(m, n, os.path.join(tmp, ".claude", "." + n.lower()))
    m.pending = lambda *a, **kw: list(monkey_pending)
    d = {"hook_event_name": ev, "transcript_path": os.path.join(tmp, "t.jsonl")}
    d.update(k)
    old = sys.stdin, sys.stdout, sys.stderr
    sys.stdin, sys.stdout, sys.stderr = io.StringIO(json.dumps(d)), io.StringIO(), io.StringIO()
    try:
        rc = m.main()
        return rc, sys.stdout.getvalue()
    finally:
        sys.stdin, sys.stdout, sys.stderr = old


def test_posttooluse_lists_pending():
    """PostToolUse lists what the last Stop check stored in CHECKED (pending() is stubbed empty, so the items can only
    come from CHECKED); nothing stored, no header."""
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, ".claude"))
        m = cg()
        for n in ("WANTED", "REFUSED", "CARRY", "CHECKED", "FLUSHED"):
            setattr(m, n, os.path.join(tmp, ".claude", "." + n.lower()))
        open(m.WANTED, "w").close()
        json.dump({"size": 1, "items": ["omission ONE", "omission TWO"]}, open(m.CHECKED, "w"))
        rc, out = _main(m, tmp, "PostToolUse", [])
        assert "  - omission ONE" in out and "  - omission TWO" in out, out
        os.unlink(m.CHECKED)
        rc, out = _main(m, tmp, "PostToolUse", [])
        assert "Pending now" not in out and "CONTEXT GUARD" in out, out


def test_precompact_refuses_once_then_carries():
    with tempfile.TemporaryDirectory() as tmp:
        m = cg()
        main_t = world(tmp, main_age=0.4, agent_age=5000)
        ev = dict(trigger="auto")
        # 2026-12-04: the model's items are a reading, never a hold: carried at once
        assert _main(m, tmp, "PreCompact", ["omission ONE"], **ev)[0] == 0
        assert "omission ONE" in open(m.CARRY).read()
        m.unmapped_lines = lambda *a, **k: ["a message of Joaquin's on no plan step: \"x\""]   # a fact: it holds
        assert _main(m, tmp, "PreCompact", [], **ev)[0] == 2
        del m.unmapped_lines
        out = _main(m, tmp, "SessionStart", [], source="compact", session_id="sess1", transcript_path=main_t)[1]
        ctx = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        assert ctx.startswith("CONTEXT GUARD: omissions still unrecorded") and "omission ONE" in ctx, ctx
        assert not os.path.exists(m.CARRY) and not os.path.exists(m.REFUSED)


def test_precompact_far_over_window_lets_through():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, ".claude"))
        m = cg()
        m.context_tokens = lambda p: 700000
        old = os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW")
        os.environ["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = "500000"
        try:
            assert _main(m, tmp, "PreCompact", ["omission ONE"], trigger="auto")[0] == 0
        finally:
            os.environ.pop("CLAUDE_CODE_AUTO_COMPACT_WINDOW")
            if old is not None:
                os.environ["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = old
        assert os.path.exists(m.CARRY)
        assert "omission ONE" in m.checked_items()      # PreCompact feeds PostToolUse's list


def test_startup_clears_stale_refused():
    with tempfile.TemporaryDirectory() as tmp:
        m = cg()
        world(tmp, main_age=5000)
        m.unmapped_lines = lambda *a, **k: ["a message of Joaquin's on no plan step: \"x\""]
        _main(m, tmp, "PreCompact", [], trigger="auto")                    # refuses: REFUSED written
        assert os.path.exists(m.REFUSED)
        _main(m, tmp, "SessionStart", [], source="resume")
        assert os.path.exists(m.REFUSED)                                   # resume keeps it
        _main(m, tmp, "SessionStart", [], source="clear")
        assert not os.path.exists(m.REFUSED)
        cg()                                                               # the stubs leave with a fresh module


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("PASS", k)
    print("%d/%d pass" % (n, n))

"""guardrails (ii): before an owner closes (plan handoff) or the main session compacts (context_guard), every message
of Joaquin's must sit on the plan: an open step, done work, his question, a reply (plan heard), or his words recorded.
Replays 2026-12-02 13:25: "And there is no V/B pretraining then, because it was never asked for?" was answered as a
question, lost in the 21:40 compaction and never started (found again 2026-12-03 11:32)."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import plan  # noqa: E402
import context_guard as cg  # noqa: E402

VB = "And there is no V/B pretraining then, because it was never asked for?"
REPLY = "Joaquin, there's no V/B pretraining because nobody asked for one."


def rec(kind, ts, text):
    if kind == "user":
        return {"type": "user", "timestamp": ts, "entrypoint": "cli", "message": {"role": "user", "content": text}}
    return {"type": "assistant", "timestamp": ts, "entrypoint": "cli",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


WINDOW = [json.dumps(rec("user", "2026-12-02T13:24:00Z", "ok go")),
          json.dumps(rec("user", "2026-12-02T13:25:54Z", VB)),
          json.dumps(rec("assistant", "2026-12-02T13:26:10Z", REPLY))]
PLAN = {"entries": [{"id": "loop_transfer_uudd", "status": "running", "next": {1: "results figures"}, "quotes": []}]}


def test_vb_question_unmapped_at_compaction(monkeypatch):
    monkeypatch.setattr(plan, "db", lambda: None)
    monkeypatch.setattr(plan, "load", lambda: (PLAN, {}))
    lines = cg.unmapped_lines(None, WINDOW)
    assert len(lines) == 1 and VB in lines[0] and "2026-12-02T13:25" in lines[0], lines


def test_mapped_or_recorded_passes(monkeypatch):
    monkeypatch.setattr(plan, "db", lambda: None)
    monkeypatch.setattr(plan, "load", lambda: (PLAN, {"_heard": {"2026-12-02T13:25": {"how": "step"}}}))
    assert cg.unmapped_lines(None, WINDOW) == []
    quoted = {"entries": [dict(PLAN["entries"][0], quotes=[{"text": VB}])]}
    monkeypatch.setattr(plan, "load", lambda: (quoted, {}))
    assert cg.unmapped_lines(None, WINDOW) == []


def test_precompact_held_while_unmapped(monkeypatch, tmp_path):
    for k in ("WANTED", "CHECKED", "REFUSED", "CARRY"):
        monkeypatch.setattr(cg, k, str(tmp_path / k))
    open(cg.REFUSED, "w").close()                 # the model's items already had their one refusal this cycle
    monkeypatch.setattr(cg, "pending", lambda p: [])
    monkeypatch.setattr(cg, "context_tokens", lambda p: 100)
    monkeypatch.setattr(cg, "unmapped_lines", lambda p, lines=None: ["a message of Joaquin's ...: \"%s\"" % VB])
    monkeypatch.setattr(sys, "stdin", type("I", (), {"read": lambda s: json.dumps(
        {"hook_event_name": "PreCompact", "trigger": "auto", "transcript_path": "x"})})())
    assert cg.main() == 2
    monkeypatch.setattr(cg, "context_tokens", lambda p: 10 ** 7)   # past the bound: through, his words carried whole
    assert cg.main() == 0 and VB in open(cg.CARRY).read()


def test_owner_close_refused_until_mapped(tmp_path):
    agents, trans = tmp_path / "agents", tmp_path / "trans"
    agents.mkdir(), trans.mkdir()
    (trans / "main.jsonl").write_text(json.dumps(rec("user", "2026-12-02T13:25:54Z", VB), separators=(",", ":")) + "\n")
    (agents / "agent-a0000000000000001.jsonl").write_text(json.dumps(
        {"type": "user", "timestamp": "2026-12-03T11:33:00Z",
         "message": {"role": "user", "content": 'New work on your entry. Joaquin (2026-12-02): "%s"' % VB}}) + "\n")
    import yaml
    yaml.safe_dump({"entries": [dict(PLAN["entries"][0], owner={"agent": "a0000000000000001", "state": "working",
                                                                "since": "2026-12-03T11:00:00+00:00"})]},
                   open(tmp_path / "plan.yaml", "w"))
    env = dict(os.environ, PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_FILE=str(tmp_path / "plan.yaml"),
               PLAN_STATE=str(tmp_path / "state.json"), PLAN_AGENTS=str(agents), PLAN_TRANSCRIPTS=str(trans),
               PLAN_RUNS_DB=str(tmp_path / "none.db"))
    run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plan.py")] + list(a), env=env,
                                    capture_output=True, text=True, timeout=60)
    r = run("handoff", "loop_transfer_uudd", "--state", "figures drawn", "--running", "none")
    assert r.returncode != 0 and "2026-12-02T13:25" in r.stderr and VB[:30] in r.stderr, r.stderr
    r = run("heard", "--said", "2026-12-02T13:25", "--entry", "loop_transfer_uudd", "--step", "7")
    assert r.returncode != 0 and "no open step 7" in r.stderr
    r = run("heard", "--said", "2026-12-02T13:25", "--entry", "loop_transfer_uudd", "--step", "1")
    assert r.returncode == 0, r.stderr
    r = run("handoff", "loop_transfer_uudd", "--state", "figures drawn", "--running", "none")
    assert r.returncode == 0, r.stderr


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))

"""A `site decide` on an entry with an older open ask must close it the same turn (stop_conditions.decide_closes_ask).
Replays the D760 case (loop_transfer_uudd, ask 2026-12-03T14:02, decide 14:31)."""
import os, sys
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import stop_conditions as sc  # noqa: E402

DECIDE = 'site decide FA --kind approve --quote "Yes send those runs" --covers "loop_transfer_uudd the runs"'


def plan(tmp_path, answered=False):
    a = {"ask": "Send the edge runs?", "at": "2026-12-03T14:02:00+00:00"}
    if answered:
        a["answered_at"] = "2026-12-03T14:10:00+00:00"
    p = tmp_path / "plan.yaml"
    p.write_text(yaml.safe_dump({"entries": [{"id": "loop_transfer_uudd", "status": "waiting_user", "ask": a["ask"], "waiting_since": a["at"], "asks": [a]}]}))
    return str(p)


def turn(*cmds):
    recs = [{"type": "user", "uuid": "u", "message": {"content": "Yes send those runs"}}]
    for i, c in enumerate(cmds):
        recs.append({"type": "assistant", "timestamp": "2026-12-03T14:31:00Z", "message": {"content": [
            {"type": "tool_use", "id": "t%d" % i, "name": "Bash", "input": {"command": c}}]}})
        recs.append({"type": "user", "toolUseResult": {}, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t%d" % i, "content": "recorded D760"}]}})
    return recs


def test_d760_replay_refused(tmp_path):
    bad, _ = sc.decide_closes_ask({}, turn(DECIDE), plan(tmp_path))
    assert len(bad) == 1 and "D760 on loop_transfer_uudd" in bad[0] and "open ask of 2026-12-03T14:02" in bad[0]


def test_plan_answer_same_turn_passes(tmp_path):
    r = turn(DECIDE, "python3 tools/plan.py answer loop_transfer_uudd --decision D760")
    assert sc.decide_closes_ask({}, r, plan(tmp_path)) == ([], [])


def test_no_open_ask_passes(tmp_path):
    assert sc.decide_closes_ask({}, turn(DECIDE), plan(tmp_path, answered=True)) == ([], [])


def test_agent_turn_passes(tmp_path):
    assert sc.decide_closes_ask({"agent_id": "a1"}, turn(DECIDE), plan(tmp_path)) == ([], [])

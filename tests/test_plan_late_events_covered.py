"""2026-12-09: late events of a quota wave refused every Stop while the owner was resumed and writing, or a detached
ack_ loop of the entry acked them. Both are notes; with neither, the stopped owner's open events still refuse."""
import datetime as dt, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(tmp_path, monkeypatch, activity, detached, state="stopped", ago=60):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import importlib, plan, plan_check
    plan = importlib.reload(plan)
    monkeypatch.setattr(plan_check, "plan", plan, raising=False)
    t = dt.datetime(2026, 12, 9, 15, 0, tzinfo=dt.timezone.utc)
    e = {"id": "ent", "status": "running", "next": {1: "A"},
         "owner": {"agent": "aowner", "state": state, "state_at": (t - dt.timedelta(minutes=ago)).isoformat()}}
    d = {"entries": [e], "migrated_at": (t - dt.timedelta(days=6)).isoformat()}
    for n, f in dict(runs_of=lambda e_, st: [], item_checks=lambda ids: {}, site_sweeps=lambda *a, **k: {},
                     subagent_activity=lambda a: activity(t), agent_context=lambda a: {"tokens": 1000},
                     design_pending=lambda e_: False, messages=lambda *a: [], oldest_open=lambda *a: t,
                     events_by_item=lambda strict=False: {}).items():
        monkeypatch.setattr(plan, n, f)
    monkeypatch.setattr(plan, "now", lambda: t)
    plan.NOTES.clear()
    return plan.owner_actions(
        d, {}, t=t, msgs=[], events={"ent": [("E1", t, "E1 RUN x")]}), plan


def test_covered_or_refused(tmp_path, monkeypatch):
    stale = lambda t: (t - dt.timedelta(hours=2), True)
    # neither: refuses (resume)
    a, plan = _run(tmp_path, monkeypatch, stale, False)
    assert a and a[0][1] == "resume"
    # owner resumed (SendMessage recorded working) 5 min ago: a note
    a, plan = _run(tmp_path, monkeypatch, stale, False, state="working", ago=5)
    assert a == [] and any("is working" in n for n in plan.NOTES), plan.NOTES
    # a live detached ack_ job of the entry (a real process whose argv has the wrapper's shape)
    p = subprocess.Popen(["bash", "-c", "sleep 30; true", "detach", "/x.log", "ack_late", "ent"])
    try:
        time.sleep(0.3)
        a, plan = _run(tmp_path, monkeypatch, stale, True)
        assert a == [] and any("detached ack_ job ack_late" in n for n in plan.NOTES)
        assert plan.live_detached("other") == []
    finally:
        p.kill()
    a, plan = _run(tmp_path, monkeypatch, stale, False)
    assert a and a[0][1] == "resume"


def test_entry_status_acking_not_stalled(tmp_path, monkeypatch):
    stale = lambda t: (t - dt.timedelta(hours=2), True)
    _, plan = _run(tmp_path, monkeypatch, stale, False)
    t = dt.datetime(2026, 12, 9, 15, 0, tzinfo=dt.timezone.utc)
    d = {"entries": [{"id": "ent", "status": "running", "next": {1: "A"},
                      "owner": {"agent": "aowner", "state": "stopped", "state_at": t.isoformat()}}]}
    ev = {"ent": [("E1", t, "E1 RUN x")]}
    assert plan.entry_status(d, {}, events=ev)[0][1] == "STALLED"
    p = subprocess.Popen(["bash", "-c", "sleep 30; true", "detach", "/x.log", "ack_late", "ent"])
    try:
        time.sleep(0.3)
        assert plan.entry_status(d, {}, events=ev)[0][1] == "MOVING"
        # other stall reasons still count: a step waiting on a run that ended
        monkeypatch.setattr(plan, "waited_runs_ended", lambda w: True)
        d["entries"][0]["step_waits"] = {"1": "FA-ccin2p3-fd7cf028"}
        r = plan.entry_status(d, {}, events=ev)[0]
        assert r[1] == "STALLED" and "ended" in r[2] and "open events" not in r[2], r
    finally:
        p.kill()

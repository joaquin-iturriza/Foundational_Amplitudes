"""2026-12-08: kit_twoloop_data and fg_preproc owners told to close at 19:20 UTC, successors launched 21:43. A closing owner
(plan owner --state closing) makes plan next list a launch at once; the Stop check refuses after 10 minutes."""
import datetime as dt, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_closing_owner_launch(tmp_path, monkeypatch):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import importlib, plan, plan_check
    plan = importlib.reload(plan)
    monkeypatch.setattr(plan_check, "plan", plan, raising=False)
    t = dt.datetime(2026, 12, 8, 19, 20, tzinfo=dt.timezone.utc)
    e = {"id": "ent", "status": "running", "next": {1: "A"},
         "owner": {"agent": "aowner", "state": "closing", "state_at": t.isoformat()}}
    d = {"entries": [e], "migrated_at": (t - dt.timedelta(days=6)).isoformat()}
    for n, f in dict(runs_of=lambda e_, st: [], item_checks=lambda ids: {}, site_sweeps=lambda *a, **k: {},
                     subagent_activity=lambda a: (t, False), agent_context=lambda a: {"tokens": 1000},
                     design_pending=lambda e_: False, messages=lambda *a: [], oldest_open=lambda *a: t,
                     events_by_item=lambda strict=False: {}).items():
        monkeypatch.setattr(plan, n, f)
    a = plan.owner_actions(d, {}, t=t, msgs=[], events={})
    assert len(a) == 1 and a[0][1] == "launch" and "closing owner aowner" in a[0][3], a
    monkeypatch.setattr(plan, "now", lambda: t + dt.timedelta(minutes=5))
    plan.NOTES.clear()
    assert plan_check.owner_problems(d, {}, []) == [] and plan.NOTES
    monkeypatch.setattr(plan, "now", lambda: t + dt.timedelta(minutes=11))
    assert any("no live owner" in x for x in plan_check.owner_problems(d, {}, []))

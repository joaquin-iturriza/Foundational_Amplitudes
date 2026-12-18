"""2026-12-07 loop_transfer_uudd: steps 30/31 waited on 'the next owner' (a stale hand-off wait) while the owner was
stopped, not closed: leave-check passed and plan next listed nothing. Now leave-check refuses and next lists a resume."""
import datetime as dt, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(tmp):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    return importlib.reload(plan)


def test_stale_next_owner_wait(tmp_path, monkeypatch):
    plan = load(tmp_path)
    t = plan.now()
    e = {"id": "ent", "status": "running", "next": {30: "A", 31: "B"}, "owner": {"agent": "aowner"},
         "step_waits": {"30": "step 31's zero-shot", "31": "the next owner: hand-off at the context limit (a1, 2026-12-06)"}}
    d = {"entries": [e], "migrated_at": (t - dt.timedelta(days=6)).isoformat()}
    for n, f in dict(runs_of=lambda e_, st: [], item_checks=lambda ids: {}, site_sweeps=lambda *a, **k: {},
                     owner_state=lambda e_, t_=None: "stopped", subagent_activity=lambda a: (t - dt.timedelta(hours=1), True),
                     agent_context=lambda a: {"tokens": 1000}, design_pending=lambda e_: False,
                     load=lambda: (d, {}), messages=lambda *a: [], oldest_open=lambda *a: t,
                     events_by_item=lambda: {}).items():
        monkeypatch.setattr(plan, n, f)
    assert any(s.startswith("step 31") for s in plan.leave_problems("ent", t=t))
    a = plan.owner_actions(d, {}, t=t, msgs=[], events={})
    assert len(a) == 1 and a[0][1] == "resume", a

"""A no to an open question that blocks no step only closes it: the entry is not held and the ledger kind is scope
(2026-12-05: kit_twoloop_data was held by D827, a no to an ask that blocked nothing)."""
import argparse, os, sys, datetime as dt, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(tmp, monkeypatch, blocks_steps, status):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    plan = importlib.reload(plan)
    e = {"id": "ent", "status": status, "next": {1: "Step 1: a", 2: "Step 2: b"}, "ask": "rewrite history?",
         "waiting_since": "2026-12-05T00:00:00+00:00", "blocks": "nothing", "blocks_steps": blocks_steps}
    os.makedirs(os.path.join(str(tmp), "plan"), exist_ok=True)
    with open(os.path.join(str(tmp), "plan", "plan.yaml"), "w") as f:
        yaml.safe_dump({"entries": [e], "migrated_at": "2026-10-01T00:00:00+00:00"}, f)
    kinds = []
    later = dt.datetime(2026, 12, 5, 1, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(plan, "typed_at", lambda q: [later])
    monkeypatch.setattr(plan, "item_exists", lambda i: True)
    monkeypatch.setattr(plan, "decision", lambda i: {"said_at": later, "covers": ["ent"], "in_force": True, "kind": "x"})
    monkeypatch.setattr(plan, "site_call", lambda *a: (kinds.append(a[a.index("--kind") + 1]) or (0, "D9", "")))
    plan.cmd_answer(argparse.Namespace(id="ent", kind="forbid", quote="no", set=None, ask_index=None))
    d, _ = plan.load()
    return d["entries"][0], kinds


def test_no_to_unblocking_ask_keeps_running(tmp_path, monkeypatch):
    e, kinds = run(tmp_path, monkeypatch, [], "running")
    assert e["status"] == "running" and "hold_decision" not in e and kinds == ["scope"]


def test_waiting_user_becomes_running(tmp_path, monkeypatch):
    e, kinds = run(tmp_path, monkeypatch, [], "waiting_user")
    assert e["status"] == "running" and kinds == ["scope"]


def test_no_to_blocking_all_steps_still_holds(tmp_path, monkeypatch):
    e, kinds = run(tmp_path, monkeypatch, [1, 2], "running")
    assert e["status"] == "held" and kinds == ["forbid"]

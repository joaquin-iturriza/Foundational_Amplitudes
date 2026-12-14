"""A second open ask must not free the steps an earlier open ask holds (2026-12-14: kit_benchmark, fg_preproc)."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_second_ask_keeps_first_asks_steps(tmp_path):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp_path))
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    plan = importlib.reload(plan)
    e = {"id": "ent", "status": "running", "next": {1: "Step 1: a", 2: "Step 2: b", 3: "Step 3: c"},
         "ask": "second", "waiting_since": "2026-12-14T00:00:00+00:00", "blocks_steps": [],
         "asks": [{"ask": "old answered", "blocks_steps": [2], "answered_at": "x"},
                  {"ask": "first", "blocks_steps": [1, 3]}, {"ask": "second", "blocks_steps": []}]}
    assert plan.blocked_steps(e) == {1, 3}


def test_answering_one_ask_keeps_the_other_held(tmp_path, monkeypatch):
    import argparse, datetime as dt, yaml
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_OWNER_MODE="1")
    import importlib, plan
    plan = importlib.reload(plan)
    e = {"id": "ent", "status": "running", "next": {1: "Step 1: a", 2: "Step 2: b", 3: "Step 3: c"},
         "ask": "second", "waiting_since": "2026-12-14T00:00:00+00:00", "blocks_steps": [2],
         "asks": [{"ask": "first", "at": "2026-12-13T00:00:00+00:00", "blocks_steps": [1, 3]},
                  {"ask": "second", "at": "2026-12-14T00:00:00+00:00", "blocks_steps": [2]}]}
    os.makedirs(os.path.join(str(tmp_path), "plan"), exist_ok=True)
    with open(os.path.join(str(tmp_path), "plan", "plan.yaml"), "w") as f:
        yaml.safe_dump({"entries": [e], "migrated_at": "2026-10-01T00:00:00+00:00"}, f)
    later = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(plan, "typed_at", lambda q: [later])
    monkeypatch.setattr(plan, "item_exists", lambda i: True)
    monkeypatch.setattr(plan, "decision", lambda i: {"said_at": later, "covers": ["ent"], "in_force": True, "kind": "x"})
    monkeypatch.setattr(plan, "site_call", lambda *a: (0, "D9", ""))
    plan.cmd_answer(argparse.Namespace(id="ent", kind="approve", quote="yes", set=None, ask_index=None))
    d, _ = plan.load()
    e = d["entries"][0]
    assert plan.open_question(e) and e["ask"] == "first" and plan.blocked_steps(e) == {1, 3}

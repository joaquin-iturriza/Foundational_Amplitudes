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

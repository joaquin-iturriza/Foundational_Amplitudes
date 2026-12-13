"""2026-12-13 kit_benchmark: an open ask whose blocks_steps cover every next step still got 'LAUNCH: its owner closed
and 1 next steps wait'. A held step is not a free next step."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_held_steps_not_free(tmp_path):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    plan = importlib.reload(plan)
    e = {"id": "ent", "status": "running", "next": {25: "A", 30: "B"}, "ask": "go?", "waiting_since": "2026-12-13T21:23:33",
         "blocks_steps": [25, 30]}
    assert plan.free_nexts(e) == []
    e["blocks_steps"] = [25]
    assert [k for k, _ in plan.free_nexts(e)] == [30]

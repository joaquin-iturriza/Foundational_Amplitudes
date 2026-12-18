"""plan withdraw of a 'Permission classifier refusal:' ask needs --next-route (kit_benchmark, 2026-12-14: lxplus left unusable)."""
import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plan_design_withdraw import world, entry, A  # noqa: E402

REFUSAL = "Permission classifier refusal: resetting lxplus's checkout was refused; may I?"


def run(ask, **k):
    d, plan = world()
    with plan.transaction() as (dd, st):
        e = plan.entry(dd, "e1")
        e.update(status="waiting_user", ask=ask, asks=[{"ask": ask, "at": "t0"}])
    plan.decision = lambda i: {"in_force": True}
    plan.cmd_withdraw(A(id="e1", decision="D7", why="x" * 80, set=None, dropped=None, at="t0", **k))
    return entry(plan)


def test_refusal_needs_next_route():
    with pytest.raises(SystemExit) as x:
        run(REFUSAL, next_route=None)
    assert "--next-route" in str(x.value)


def test_refusal_with_next_route_records_it():
    e = run(REFUSAL, next_route="ssh relay; worked")
    assert e["asks"][0]["next_route"] == "ssh relay; worked"


def test_ordinary_ask_unchanged():
    e = run("Scope: do X?", next_route=None)
    assert "next_route" not in e["asks"][0] 

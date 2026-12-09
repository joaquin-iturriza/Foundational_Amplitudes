"""A new 'GPU budget:' ask with another GPU-h figure is not refused as the old answered one."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def test_budget_figures():
    assert plan.other_budget("GPU budget: about 326 GPU-h above 30 (HPO)", "GPU budget: about 135 GPU-h above 30")
    assert not plan.other_budget("GPU budget: about 135 GPU-h above 30", "GPU budget: about 135 GPU-h, again")
    assert not plan.other_budget("Which data?", "GPU budget: about 135 GPU-h")


def test_other_range():
    old = ("Scope: an MSE lr+batch search beyond D831's 'try once', at the short lengths only (D_train 10^2, 10^2.5, "
           "10^3; scratch and pretrained; 8 trials each; ~9 GPU-h estimate). Yes or no?")
    new = ("Scope: extend the MSE search beyond 'The small training sets.' to D_train 10^3.5 and 10^4 (scratch and "
           "pretrained, 8 trials each)?")
    assert plan.other_range(old, new)
    assert not plan.other_range(old, old)
    assert not plan.other_range("Which data?", new)


def test_cost_ask_not_answered_by_scope_ask():
    # catalog_case 2026-12-09: scope answer (D887) must not refuse a new GPU-budget ask
    scope = "Scope: which catalog pools does the b-free comparison use?"
    cost = "GPU budget: about 135 GPU-h above 30 with no decision covering it"
    assert plan.cost_vs_scope(scope, cost)
    assert not plan.cost_vs_scope(cost, cost + ", again")   # a repeat after a GPU-budget answer stays refused
    assert not plan.cost_vs_scope(scope, "Scope: another scope ask")


def test_budget_ask_is_a_cost_note_not_a_question():   # D926
    why = plan.budget_go("GPU budget: about 200 GPU-h above 30 with no decision covering it", "e", [])
    assert "D926" in why and "200" in why

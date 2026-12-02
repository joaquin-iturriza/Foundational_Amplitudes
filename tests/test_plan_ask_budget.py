"""A new 'GPU budget:' ask with another GPU-h figure is not refused as the old answered one."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def test_budget_figures():
    assert plan.other_budget("GPU budget: about 326 GPU-h above 30 (HPO)", "GPU budget: about 135 GPU-h above 30")
    assert not plan.other_budget("GPU budget: about 135 GPU-h above 30", "GPU budget: about 135 GPU-h, again")
    assert not plan.other_budget("Which data?", "GPU budget: about 135 GPU-h")

"""tools/kit_curves.quality: the first interval with a training median does not count (it spans the steepest fall, a
fine-tune's from the parent's unmapped head), with or without a fine-tune's step-0 validation (no training median);
a validation curve leaving training later still fails."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.kit_curves import quality


def test_first_interval_skipped():
    t = list(np.linspace(-2.0, -4.0, 30)); v = [x + 0.1 for x in t]
    t[0] = 110.0                                   # the parent's unmapped head in the first interval's training median
    q = quality(v, t)
    assert q["well"] and abs(q["separation"]) < 0.1, q
    q0 = quality([588.0] + v, [None] + t)          # a fine-tune's step-0 validation has no training median
    assert q0.pop("gap_min_i") == q.pop("gap_min_i") + 1 and q0 == q   # the gap's minimum indexes the input curve
    t[1] = 105.0                                   # the second interval still counts
    assert quality(v, t)["separation"] > 50
    t[1] = t[2] + 0.02
    late = [x + (0.1 if i < 20 else 0.1 + 0.2 * (i - 19)) for i, x in enumerate(t)]   # validation leaves at i = 20
    assert not quality(late, t)["well"]


def test_settled_transient():
    """the like-for-like pair (settled): a fine-tune's fall from the unmapped head does not count, a late overfit does"""
    t = [8.7e9 / 2 ** i for i in range(30)] + [2.0] * 20; v = [x * 0.98 for x in t[:30]] + [2.0] * 20
    assert quality(v, t, drop_first=False)["separation"] > 1e8         # the unsettled read: the transient's gap
    q = quality(v, t, drop_first=False, settled=True)
    assert q["well"] and q["separation"] < 0.01, q
    v2 = v[:40] + [2.0 + 0.1 * (i + 1) for i in range(10)]               # validation leaves training at the end
    assert not quality(v2, t, drop_first=False, settled=True)["well"]


if __name__ == "__main__":
    test_first_interval_skipped()
    test_settled_transient()


def test_train_pair_batch_median():
    from tools.kit_curves import train_pair
    e = {"ema": False, "reg": 0, "dropout": None, "context_dim": None, "context_dropout": None, "loss_type": "HETEROSC",
         "loss_agg": "mean", "val_agg": "geometric_mean", "every": 2, "log_steps": [], "val_curve": [0.0, 0.0],
         "step": [1, 2, 3, 4], "loss": [1.0, 3.0, 5.0, 7.0]}
    assert train_pair(e) == ([2.0, 6.0], "batch median")   # intervals (0, 2], (2, 4] by step
    assert train_pair({**e, "step": [3, 4], "loss": [5.0, 7.0]})[0] == [None, 6.0]   # a resumed segment: by step, not position
    for bad in ({"dropout": 0.1}, {"loss_type": "MSE"}, {"context_dim": 4, "context_dropout": 0.5}, {"ema": True}):
        assert train_pair({**e, **bad}) == (None, None), bad
    assert train_pair({**e, "loss_type": "MSE", "val_agg": "mean"})[1] == "batch median"
    k = dict(e); k.pop("context_dropout")
    assert train_pair(k) == (None, None)   # an old collection without the field refuses

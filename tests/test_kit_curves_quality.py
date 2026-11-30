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
    assert quality([588.0] + v, [None] + t) == q   # a fine-tune's step-0 validation has no training median
    t[1] = 105.0                                   # the second interval still counts
    assert quality(v, t)["separation"] > 50
    t[1] = t[2] + 0.02
    late = [x + (0.1 if i < 20 else 0.1 + 0.2 * (i - 19)) for i, x in enumerate(t)]   # validation leaves at i = 20
    assert not quality(late, t)["well"]


if __name__ == "__main__":
    test_first_interval_skipped()

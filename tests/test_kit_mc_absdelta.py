"""kit_mc_madgraph absdelta_hist: the log10|Delta| histogram of the y_cut figures (Joaquin 2026-12-07)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kit_mc_madgraph import absdelta_hist, class_metrics, tail_cut  # noqa: E402


def test_absdelta_bins_every_event():
    h = absdelta_hist(np.array([0.0, 1e-3, -1e-3, 0.05, -2.0, 30.0]))
    assert h["zero"] == 1 and sum(h["counts"]) == 5 and h["k0"] == -30 and len(h["counts"]) == 45
    assert h["counts"][0] == 2 and h["counts"][-1] == 1


def test_class_metrics_carries_absdelta():
    me2 = np.ones(4); hat = np.array([1.0, np.e, np.e ** -0.01, np.e ** 3])
    c = class_metrics(me2, hat, np.array(["bulk"] * 4))["bulk"]["absdelta"]
    assert c["zero"] == 1 and sum(c["counts"]) == 3



def test_tail_cut():
    t = np.array([1, 0, 0, 0, 2, 5, 0, 3])          # an isolated bin, a gap of 3, then the bulk with a 1-bin hole
    assert tail_cut(t, 3) == 4 and tail_cut(t, 4) == 0


if __name__ == "__main__":
    test_absdelta_bins_every_event(); test_class_metrics_carries_absdelta(); test_tail_cut(); print("ok")

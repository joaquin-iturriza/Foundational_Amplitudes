"""analysis/preproc_settle/score.py: the per-event measures and the probe -> class -> axis -> seed aggregation."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "preproc_settle"))
import score


def test_measures_and_aggregate():
    ns = {}
    exec(score.MEASURES, ns)
    r = np.log(np.array([2.0, 0.5, 1.1, 1.0]))
    m = ns["measures"](r)
    assert abs(m["lnmed"] - np.median(np.abs(r))) < 1e-12 and abs(m["relmed"] - np.median([1.0, 0.5, 0.1, 0.0])) < 1e-12
    # two seeds, two classes on H2 (class a: probes a1, a2), class b only in seed 1: left out
    pd = {"s1": {"H2": {"a1": {"lnmed": 1.0, "relmed": 1, "mse": 1}, "a2": {"lnmed": 3.0, "relmed": 1, "mse": 1},
                        "b1": {"lnmed": 9.0, "relmed": 1, "mse": 1}}},
          "s2": {"H2": {"a1": {"lnmed": 4.0, "relmed": 1, "mse": 1}}}}
    cls = lambda p: p[0]
    out = score.aggregate_zs(pd, {"X": ["s1", "s2"]}, cls)
    assert out["X"]["H2"]["n_classes"] == 1
    assert out["X"]["H2"]["classes"]["a"]["lnmed"] == 3.0     # seed medians 2 and 4, their median 3
    assert "H1" not in out["X"]
    assert out["X"]["H2"]["classes_not_in_every_seed"] == ["b"]
    # a seed with no read of an axis the other seed has fails, never an arm with fewer seeds in silence
    pd["s3"] = {"H1": {"a1": {"lnmed": 1.0, "relmed": 1, "mse": 1}}}
    try:
        score.aggregate_zs(pd, {"X": ["s1", "s3"]}, cls)
    except SystemExit:
        pass
    else:
        raise AssertionError("a seed missing H2 was not refused")


if __name__ == "__main__":
    test_measures_and_aggregate(); print("OK")

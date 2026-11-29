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


def test_zs_keeps_floor_events_and_sign(tmp_path, capsys=None):
    import io, contextlib, json
    d = tmp_path / "run"; (d / "H5").mkdir(parents=True)
    t = np.array([0.0, 1.0, 2.0, -5.0]); q = t + np.array([0.1, -0.2, 0.3, 4.0])
    np.savez(d / "H5" / "p1.npz", q=q, t=t, at_floor=np.array([0, 0, 0, 1]),
             sign_pred=np.array([1, 1, -1, 1], np.int8), sign_true=np.array([1, -1, -1, 1], np.int8))
    old = sys.argv
    sys.argv = ["x", json.dumps(["H5"]), json.dumps([str(d)])]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(score.REMOTE_ZS, {"__name__": "remote"})
    finally:
        sys.argv = old
    m = json.loads(buf.getvalue().split("PSZS ", 1)[1])[str(d)]["H5"]["p1"]
    assert abs(m["lnmed"] - 0.2) < 1e-12 and m["floor_share"] == 0.25
    assert abs(m["lnmed_all"] - 0.25) < 1e-12          # |r| 0.1 0.2 0.3 inf: the floor event kept, at the worst
    assert m["wrong_sign"] == 0.25
    out = score.aggregate_zs({str(d): {"H5": {"p1": m}}}, {"X": [str(d)]}, lambda p: p)
    assert out["X"]["H5"]["axis"]["lnmed_all"] == m["lnmed_all"] and out["X"]["H5"]["axis"]["wrong_sign"] == 0.25


if __name__ == "__main__":
    import pathlib, tempfile
    test_measures_and_aggregate(); test_zs_keeps_floor_events_and_sign(pathlib.Path(tempfile.mkdtemp())); print("OK")

"""kit_mc_madgraph absdelta_hist: the log10|Delta| histogram of the y_cut figures (Joaquin 2026-12-07)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kit_mc_madgraph import absdelta_hist, class_metrics, tail_cut  # noqa: E402
import kit_mc_madgraph  # noqa: E402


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


def test_summary_by_run(tmp_path, capsys):
    """two runs of one process at one y_cut stay apart with --by-run (by process the second overwrote the first)"""
    import json
    e = {"eps2": {"max": 0.1}, "r_max": {"max": 2.0}, "n": 10, "sigma_pb": 1.0, "bias_stat": 0.01, "process": "ee_uugg"}
    f = tmp_path / "m.json"
    f.write_text(json.dumps({"runA": dict(e, bias=-0.5, ycut=1e-4, classes={"soft + collinear": {"ratio": 0.2}}),
                             "runA/surrogate_sample": dict(e, bias=-0.49, ycut=1e-4),
                             "runB": dict(e, bias=0.02, ycut=1e-4)}))
    sys.argv = ["kit_mc_madgraph.py", "summary", "--by-run", str(f)]
    kit_mc_madgraph.main()
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert out["runA@0.0001"]["exact"]["bias"] == -0.5 and out["runB@0.0001"]["exact"]["bias"] == 0.02
    assert out["runA@0.0001"]["exact"]["classes"] == {"soft_collinear": 0.2}
    assert out["runA@0.0001"]["surr"]["bias"] == -0.49 and "sep" in out["runA@0.0001"]   # surrogate beside its exact entry


if __name__ == "__main__":
    test_absdelta_bins_every_event(); test_class_metrics_carries_absdelta(); test_tail_cut(); print("ok")

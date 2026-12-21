"""tools/mixed_order_virt_check.py --points (loop_r step 28 rev 5): the squared split orders read from loop_matrix.f,
and the placed points evaluated in chunks that a second run resumes (a failed chunk runs again)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import mixed_order_virt_check as M  # noqa: E402

LOOP_MATRIX = """C      of the following list of couplings (and in this order):
C     ['QCD', 'QED']
      INTEGER SQPLITORDERS(NSQSO,NSO)
      DATA (SQPLITORDERS(  1,I),I=  1,  2) /    6,    0/
      DATA (SQPLITORDERS(  2,I),I=  1,  2) /    4,    2/
      DATA (SQPLITORDERS(  3,I),I=  1,  2) /    2,    4/
"""


def test_split_orders_of(tmp_path):
    (tmp_path / "loop_matrix.f").write_text(LOOP_MATRIX)
    assert M.split_orders_of(str(tmp_path)) == [{"QCD": 6, "QED": 0}, {"QCD": 4, "QED": 2}, {"QCD": 2, "QED": 4}]
    assert M.split_orders_of(str(tmp_path / "none")) == []


def test_eval_points_chunks_resume(tmp_path, monkeypatch):
    pdir = tmp_path / "pts"
    pdir.mkdir()
    n = 2 * M.CHUNK + 5
    np.savez(pdir / "e.npz", p=np.zeros((n, 4, 4)), key=np.array([f"k{i}" for i in range(n)]))
    monkeypatch.setattr(M, "OUT", str(tmp_path / "out"))
    calls, fail = [], {"on": True}

    def fake(st, nm, cfg, ptag, nn, seed, points=None):
        z = np.load(points)
        calls.append(points)
        if fail["on"] and points.endswith("c001.npz"):
            return {"error": "boom"}
        return {"rows": [{"rc": 1, "ans": [[1.0, 2.0, 0.0, 0.0]], "sqrts": 1.0, "ndim": 0, "nsol": 1, "chosen": []}
                         for _ in z["key"]], "keys": list(z["key"]), "split_orders": [], "c2_pred": -1.0}
    monkeypatch.setattr(M, "run_eval", fake)
    monkeypatch.setattr(M, "summarise", lambda tag, res: {})
    builds = {("e", "v4"): {"built": True, "dir": "x"}}
    out = M.eval_points(builds, {"e": {}}, str(pdir), 2)
    assert len(calls) == 3 and out["e"]["errors"][0]["chunk"] == 1 and len(out["e"]["rows"]) == n - M.CHUNK
    fail["on"] = False
    out = M.eval_points(builds, {"e": {}}, str(pdir), 2)
    assert len(calls) == 4 and calls[-1].endswith("c001.npz")          # only the failed chunk ran again
    assert out["e"]["keys"] == [f"k{i}" for i in range(n)] and not out["e"]["errors"]


def test_run_eval_timeout_is_an_error(monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k.get("timeout"))
    monkeypatch.setattr(M.subprocess, "run", boom)
    res = M.run_eval({"dir": "x", "mg5": "y"}, "e", {"pdg_ids": [1, -1], "m_finals": [0.0]}, "default", 0, 0, points="p.npz")
    assert res == {"error": f"timeout after {M.EVAL_TIMEOUT} s"}

"""mimic_measure compute end to end on synthetic pools and reads (13ab78035 crashed in compute on the cluster
before any probe: candidate entries unpacked with the wrong arity)"""
import json, os, sys, types
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis/extrap_explain"))
sys.path.insert(0, ROOT)
import mimic_measure as M


def _pool(path, rng, n, scale=1.0):
    """2 -> 2 massless rows: 4 momenta x 4, 4 pdg, |M|^2 (the pool layout load_rows reads)"""
    c = rng.uniform(-0.9, 0.9, n)
    E = rng.uniform(50, 500, n)
    sn = np.sqrt(1 - c * c)
    mom = np.stack([np.stack([E, 0 * E, 0 * E, E], 1), np.stack([E, 0 * E, 0 * E, -E], 1),
                    np.stack([E, E * sn, 0 * E, E * c], 1), np.stack([E, -E * sn, 0 * E, -E * c], 1)], 1)
    amp = np.exp(scale * c * c + rng.normal(0, 0.3, n))   # the observables see |cos theta| only (t_min)
    np.save(path, np.concatenate([mom.reshape(n, 16), np.ones((n, 4)), amp[:, None]], 1).astype(np.float32))
    return mom, amp


def test_compute_runs(tmp_path):
    rng = np.random.default_rng(0)
    names = {"cA": 1.0, "cB": -1.0, "cC": 0.0}
    for n, sc in names.items():
        _pool(tmp_path / f"{n}.npy", rng, 9000, sc)
    mom, amp = _pool(tmp_path / "probe.npy", rng, 10000, 0.9)
    rd = tmp_path / "reads" / "set"
    rd.mkdir(parents=True)
    t = np.log(amp)
    np.savez(rd / "probe.npz", t=t, q=t + 0.1 * np.cos(np.arange(10000)), logF=np.array([]),
             pool=str(tmp_path / "probe.npy"), pool_row=np.arange(10000))
    interp = {"per_probe": {"hard": {"v4_qn": ["probe"]}}}
    real_open = open
    fake_open = lambda p, *a, **k: (__import__("io").StringIO(json.dumps(interp)) if "interp_read.json" in str(p)
                                    else real_open(p, *a, **k))
    readers = types.SimpleNamespace(find_pool=lambda n, sq, role: str(tmp_path / f"{n}.npy"))
    out = tmp_path / "out.json"
    a = types.SimpleNamespace(group="hard", probes=None, reads=[f"v4_qn={tmp_path / 'reads'}",
                                                                f"v4_pid={tmp_path / 'reads'}"], out=str(out))
    with mock.patch.object(M, "candidates", lambda r: [(n, (100, 1000)) for n in names]), \
            mock.patch.dict(sys.modules, {"analysis.common.readers": readers}), \
            mock.patch("builtins.open", fake_open):
        M.compute(a)
    d = json.load(open(out))
    r = d["probes"]["probe"]
    assert r["P_true"] == "cA" and r["P_true_replicate"] == "cA", r["P_true"]
    assert r["copy"]["P_pred"] == r["P_true_2nd"]
    assert r["v4_qn"]["P_pred"] == "cA" and r["v4_qn"]["D_pred_truth"] < r["v4_qn"]["D_pred_Ppred"]
    s = M.summary(d)
    assert s["n"] == 1 and s["replicate_same_P_true"] == 1
    assert r["cover_Ptrue"] > 0.99, r["cover_Ptrue"]   # probe and candidates share one distribution: every bin shared
    assert s["copy_control_found"] == 1 and s["copy_control_below"] == 1, s   # below: D2(pseudo, P) < D2(true, P)
    M.spec(d, "hard")


if __name__ == "__main__":
    import tempfile, pathlib
    test_compute_runs(pathlib.Path(tempfile.mkdtemp()))
    print("ok")

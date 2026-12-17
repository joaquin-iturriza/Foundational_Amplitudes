"""analysis/extrap_explain/storyline4b.py remote() on a small fixture: two arms' read folders of one g g -> H t t~ and
one u u~ -> Z H H probe, their pools; it must write m per probe, m per sqrt(s_hat) third and the heavy-system mass;
the distributions are dsigma (cold read 4, 2026-12-14): unit truth weights on MadEvent events, the drawn catalog_v4
probes from their MadEvent pool's read (DSIGMA), an e+e- pool mixing two energies as one record per energy, with no sqrt(s_hat) figure."""
import json, os, subprocess, sys, types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "extrap_explain")]


def _pool(path, pdg, masses, n, rng, rs_fix=None):
    """events in the c.o.m. frame: finals with zero total 3-momentum, beams along z; |M|^2 rising with sqrt(s);
    rs_fix: the finals rescaled to these collider energies (an e+e- MadEvent pool), cycled over the events"""
    k = len(masses)
    p3 = rng.normal(0, 300, (n, k, 3))
    p3 -= p3.mean(1, keepdims=True)
    E = np.sqrt((p3 ** 2).sum(-1) + np.asarray(masses) ** 2)
    if rs_fix is not None:   # massive finals: solve for the 3-momentum scale giving each event its energy
        from scipy.optimize import brentq
        tgt = np.resize(np.asarray(rs_fix, float), n)
        for i in range(n):
            f = lambda a: np.sqrt(a * a * (p3[i] ** 2).sum(-1) + np.asarray(masses) ** 2).sum() - tgt[i]
            a = brentq(f, 0, 1e3)
            p3[i] *= a
        E = np.sqrt((p3 ** 2).sum(-1) + np.asarray(masses) ** 2)
    rs = E.sum(1)
    beams = np.zeros((n, 2, 4))
    beams[:, :, 0] = rs[:, None] / 2
    beams[:, 0, 3], beams[:, 1, 3] = rs / 2, -rs / 2
    mom = np.concatenate([beams, np.concatenate([E[..., None], p3], -1)], 1)
    amp = 1e-3 * rs ** 0.5
    rows = np.concatenate([mom.reshape(n, -1), np.tile(pdg, (n, 1)), amp[:, None]], 1)
    np.save(path, rows)
    return amp


def test_remote_fixture(tmp_path, capsys):
    rng = np.random.default_rng(0)
    sc = types.ModuleType("siteconf")
    sc.SCRATCH = str(tmp_path)
    sys.modules["siteconf"] = sc
    import storyline4b as S
    probes = {"v4_gg_httx": ([21, 21, 25, 6, -6], [125, 172.5, 172.5]),
              "v4_uux_hhz": ([2, -2, 25, 25, 23], [125, 125, 91.19])}
    runs = {"qn": "r_qn", "pid": "r_pid"}
    n = 300
    for p, (pdg, ms) in probes.items():
        pool = str(tmp_path / f"{p}_test.npy")
        amp = _pool(pool, pdg, ms, n, rng)
        row = rng.permutation(n)
        for i, r in enumerate(runs.values()):
            d = tmp_path / f"zz_catcase_read_runs_{r}" / "H3"
            d.mkdir(parents=True, exist_ok=True)
            t = np.log(amp[row])
            np.savez(d / f"{p}.npz", t=t, q=t + rng.normal(0, 0.1 * (i + 1), n), logF=np.zeros(0), pool=pool,
                     pool_row=row)
    # the dsigma reads: v4_gg_httx's MadEvent pool pp13_gg_httx, and an e+e- probe whose MadEvent pool mixes energies
    dsig = {"v4_gg_httx": ("pp13_gg_httx", None), "v4_epem_hhvevex": ("ee4_epem_hhvevex", [1000.0, 3000.0])}
    probes["v4_epem_hhvevex"] = ([11, -11, 25, 25, 12, -12], [125, 125, 0, 0])
    for p, (q4, rsf) in dsig.items():
        pdg, ms = probes[p]
        if p not in ("v4_gg_httx",):   # the e+e- probe's own catalog_v4 read too (for m)
            pool = str(tmp_path / f"{p}_test.npy")
            amp = _pool(pool, pdg, ms, n, rng)
            for i, r in enumerate(runs.values()):
                d = tmp_path / f"zz_catcase_read_runs_{r}" / "H2"
                d.mkdir(parents=True, exist_ok=True)
                t = np.log(amp)
                np.savez(d / f"{p}.npz", t=t, q=t + rng.normal(0, 0.1 * (i + 1), n), logF=np.zeros(0), pool=pool,
                         pool_row=np.arange(n))
        pool = str(tmp_path / f"{q4}_test.npy")
        amp = _pool(pool, pdg, ms, n, rng, rsf)
        for i, r in enumerate(runs.values()):
            d = tmp_path / f"zz_s4b_dsigma_{r}"
            d.mkdir(parents=True, exist_ok=True)
            t = np.log(amp)
            np.savez(d / f"{q4}.npz", t=t, q=t + 0.5 * (i + 1), logF=np.zeros(0), pool=pool, pool_row=np.arange(n))
    S.remote(json.dumps(runs), json.dumps({"all": sorted(probes), "draw": sorted(probes)}))
    out = json.loads(capsys.readouterr().out.split("S4B ", 1)[1])
    for p in probes:
        m_qn, m_pid = out["whole"][p]["qn"][0], out["whole"][p]["pid"][0]
        assert 0.05 < m_qn < m_pid < 0.2, (m_qn, m_pid)   # median |N(0, sigma)| = 0.674 sigma
        assert len(out["thirds"][p]["qn"]) == 3 and all(x[0] > 0 for x in out["thirds"][p]["qn"])
        e = out["third_edges"][p]
        assert e[0] < e[1]
    ees = [r for r in out["hists"] if r["probe"] == "v4_epem_hhvevex"]   # one record per collider energy
    assert sorted(r["sqrts"] for r in ees) == [1000.0, 3000.0] and all(r["n_dsigma"] == n // 2 for r in ees), ees
    h = {r["probe"]: r for r in out["hists"]}
    assert h["v4_gg_httx"]["family"] == "tth" and h["v4_uux_hhz"]["family"] == "multih"
    for r in h.values():
        assert {x["arm"] for x in r["msys"]} == set(runs)
        lo = r["msys"][0]["edges"][0]
        m_heavy = 2 * 172.5 if r["family"] == "tth" else 2 * 125
        assert lo >= m_heavy - 1e-6   # the pair's mass is at least the sum of its masses
        for d in r["msys"]:   # unit truth weights: the truth histogram counts events
            assert sum(d["truth"]) == r["n_dsigma"]
    assert h["v4_gg_httx"]["dsigma_pool"].endswith("pp13_gg_httx_test.npy")
    assert h["v4_uux_hhz"]["dsigma_pool"].endswith("v4_uux_hhz_test.npy") and h["v4_uux_hhz"]["n_dsigma"] == n
    # the prediction weight |M|^2_pred/|M|^2_true = e^{q-t}: e^{0.5} for qn, e^{1} for pid on every event
    for k, w in (("qn", np.exp(0.5)), ("pid", np.exp(1.0))):
        d = next(x for x in h["v4_gg_httx"]["msys"] if x["arm"] == k)
        assert abs(sum(d["pred"]) - w * sum(d["truth"])) < 1e-6 * sum(d["pred"])
    ee = h["v4_epem_hhvevex"]
    assert ee["n_dsigma"] == n // 2 and "shat" not in ee and "shat" in h["v4_gg_httx"]
    assert S.dists(ee) == ["msys", "pt_hh", "y_hh"]


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))


def test_print_cmd_args_survive_quote_stripping():
    """replays FA-ccin2p3-6ac46451 (exit 2): the remote command's JSON arguments lost their quotes in the shell and
    split into words; --print-cmd now writes them as base64 (one word each), which arg_json reads back, JSON too"""
    import base64, json, shlex
    import storyline4b as S
    runs = {"qn": "catcase_v4_qn_large_s42", "no_BL": "qnabl_v4_no_BL_large_s42"}
    b = base64.b64encode(json.dumps(runs).encode()).decode()
    words = shlex.split(("python s.py remote --runs " + b).replace("'", ""))
    assert len(words) == 5 and S.arg_json(words[-1]) == runs
    assert S.arg_json(json.dumps(runs)) == runs


def test_ft_remote_reads_best_trial_m(tmp_path, capsys, monkeypatch):
    """step 10: m = median |ln(pred/true)| of the best trial's sigma_stage/preds_test.npz, MSE beside it"""
    import json as _j, numpy as _np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "extrap_explain"))
    import storyline4b as S
    rd = tmp_path / "trial_0001" / "sigma_stage"; rd.mkdir(parents=True)
    t = _np.exp(_np.linspace(0, 5, 101)); q = t * _np.exp(_np.linspace(-0.2, 0.2, 101))
    _np.savez(rd / "preds_test.npz", raw_truth=t, raw_pred=q, pool_row=_np.arange(101))
    cells = tmp_path / "cells.json"
    _j.dump({"s4bft_x": {"site": "ccin2p3", "run_dir": str(tmp_path / "trial_0001")},
             "s4bft_y": {"site": "jeanzay", "run_dir": "/nowhere"}}, open(cells, "w"))
    monkeypatch.setattr(S, "FT_CELLS", str(cells))
    S.ft_remote("ccin2p3")
    o = _j.loads(capsys.readouterr().out.split("S4BFT ", 1)[1])
    assert list(o) == ["s4bft_x"] and abs(o["s4bft_x"]["m"] - 0.1) < 1e-9 and o["s4bft_x"]["n"] == 101

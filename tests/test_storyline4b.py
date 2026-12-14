"""analysis/extrap_explain/storyline4b.py remote() on a small fixture: two arms' read folders of one g g -> H t t~ and
one u u~ -> Z H H probe, their pools; it must write m per probe, m per sqrt(s_hat) third and the heavy-system mass."""
import json, os, subprocess, sys, types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "extrap_explain")]


def _pool(path, pdg, masses, n, rng):
    """events in the c.o.m. frame: finals with zero total 3-momentum, beams along z; |M|^2 rising with sqrt(s)"""
    k = len(masses)
    p3 = rng.normal(0, 300, (n, k, 3))
    p3 -= p3.mean(1, keepdims=True)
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
    S.remote(json.dumps(runs), json.dumps({"all": sorted(probes), "draw": sorted(probes)}))
    out = json.loads(capsys.readouterr().out.split("S4B ", 1)[1])
    for p in probes:
        m_qn, m_pid = out["whole"][p]["qn"][0], out["whole"][p]["pid"][0]
        assert 0.05 < m_qn < m_pid < 0.2, (m_qn, m_pid)   # median |N(0, sigma)| = 0.674 sigma
        assert len(out["thirds"][p]["qn"]) == 3 and all(x[0] > 0 for x in out["thirds"][p]["qn"])
        e = out["third_edges"][p]
        assert e[0] < e[1]
    h = {r["probe"]: r for r in out["hists"]}
    assert h["v4_gg_httx"]["family"] == "tth" and h["v4_uux_hhz"]["family"] == "multih"
    for r in h.values():
        assert {x["arm"] for x in r["msys"]} == set(runs)
        lo = r["msys"][0]["edges"][0]
        m_heavy = 2 * 172.5 if r["family"] == "tth" else 2 * 125
        assert lo >= m_heavy - 1e-6   # the pair's mass is at least the sum of its masses
        assert abs(sum(r["msys"][0]["truth"]) - sum(r["shat"][0]["truth"])) < 1e-6 * sum(r["shat"][0]["truth"])


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))

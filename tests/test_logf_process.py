"""analysis/llm_compare/logf_process.py: MadGraph's alpha_s running, the massive RAMBO weight and the run-card cuts."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "llm_compare"))
import logf_process as L  # noqa: E402


def test_alphas_at_mz_and_running():
    a = L.alphas(np.array([91.188, 1000.0, 10.0]))
    assert abs(a[0] - 0.130) < 1e-12 and a[1] < a[0] < a[2]


def test_two_body_weight_is_flat_phase_space():
    # 2-body flat phase space is proportional to |k| / sqrt(s): the weight over that must not depend on s
    rng = np.random.default_rng(0)
    r = []
    for sq in (200.0, 400.0, 2000.0):
        m1, m2 = 80.419, 91.188
        k = np.sqrt((sq ** 2 - (m1 + m2) ** 2) * (sq ** 2 - (m1 - m2) ** 2)) / (2 * sq)
        pml = L.mg._rambo_massless_batch(np.array([sq]), 2, rng)
        pf = L.mg._rambo_massive_batch(np.array([sq]), [m1, m2], pml)
        kk = np.sqrt((pf[:, :, 1:] ** 2).sum(-1)); E = pf[:, :, 0]
        lmf = np.log(kk.sum(1) / sq) + np.log(kk / E).sum(1) + np.log(sq) - np.log((kk ** 2 / E).sum(1))
        r.append(float(lmf[0] - np.log(k / sq)))
    assert np.ptp(r) < 1e-9, r


def test_cuts_jet_pt_and_dr():
    # two gluons back to back at pT 20 pass; at pT 5 fail; two photons 0.1 apart in phi fail Delta R
    def ev(pt, dphi):
        P = np.zeros((1, 4, 4))
        P[0, 2] = [pt, pt, 0, 0]; P[0, 3] = [pt, pt * np.cos(dphi), pt * np.sin(dphi), 0]
        return P
    assert L.pass_cuts(ev(20, np.pi), np.zeros(1), [2, -2, 21, 21])[0]
    assert not L.pass_cuts(ev(5, np.pi), np.zeros(1), [2, -2, 21, 21])[0]
    assert not L.pass_cuts(ev(20, 0.1), np.zeros(1), [2, -2, 22, 22])[0]
    assert L.pass_cuts(ev(20, 0.1), np.zeros(1), [2, -2, 23, 23])[0]      # W, Z, t, H uncut


def test_resid_shifts_E_by_rhat_only(tmp_path=None):
    # step 33: E becomes E_meas + r_hat and level_p follows it; one network seed keeps the test short
    import json, pathlib, tempfile, types
    tmp_path = tmp_path or pathlib.Path(tempfile.mkdtemp())
    src = os.path.join(os.path.dirname(L.__file__), "data", "logf_process.json")
    rh = {}
    for kin in (False, True):   # step 34 (--kin): the same shift with the kinematic descriptors added
        out = str(tmp_path / f"r{kin}.json")
        L.cmd_resid(types.SimpleNamespace(emeas=src, seeds=1, out=out, kin=kin))
        J, R = json.load(open(src))["processes"], json.load(open(out))
        n = "dc_bbx_hhh"
        p = R["processes"][n]
        assert p["E_meas"] == J[n]["E"] and abs(p["E"] - J[n]["E"] - p["r_hat"]) < 1e-12
        assert abs(p["level_p"] - (J[n]["level"] - J[n]["m2000"] + p["E"])) < 1e-12
        assert len(R["resid"]["cf_r"]) == 1352 and R["resid"]["D1_median_abs_r_train"] > 0 and R["resid"]["kin"] == kin
        rh[kin] = p["r_hat"]
    assert rh[False] != rh[True]   # the descriptors reach the network


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f(); print(f.__name__, "ok")

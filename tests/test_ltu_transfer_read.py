# self-check of transfer_read.py read/plot on synthetic runs (no site access)
import sys, os, json, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "loop_transfer_uudd"))


def test_read_and_plot_synthetic():
    import transfer_read as T
    tmp = tempfile.mkdtemp(); T.NPZ = tmp + "/x.npz"; T.OUT = tmp + "/x.json"; T.FIG = tmp + "/figs"
    T.best = lambda s: ("trial_0001", 0.1)
    rng = np.random.default_rng(0); have = {}
    n = 500
    for p in T.PROBES:
        E = rng.uniform(360, 1000, n) / 2
        c = rng.uniform(-1, 1, n); m = 172.5 if p == "gg_ttbar_nlo" else 0
        pf = np.sqrt(np.maximum(E**2 - m**2, 0)); sn = np.sqrt(1 - c**2)
        mom = np.zeros((n, 3, 4)); mom[:, 0] = np.c_[E, 0*E, 0*E, E]; mom[:, 1] = np.c_[E, 0*E, 0*E, -E]
        mom[:, 2] = np.c_[E, pf*sn, 0*E, pf*c]
        for a, err in zip(T.ARMS, (0.3, 0.2, 0.1, 0.05)):
            for k in T.KS:
                for sfx in list(T.SEEDS.values()) + list(T.PSEEDS.values()):
                    t = f"{T.FAM}{a}_{p}_d{k}__trial_0001{sfx}"
                    vt = rng.normal(1, 1, n); b = rng.uniform(1, 2, n)
                    have[f"{t}/vt"] = vt; have[f"{t}/vp"] = vt * np.exp(rng.normal(0, err / k, n))
                    have[f"{t}/born"] = b; have[f"{t}/mom"] = mom; have[f"{t}/raw"] = np.array("V")
    t0 = next(k[:-3] for k in have if k.endswith("/vt"))
    have[f"{t0}/truth_kind"] = np.array("exact")   # one exact-truth tag beside rebuilt ones (no key): read, not refused
    np.savez(T.NPZ, **have)
    T.read(); r = json.load(open(T.OUT))
    assert r["truth_kinds"] == ["exact", "rebuilt"], r["truth_kinds"]
    s, ks = T.kin(mom)
    assert np.allclose(ks, c) and np.allclose(s, 2 * E)
    assert r["comparisons"]["uubar_ZZ_nlo: ftTL over ftT"]["answer"] in ("YES", "between", "NO")
    assert r["cells"]["uubar_ZZ_nlo/ftT/d4"]["saving_vs_scratch"] is None or r["cells"]["uubar_ZZ_nlo/ftT/d4"]["saving_vs_scratch"] > 0
    T.plot(); print(sorted(os.listdir(T.FIG))[:6], len(os.listdir(T.FIG)))


def test_matched_floored_rows_need_rebuilt():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "loop_r"))
    import matched
    tmp = tempfile.mkdtemp(); f = tmp + "/z.npz"
    np.savez(f, **{"a/floored": np.array([True, False]), "b/floored": np.array([False, False]), "b/truth_kind": np.array("exact")})
    z = np.load(f)
    assert matched.floored_rows(z, "a").tolist() == [True, False]
    try:
        matched.floored_rows(z, "b")
    except AssertionError as e:
        assert "rebuilt" in str(e)
    else:
        raise AssertionError("an exact-truth read's floored mask was taken")


if __name__ == "__main__":
    test_read_and_plot_synthetic()

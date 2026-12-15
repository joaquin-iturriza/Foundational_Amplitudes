"""mimic_measure compute end to end on synthetic pools and reads (13ab78035 crashed in compute on the cluster
before any probe: candidate entries unpacked with the wrong arity)"""
import contextlib, io, json, os, sys, types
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


import pytest


@pytest.mark.parametrize("reweight", [True, False])
def test_compute_runs(tmp_path, reweight):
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
                                                                f"v4_pid={tmp_path / 'reads'}"], out=str(out),
                              reweight=reweight)
    with mock.patch.object(M, "candidates", lambda r: [(n, (100, 1000)) for n in names]), \
            mock.patch.dict(sys.modules, {"analysis.common.readers": readers}), \
            mock.patch("builtins.open", fake_open):
        M.compute(a)
    d = json.load(open(out))
    r = d["probes"]["probe"]
    assert r["P_true"] == "cA" and r["P_true_replicate"] == "cA", r["P_true"]
    assert r["copy"]["P_pred"] == r["P_true_2nd"]
    assert r["v4_qn"]["P_pred"] == "cA" and r["v4_qn"]["D_pred_truth"] < r["v4_qn"]["D_pred_Ppred"]
    s = M.summary({"hard": d})
    assert s["n"] == 1 and d["reweighted"] == reweight
    assert r["cover_Ptrue"] > 0.99, r["cover_Ptrue"]   # probe and candidates share one distribution: every bin shared
    assert s["copy_control_found"] == 1, s
    M.outcome(r, "v4_qn")
    if reweight:   # scaling at F = 1 is compute's reweighted truth ranking (same split, halves, bins and reweighting)
        b = types.SimpleNamespace(reads=a.reads, probes=["probe"], out=str(tmp_path / "sc.json"), part=0, parts=1)
        with mock.patch.object(M, "candidates", lambda r: [(n, (100, 1000)) for n in names]), \
                mock.patch.dict(sys.modules, {"analysis.common.readers": readers}), \
                mock.patch("builtins.open", fake_open):
            M.scaling(b)
        sc = json.load(open(tmp_path / "sc.json"))["probes"]["probe"]["F"]
        assert set(sc) == {str(f) for f in M.SCALE_FRACS}
        sx = json.load(open(tmp_path / "sc.json"))["probes"]["probe"]["compute"]
        # scaling's compute-measure record is compute's reweighted truth ranking (same split, halves, bins, NMIN)
        assert sx["P_true"] == r["P_true"] and sx["P_true_replicate"] == r["P_true_replicate"]
        assert abs(sx["resolution"] - r["resolution"]) < 1e-12, (sx, r["resolution"])
        assert all(v["n_top1_finite"] == 3 for v in sc.values()), sc   # every candidate finite at every F
        nm = json.load(open(tmp_path / "sc.json"))["names"]   # each F's whole ranking, its head the closest
        assert all(sorted(v["rank"]) == list(range(len(nm))) and nm[v["rank"][0]] == v["P_true"]
                   and nm[v["rank_replicate"][0]] == v["P_true_replicate"] for v in sc.values()), sc
        assert M.scaling_summary({"probe": {"F": sc}})["n_probes"] == 1


def test_stageb_compute(tmp_path):
    """step 8 B3 (design-review FIX 2026-12-13, points 1 and 4): a factor-1 probe reproduces compute exactly; a grown
    probe reads its stored test + mimicB events and every candidate at its own factor (stored val + mimicB, cut to F x)"""
    rng = np.random.default_rng(1)
    names = {"cA": 1.0, "cB": -1.0, "cC": 0.0}
    for n, sc in names.items():
        _pool(tmp_path / f"{n}.npy", rng, 9000, sc)
        _pool(tmp_path / f"{n}_mimicB.npy", rng, 9000 * (3 if n == "cA" else 1), sc)   # cA grown further for another probe
    mom, amp = _pool(tmp_path / "probe.npy", rng, 10000, 0.9)
    gm, ga = _pool(tmp_path / "probe_mimicB.npy", rng, 10000, 0.9)
    for d, pool, a_ in (("reads", "probe.npy", amp), ("grown", "probe_mimicB.npy", ga)):
        (tmp_path / d / "set").mkdir(parents=True)
        t = np.log(a_)
        np.savez(tmp_path / d / "set" / "probe.npz", t=t, q=t + 0.1, logF=np.array([]), pool=str(tmp_path / pool),
                 pool_row=np.arange(len(a_)))
    interp = {"per_probe": {"hard": {"v4_qn": ["probe"]}}}
    real_open = open
    fake_open = lambda p, *a, **k: (__import__("io").StringIO(json.dumps(interp)) if "interp_read.json" in str(p)
                                    else real_open(p, *a, **k))
    found = []
    def find_pool(n, sq, role, tag=None):
        found.append((n, role, tag))
        return str(tmp_path / (f"{n}_{tag}.npy" if tag else f"{n}.npy"))
    readers = types.SimpleNamespace(find_pool=find_pool)
    res = {}
    for F in (1.0, 2.0):
        json.dump({"probe": F}, open(tmp_path / "fac.json", "w"))
        a = types.SimpleNamespace(group="hard", probes=None, reweight=True, out=str(tmp_path / f"o{F}.json"),
                                  reads=[f"v4_qn={tmp_path / 'reads'}", f"v4_pid={tmp_path / 'reads'}"],
                                  grow_factors=str(tmp_path / "fac.json"),
                                  grow_reads=[f"v4_qn={tmp_path / 'grown'}", f"v4_pid={tmp_path / 'grown'}"])
        with mock.patch.object(M, "candidates", lambda r: [(n, (100, 1000)) for n in names]), \
                mock.patch.object(M, "stageb_ntrain", lambda: {"probe": 10000}), \
                mock.patch.dict(sys.modules, {"analysis.common.readers": readers}), \
                mock.patch("builtins.open", fake_open):
            M.compute(a)
        res[F] = json.load(open(a.out))["probes"]["probe"]
    # a B2 read capped below the grown pool (zero_shot_parent's default --eval-subsample 2000) is refused
    with mock.patch.object(M, "candidates", lambda r: [(n, (100, 1000)) for n in names]), \
            mock.patch.object(M, "stageb_ntrain", lambda: {"probe": 12000}), \
            mock.patch.dict(sys.modules, {"analysis.common.readers": readers}), \
            mock.patch("builtins.open", fake_open), pytest.raises(AssertionError, match="grown events"):
        M.compute(a)
    a0 = types.SimpleNamespace(group="hard", probes=None, reweight=True, out=str(tmp_path / "o0.json"),
                               reads=[f"v4_qn={tmp_path / 'reads'}", f"v4_pid={tmp_path / 'reads'}"])
    with mock.patch.object(M, "candidates", lambda r: [(n, (100, 1000)) for n in names]), \
            mock.patch.dict(sys.modules, {"analysis.common.readers": readers}), \
            mock.patch("builtins.open", fake_open):
        M.compute(a0)
    r0 = json.load(open(a0.out))["probes"]["probe"]
    assert ("cA", "train", M.STAGEB_TAG) in found                    # the grown candidate pool is the tagged one
    assert res[1.0]["true"] == r0["true"] and res[1.0]["resolution"] == r0["resolution"]   # F = 1: stage A exactly
    g = res[2.0]
    assert g["factor"] == 2.0 and g["n_events"] == 20000 and sum(g["n_fit"]) == sum(r0["n_fit"]) + 10000
    assert g["P_true"] == "cA" and g["P_true_replicate"] == "cA"
    gap = g["D_true_2nd"] - g["D_true_Ptrue"]
    print("B3 fixture F=2:", {k: g[k] for k in ("P_true", "P_true_replicate", "resolution")}, "gap", round(gap, 4))
    assert np.isfinite(g["resolution"]) and gap > 0


def test_stageb_read_role():
    """B2 (FIX point 4): a stage-B probe entry (n_val = n_test = 0, store_tag) read with --split val is served from its
    train role, the mimicB pool, with all its events (rebuild_run.stand_in_role, the EE4 route)"""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from rebuild_run import stand_in_role
    counts = {"p": {"train": 12000, "val": 0, "test": 0}}
    assert stand_in_role(counts, "p", "val", "val") == ("train", 12000)
    assert stand_in_role(counts, "p", "train", "val") == ("train", 12000)


def test_scaling_fit():
    """spread falling as N^-1/2 is read back as beta 0.5 and N_need = N1 (spread/gap)^2; a flat one as no gain"""
    F = {str(f): {"n_fit_half": int(4000 * f), "resolution": 0.2 * f ** -0.5, "gap": 0.1, "P_true": "a",
                  "P_true_replicate": "a"} for f in M.SCALE_FRACS}
    r = M.scaling_fit({"F": F})
    assert abs(r["beta"] - 0.5) < 1e-6 and abs(r["n_need"] - 4000 * 4) < 1e-3, r
    flat = {k: dict(v, resolution=0.2) for k, v in F.items()}
    assert M.scaling_fit({"F": flat})["n_need"] == float("inf")
    # a barely falling spread far above a tiny gap overflowed a float power (stage A readout, 2026-12-08): inf
    slow = {k: dict(v, resolution=0.2 * float(k) ** -0.001, gap=1e-6) for k, v in F.items()}
    assert M.scaling_fit({"F": slow})["n_need"] == float("inf")
    s = M.scaling_summary({"p%d" % i: {"F": F} for i in range(5)} | {"q": {"F": {k: dict(v, resolution=float("inf"))
                                                                                 for k, v in F.items()}}})
    assert s["more_events_sharpen"] and s["not_fitted"] == ["q"] and s["n_fitted"] == 5, s


def test_sets_of():
    """D918: the set replaces the single closest; overlap and the copy outcome read from the stored distances"""
    v = {"P_true_replicate": "b", "m": {"D_pred_Ppred_rep_bins": 0.1, "D_pred_truth_rep": 0.5, "resolution": 0.2,
                                        "P_pred_replicate": "c"}}
    r = M.sets_of(v, {"S_true": ["a", "b"], "m": ["b", "c"]}, "m")
    assert r == {"outcome": "pretraining", "overlap": True, "n_true": 2, "n_pred": 2, "rep_true_in": True,
                 "rep_pred_in": True}, r
    v["m"]["D_pred_truth_rep"] = 0.25
    r = M.sets_of(v, {"S_true": ["a"], "m": None}, "m")
    assert r["outcome"] == "undecided" and r["overlap"] is None and not r["rep_true_in"], r


def test_near_set():
    """D918's set rule: inf candidates out, a tie at the edge in, undefined spread or no finite candidate -> None"""
    n = ["a", "b", "c", "d"]
    assert M.near_set(n, [0.3, 0.4, float("inf"), 0.5], 0.1) == ["a", "b"]
    assert M.near_set(n, [0.3, 0.4, float("inf"), 0.5], float("inf")) is None
    assert M.near_set(n, [float("inf")] * 4, 0.1) is None


def test_chance_overlap():
    """each prediction set against the other probes' truth sets: disjoint sets give 0, identical ones 1 each"""
    assert M.chance_overlap([(["a"], ["a"]), (["b"], ["b"])]) == (0.0, 0.0)
    assert M.chance_overlap([(["a"], ["a"]), (["a"], ["a"]), (None, ["a"])]) == (2.0, 0.0)


def test_null_copy():
    """inf noise (edge bin one half fills) or undefined spread: no null (None), never a false copy"""
    assert M.null_copy(float("inf"), [0.1, 0.2], 0.05) is None
    assert M.null_copy(0.3, [0.1, float("inf")], float("inf")) is None
    assert M.null_copy(0.3, [0.1, float("inf")], 0.05) is True and M.null_copy(0.12, [0.1], 0.05) is False


def test_stageb_need():
    """stage B keeps the probes within the factor cap and sizes each candidate at its largest probe's factor"""
    from analysis.extrap_explain.mimic_measure import stageb_need
    per = {"a": {"n_need": 9000, "n1": 4500}, "b": {"n_need": float("inf"), "n1": 4500},
           "c": {"n_need": 90000, "n1": 4500}, "d": {"n_need": 18000, "n1": 4500}}
    probes, cands = stageb_need(per, {"a": ["x", "y"], "d": ["y"]}, 5)
    assert probes == {"a": 2.0, "d": 4.0} and cands == {"x": 2.0, "y": 4.0}


def test_stageb_entries(tmp_path=None):
    """an entry takes its recipe's sampling, loses the load-time default share, becomes a tagged train pool"""
    import pathlib, tempfile, yaml
    from analysis.extrap_explain.mimic_measure import stageb_entries
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    (d / "a.yaml").write_text(yaml.safe_dump({"sampling": {"mode": "mixture", "f_fwd": 0.15}, "processes": [
        {"name": "x", "sqrts": [10, 6000], "n_train": 100000, "n_val": 10000, "n_test": 10000,
         "sampling": {"f_default": 0.25, "default_source": "dsh_x"}}]}))
    (d / "b.yaml").write_text(yaml.safe_dump({"processes": [{"name": "x", "sqrts": [1, 2]}, {"name": "y", "sqrts": [3, 4]}]}))
    e = stageb_entries({"x": 12345.6, "y": 1000}, [str(d / "a.yaml"), str(d / "b.yaml")])
    assert e[0] == {"name": "x", "sqrts": [10, 6000], "sampling": {"mode": "mixture", "f_fwd": 0.15},
                    "n_train": 13000, "n_val": 0, "n_test": 0, "store_tag": "mimicB"}, e[0]
    assert e[1]["name"] == "y" and e[1]["sqrts"] == [3, 4] and "sampling" not in e[1] and e[1]["n_train"] == 1000
    try:
        stageb_entries({"z": 1}, [str(d / "a.yaml")])
        raise AssertionError("a pool with no recipe entry must be refused")
    except AssertionError as err:
        assert "no generating recipe entry" in str(err)


if __name__ == "__main__":
    import tempfile, pathlib
    test_scaling_fit()
    test_sets_of()
    test_near_set()
    test_chance_overlap()
    test_null_copy()
    test_stageb_need()
    test_stageb_entries()
    for rw in (True, False):
        test_compute_runs(pathlib.Path(tempfile.mkdtemp()), rw)
    print("ok")


def test_stageb_contain(tmp_path, monkeypatch):
    """step 8 FIX (1): the list length at F that holds F = 1's closest and runner-up, from stage A's whole rankings"""
    rec = {"F": {"1.0": {"rank": [3, 1, 0, 2], "rank_replicate": [1, 3, 2, 0]},
                 "0.5": {"rank": [1, 0, 3, 2], "rank_replicate": [1, 3, 0, 2]},
                 "0.125": {"rank": [0, 2, 1, 3], "rank_replicate": [2, 0, 3, 1]}}}
    json.dump({"names": list("abcd"), "probes": {"p": rec}}, open(tmp_path / "mimic_scaling_0of1.json", "w"))
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(M.STAGEB_CONTAIN_SRC, {})
    need = json.loads(buf.getvalue().split("MIMICCONTAIN ", 1)[1])
    # F = 1/2: truth half 3 at rank 2, 1 at 0 -> 3; replicate 1 at 0, 3 at 1 -> 2. F = 1/8: 3 at 3 -> 4; 1 at 3 -> 4
    assert need == {"p": {"0.5": [3, 2], "0.125": [4, 4]}}, need
    c = M.contain_counts(need, Ks=(2, 3, 4))
    assert c["0.5"]["held"] == {2: 0, 3: 1, 4: 1} and c["0.125"]["held"] == {2: 0, 3: 0, 4: 1}, c

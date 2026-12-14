"""The KIT hard phase-space benchmark loader (tools/kit_hardps.py) and the float64 model path (training.dtype=float64).

CPU only, on a small file in the benchmark's layout written here (no KIT data needed): e+e- -> u u~ g with a deep
collinear stratum at y = s_ug / s ~ 1e-7, and e+e- -> t t~ with a Born and an alpha_s-carrying one-loop target.
    python tests/test_kit_hardps.py
Checks
  1. pools: roles, sizes, the hard variant, val disjoint from train, the beams reordered to (e-, e+), the one-loop
     target stripped by alpha_s / 2 pi and its order vector [1, 0, 0, 2];
  2. a recipe run with training.dtype=float64: the network's momenta are float64, the deep stratum's s_ug / s read back
     from them matches the file's to 1e-6 relative (float32 momenta miss it by percents at y = 3e-7: the reason for the path), every
     module's floating output in the forward pass is float64, and the attention isolates events (a second event in the
     batch does not change the first's prediction).
"""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import json
import os
import re
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

P_EPLUS = {"pdg": -11, "Q": 1, "spin": 0.5, "mass": 0.0, "T3": 0.5, "B": 0, "L": -1, "color": 1, "C2": 0}
P_EMINUS = {"pdg": 11, "Q": -1, "spin": 0.5, "mass": 0.0, "T3": -0.5, "B": 0, "L": 1, "color": 1, "C2": 0}


def _q(pdg, mass):
    return {"pdg": pdg, "Q": 2 / 3 * np.sign(pdg), "spin": 0.5, "mass": mass, "T3": 0.5 * np.sign(pdg),
            "B": np.sign(pdg) / 3, "L": 0, "color": 3, "C2": 4 / 3}


G = {"pdg": 21, "Q": 0, "spin": 1.0, "mass": 0.0, "T3": 0, "B": 0, "L": 0, "color": 8, "C2": 3}


def _beams(n, sqrts):
    e = np.full(n, sqrts / 2)
    z = np.zeros(n)
    return np.stack([e, z, z, e], -1), np.stack([e, z, z, -e], -1)       # e+ along +z, e-


def _rot(v, rng):
    """v (n, 3) rotated by a random rotation per event"""
    q = rng.normal(size=(len(v), 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
    return np.einsum("nij,nj->ni", R, v)


def uug_events(n, rng, y=None, sqrts=1000.0):
    """massless u u~ g at fixed sqrt(s): the u along a random axis with energy fraction x1, the g at angle theta to it
    (y = s_ug / s set exactly when given, via 1 - cos theta), the u~ balancing. Float64."""
    ep, em = _beams(n, sqrts)
    E = sqrts / 2
    if y is None:
        x1 = rng.uniform(0.3, 0.7, n); x3 = rng.uniform(0.3, 0.7, n)
        x2 = 2 - x1 - x3
        ok = (x2 < 1) & (x2 > 0)
        x1, x3 = np.where(ok, x1, 0.6), np.where(ok, x3, 0.6)
        x2 = 2 - x1 - x3
        cos13 = 1 - 2 * (1 - x2) / (x1 * x3)
    else:
        x1 = np.full(n, 0.5); x3 = np.full(n, 0.4)
        # s_13 = 2 E1 E3 (1 - cos) = y s  ->  1 - cos = 2 y / (x1 x3)
        cos13 = 1 - 2 * y / (x1 * x3)
    th = np.arccos(np.clip(cos13, -1, 1))
    E1, E3 = x1 * E, x3 * E
    p1 = np.stack([np.zeros(n), np.zeros(n), E1], -1)
    p3 = np.stack([E3 * np.sin(th), np.zeros(n), E3 * np.cos(th)], -1)
    p2 = -(p1 + p3)
    # one common rotation per event: rotate the three with the same draw
    seed = int(rng.integers(1 << 30))
    v = [_rot(p, np.random.default_rng(seed)) for p in (p1, p2, p3)]
    E2 = np.linalg.norm(v[1], axis=1)
    fin = [np.concatenate([E1[:, None], v[0]], 1), np.concatenate([E2[:, None], v[1]], 1),
           np.concatenate([E3[:, None], v[2]], 1)]
    return np.stack([ep, em] + fin, 1)


def _mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def write_uug(path, rng):
    import h5py
    meta = {"process": "e+ e- -> u u~ g", "particles": [P_EPLUS, P_EMINUS, _q(2, 0.0), _q(-2, 0.0), G],
            "targets": {"me2": {"n_loops": 0, "alpha_s_power": 1, "alpha_power": 2}},
            "alpha_s": 0.118, "alpha_inv": 132.507, "sqrts": 1000.0}
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps(meta)
        for split, st, n, y in [("bulk_train", "bulk", 600, None), ("bulk_test", "bulk", 200, None),
                                ("hard_train", "coll_y_1e-07_1e-06", 50, 3e-7),
                                ("hard_test", "coll_y_1e-07_1e-06", 100, 3e-7)]:
            mom = uug_events(n, rng, y)
            s = 2 * _mdot(mom[:, 0], mom[:, 1])
            s13, s23 = 2 * _mdot(mom[:, 2], mom[:, 4]), 2 * _mdot(mom[:, 3], mom[:, 4])
            me2 = 1e-3 * s / s13 * s / s23 * 1e-2
            g = f.create_group(f"{split}/{st}")
            g["momenta"] = mom
            g["me2"] = me2
            g["log10_me2"] = np.log10(me2)
            g["singular_var"] = s13 / s if y is not None else np.minimum(s13, s23) / s


def write_tt(path, rng):
    import h5py
    top = _q(6, 173.0)
    meta = {"process": "e+ e- -> t t~", "particles": [P_EPLUS, P_EMINUS, top, dict(_q(-6, 173.0))],
            "targets": {"born": {"n_loops": 0, "alpha_s_power": 0, "alpha_power": 2},
                        "virt_finite": {"n_loops": 1, "alpha_s_power": 1, "alpha_power": 2}},
            "alpha_s": 0.118, "alpha_inv": 132.507}
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps(meta)
        for split, n in [("bulk_train", 300), ("bulk_test", 100)]:
            rs = rng.uniform(400, 1500, n)
            ep, em = _beams(n, 1.0)
            ep, em = ep * rs[:, None], em * rs[:, None]
            k = np.sqrt((rs / 2) ** 2 - 173.0 ** 2)
            d = _rot(np.stack([np.zeros(n), np.zeros(n), k], -1), rng)
            t = np.concatenate([rs[:, None] / 2, d], 1)
            tb = np.concatenate([rs[:, None] / 2, -d], 1)
            mom = np.stack([ep, em, t, tb], 1)
            born = 1e-2 * (1 + (d[:, 2] / k) ** 2)
            virt = 0.118 / (2 * np.pi) * born * 3.0
            g = f.create_group(f"{split}/bulk")
            g["momenta"] = mom
            g["born"] = born; g["virt_finite"] = virt
            g["log10_abs_born"] = np.log10(born); g["log10_abs_virt_finite"] = np.log10(virt)


def section1_pools(d):
    import datagen
    import mg5_pipeline_final as mg
    from tools import kit_hardps as kh
    assert kh.parse("kit_ee_tt__virt_finite") == ("ee_tt", "virt_finite", None)
    assert kh.parse("kit_ee_uug__me2__hard") == ("ee_uug", "me2", "hard")
    cfg = mg.register_kit("kit_ee_tt__virt_finite")
    assert mg.order_vector(cfg) == [1, 0, 0, 2], mg.order_vector(cfg)
    assert cfg["pdg_ids"] == [11, -11, 6, -6] and cfg["m_finals"] == [173.0, 173.0]
    assert mg.order_vector(mg.register_kit("kit_ee_uug__me2")) == [0, 0, 1, 2]

    p = datagen.ensure_dataset("kit_ee_tt__virt_finite", 353, 1739, 200, role="train", seed=42, require_cache=True)
    rows = np.load(p)
    assert rows.dtype == np.float64 and rows.shape == (200, 21), rows.shape
    import h5py
    with h5py.File(os.path.join(d, "ee_tt.h5")) as f:
        raw = f["bulk_train/bulk/virt_finite"][:200]
        mom = f["bulk_train/bulk/momenta"][:200]
    assert np.allclose(rows[:, -1], raw / (0.118 / (2 * np.pi)), rtol=1e-14), "the one-loop target is not stripped"
    assert np.array_equal(rows[:, :4], mom[:, 1]) and np.array_equal(rows[:, 4:8], mom[:, 0]), "beams not (e-, e+)"
    assert list(rows[0, 16:20]) == [11, -11, 6, -6]
    # the second call is a cache hit (the recipe sidecar's id)
    assert datagen.ensure_dataset("kit_ee_tt__virt_finite", 353, 1739, 200, role="train", seed=42,
                                  require_cache=True) == p

    tr = np.load(datagen.ensure_dataset("kit_ee_uug__me2", 1000, 1000, 500, role="train", seed=42))
    va = np.load(datagen.ensure_dataset("kit_ee_uug__me2", 1000, 1000, 100, role="val", seed=42))
    te = np.load(datagen.ensure_dataset("kit_ee_uug__me2", 1000, 1000, 200, role="test", seed=42))
    hb = np.load(datagen.ensure_dataset("kit_ee_uug__me2__hard", 1000, 1000, 500, role="train", seed=42))
    hv = np.load(datagen.ensure_dataset("kit_ee_uug__me2__hard", 1000, 1000, 100, role="val", seed=42))
    # the one hard_train stratum of 50: its first 45 train, its last 5 validation (kh.HARD_VAL_FRAC)
    assert tr.shape[0] == 500 and va.shape[0] == 100 and te.shape[0] == 200 and hb.shape[0] == 545, hb.shape
    assert np.array_equal(hb[:500], tr), "the hard variant's bulk part differs"
    # the per-event alpha_s sidecar data.target_physics_orders reads (the file's fixed 0.118), on every pool
    _p = datagen.ensure_dataset("kit_ee_uug__me2", 1000, 1000, 500, role="train", seed=42)
    _a = np.load(_p[:-len(".npy")] + ".alphas.npy")
    assert _a.shape == (500,) and np.allclose(_a, 0.118), _a[:3]
    assert hv.shape[0] == 105 and np.array_equal(hv[:100], va), "the hard variant's val is bulk val + 5 hard"
    assert not (set(map(tuple, hv[100:, :20])) & set(map(tuple, hb[500:, :20]))), "hard val overlaps hard train"
    assert "_n500_" in os.path.basename(datagen.ensure_dataset("kit_ee_uug__me2", 1000, 1000, 500, role="train",
                                                                seed=42)), "the pool name lacks its event count"
    try:
        mg.register_recipe_processes([{"name": "kit_ee_uug__me2", "n_train": 550, "n_val": 100}])
        raise AssertionError("an overlapping train/val layout was accepted")
    except AssertionError as e:
        assert "overlap" in str(e), e
    trs, vas = {r.tobytes() for r in tr}, {r.tobytes() for r in va}
    assert not trs & vas, "val shares events with train"
    # __valtest (all of bulk_train trains): val is bulk_test's last n_val, test its first n_test, never overlapping
    vt = np.load(datagen.ensure_dataset("kit_ee_uug__me2__valtest", 1000, 1000, 600, role="train", seed=42))
    vv = np.load(datagen.ensure_dataset("kit_ee_uug__me2__valtest", 1000, 1000, 50, role="val", seed=42))
    te_all = np.load(datagen.ensure_dataset("kit_ee_uug__me2", 1000, 1000, 200, role="test", seed=42))
    assert vt.shape[0] == 600 and np.array_equal(vt[:500], tr), "valtest train is not bulk_train's first n"
    assert np.array_equal(vv, te_all[150:]), "valtest val is not bulk_test's last n_val"
    mg.register_recipe_processes([{"name": "kit_ee_uug__me2__valtest", "n_train": 600, "n_val": 50, "n_test": 150}])
    try:
        mg.register_recipe_processes([{"name": "kit_ee_uug__me2__valtest", "n_train": 600, "n_val": 50, "n_test": 160}])
        raise AssertionError("an overlapping test/val layout was accepted")
    except AssertionError as e:
        assert "overlap" in str(e), e
    print("section 1: pools (roles, hard and valtest variants, val disjoint, beams, alpha_s stripping, order vectors) OK")


def _cfg(out, recipe, dtype):
    from hydra import compose, initialize_config_dir
    ov = ["data.source=recipes", f"data.processes_file={recipe}", "model=lloca", f"run_dir={out}",
          "data.require_cache=true", "data.use_PIDs=false", "data.offshell_per_event=false",
          "data.internal_mass_scalars=false", "data.coupling_scalars=false", "model.use_diagrams=false",
          "training.sign_head=false", "data.preprocess_per_dataset=true", "data.eval_subsample=null",
          "training.batchsize=64", "evaluation.batchsize=64", "training.num_workers=0", f"training.dtype={dtype}",
          "model.net.num_blocks=2", "model.net.num_heads=2", "seed=7"]
    with initialize_config_dir(config_dir=os.path.join(ROOT, "config"), version_base=None):
        return compose("amplitudes", overrides=ov)


def _build(cfg):
    from experiment import AmplitudeExperiment
    torch.set_default_dtype(torch.float64 if cfg.training.dtype == "float64" else torch.float32)
    exp = AmplitudeExperiment(cfg)
    exp._init(); exp.init_physics(); exp.init_geometric_algebra()
    exp.init_data(); exp._init_dataloader(); exp.init_model()
    return exp


def _deep_y(exp, n_test):
    """s_ug / s of the test role's events, from the momenta the network reads (times the momentum scale)"""
    off = np.asarray(exp.offsets)
    idx = np.asarray(exp._split_indices["test"])
    out = []
    for i in idx[:n_test]:
        a, b = off[i]
        p = np.asarray(exp.particles_flat[a:b], dtype=np.float64) * float(exp.mom_div)
        s = _mdot(p[0] + p[1], p[0] + p[1])
        out.append(2 * _mdot(p[2], p[4]) / s)
    return np.asarray(out)


def section2_float64(d, tmp):
    import yaml
    from tools import kit_hardps as kh
    import h5py
    # the deep stratum as the test role: a recipe whose test pool is that stratum (what tools/kit_predict.py does)
    recipe = os.path.join(tmp, "kit_uug.yaml")
    yaml.safe_dump({"processes": [{"name": "kit_ee_uug__me2", "sqrts": [1000, 1000],
                                   "n_train": 400, "n_val": 100, "n_test": 100}]}, open(recipe, "w"))
    deep = kh.stratum_rows("ee_uug", "me2", "hard_test", "coll_y_1e-07_1e-06")
    with h5py.File(os.path.join(d, "ee_uug.h5")) as f:
        y_true = f["hard_test/coll_y_1e-07_1e-06/singular_var"][:]
    import datagen
    real = datagen.ensure_split_set
    deep_path = os.path.join(tmp, "deep_test.npy")
    np.save(deep_path, deep)
    np.save(deep_path[:-len(".npy")] + ".alphas.npy", np.full(deep.shape[0], 0.118))   # the sidecar every pool carries

    def split(specs, role, seed, dest_dir=None, require_cache=False):
        return {"kit_ee_uug__me2": deep_path} if role == "test" else real(specs, role=role, seed=seed,
                                                                          dest_dir=dest_dir,
                                                                          require_cache=require_cache)
    datagen.ensure_split_set = split
    try:
        res = {}
        for dtype in ("float32", "float64"):
            exp = _build(_cfg(os.path.join(tmp, f"run_{dtype}"), recipe, dtype))
            perm = np.asarray(exp._role_perm["test"])
            y = _deep_y(exp, 100)
            res[dtype] = np.abs(y / y_true[perm[:len(y)]] - 1)
            if dtype == "float64":
                assert exp.particles_flat.dtype == np.float64
                _check_forward(exp)
    finally:
        datagen.ensure_split_set = real
    print(f"section 2: deep collinear y = 3e-7, |y read back / y - 1|: float64 max {res['float64'].max():.2e}, "
          f"float32 median {np.median(res['float32']):.2e}")
    assert res["float64"].max() < 1e-6, res["float64"].max()
    assert np.median(res["float32"]) > 1e-2, "float32 resolves y = 3e-7: the float64 path would not be needed"


def _check_forward(exp):
    model = exp.model.to(exp.device, dtype=exp.dtype).eval()
    bad = []

    def hook(mod, inp, out):
        for t in (out if isinstance(out, (tuple, list)) else [out]):
            if torch.is_tensor(t) and t.is_floating_point() and t.dtype != torch.float64:
                bad.append((type(mod).__name__, t.dtype))
    hs = [m.register_forward_hook(hook) for m in model.modules()]
    batch = next(iter(exp.test_loader))
    with torch.no_grad():
        y1 = exp._collect_predictions([batch])[0]
    for h in hs:
        h.remove()
    assert not bad, f"modules with non-float64 outputs: {sorted(set(bad))[:10]}"
    # event isolation: the first 8 events alone predict what they predict inside the full batch
    from torch.utils.data import Subset, DataLoader
    from dataset import collate_variable_length
    sub = next(iter(DataLoader(Subset(exp.test_loader.dataset, list(range(8))), batch_size=8,
                               collate_fn=collate_variable_length)))
    with torch.no_grad():
        y2 = exp._collect_predictions([sub])[0]
    first8 = next(iter(DataLoader(Subset(exp.test_loader.dataset, list(range(64))), batch_size=64,
                                  collate_fn=collate_variable_length)))
    with torch.no_grad():
        y3 = exp._collect_predictions([first8])[0]
    assert np.allclose(y2[:8], y3[:8], rtol=0, atol=1e-10), np.abs(y2[:8] - y3[:8]).max()
    print("section 2: float64 forward: every module float64, events isolated in attention")


EVAL_STUB = """import json, sys, h5py
t, p = h5py.File(sys.argv[1]), h5py.File(sys.argv[2])
out = {}
for sp in p:
    for st in p[sp]:
        for k in p[sp][st]:
            d = p[sp][st][k][:] - t[sp][st][k][:]
            out[sp + "/" + st + "/" + k] = {"n": len(d), "logmse": float((d ** 2).mean())}
json.dump({"strata": out}, open(sys.argv[3], "w"))
print("stub", len(out))
"""


def section3_predict(d, tmp):
    """a 20-step float64 CPU run on kit_ee_uug__me2, scored by tools/kit_predict.py: every stratum predicted, in the
    file's order (the bulk test pool's prediction equals the run's own test-role prediction event by event)"""
    import subprocess
    import yaml
    import h5py
    src = os.path.join(os.path.dirname(os.path.dirname(d)), "src")
    os.makedirs(src, exist_ok=True)
    open(os.path.join(src, "evaluate.py"), "w").write(EVAL_STUB)
    recipe = os.path.join(tmp, "kit_uug_run.yaml")
    yaml.safe_dump({"processes": [{"name": "kit_ee_uug__me2", "sqrts": [1000, 1000],
                                   "n_train": 400, "n_val": 100, "n_test": 200}]}, open(recipe, "w"))
    run = os.path.join(tmp, "run_predict")
    ov = ["data.source=recipes", f"data.processes_file={recipe}", "model=lloca", f"run_dir={run}",
          "data.require_cache=true", "data.offshell_per_event=false", "data.internal_mass_scalars=false",
          "data.coupling_scalars=false", "model.use_diagrams=false", "training.sign_head=false",
          "training.batchsize=64", "evaluation.batchsize=64", "training.num_workers=0", "training.dtype=float64",
          "model.net.num_blocks=2", "model.net.num_heads=2", "training.iterations=20", "plot=false",
          "use_mlflow=false", "count_flops=false", "seed=7"]
    p = subprocess.run([sys.executable, os.path.join(ROOT, "run.py")] + ov, cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "kit_predict.py"), run], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    with h5py.File(os.path.join(run, "kit_benchmark", "predictions.h5")) as f:
        keys = sorted(f"{a}/{b}" for a in f for b in f[a])
        assert keys == ["bulk_test/bulk", "hard_test/coll_y_1e-07_1e-06"], keys
        pb = f["bulk_test/bulk/log10_me2"][:]
    res = json.load(open(os.path.join(run, "kit_benchmark", "kit_result.json")))
    assert len(res["strata"]) == 2
    # the run's own test role is bulk_test's first 200 events: its test predictions, back in pool order, are these
    from tools.rebuild_run import rebuild
    from tools import kit_hardps as kh
    pool = os.path.join(tmp, "own_test.npy")
    np.save(pool, kh.stratum_rows("ee_uug", "me2", "bulk_test", "bulk")[:200])
    np.save(pool[:-len(".npy")] + ".alphas.npy", np.full(200, 0.118))   # the sidecar every pool carries
    exp, loader = rebuild(run, "test", pool, 200)
    with torch.no_grad():
        pr, tr, _ = exp._collect_predictions(loader)
    z = (np.asarray(pr, np.float64).reshape(-1) - np.asarray(tr, np.float64).reshape(-1)) * float(exp.prepd_std[0])
    own = np.full(200, np.nan)
    own[np.asarray(exp._role_perm["test"])[:200]] = z
    with h5py.File(os.path.join(d, "ee_uug.h5")) as f:
        truth = f["bulk_test/bulk/log10_me2"][:200]
    assert np.allclose(pb[:200], truth + own / np.log(10), rtol=0, atol=1e-9), np.abs(pb[:200] - truth - own / np.log(10)).max()
    print(f"section 3: kit_predict on a 20-step float64 run: {len(keys)} strata scored, bulk predictions in file order")


def section4_prebuild(tmp):
    """prebuild_recipes.py on a recipe with KIT processes: their pools are read from the file, never sent to the
    MadGraph backend builder or the chunked generator (FA-lxplus-cdc7fee9, FA-lxplus-91319d3e failed on both)."""
    import subprocess
    spec = os.path.join(tmp, "kit_prebuild.yaml")
    with open(spec, "w") as f:
        f.write("processes:\n"
                "  - {name: kit_ee_tt__born, sqrts: [353, 1739], n_train: 150, n_val: 50, n_test: 50}\n"
                "  - {name: kit_ee_tt__virt_finite, sqrts: [353, 1739], n_train: 150, n_val: 50, n_test: 50}\n")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "prebuild_recipes.py"), spec, "--workers", "1",
                        "--min-free-gb", "0"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    import datagen
    for name in ("kit_ee_tt__born", "kit_ee_tt__virt_finite"):
        for role, n in (("train", 150), ("val", 50), ("test", 50)):
            p = datagen.ensure_dataset(name, 353, 1739, n, role=role, seed=42, require_cache=True)
            assert np.load(p).shape[0] == n, (name, role)
    print("section 4: prebuild_recipes.py builds KIT pools from the file (no backend, no chunks) OK")


def section5_twoloop(rng):
    """A two-loop-file target (tools/kit_hardps.TWOLOOP): stored as ratio x Born, its Born sidecar that Born, so
    V/B is exactly the file's ratio; no alpha_s stated, no sidecar of it; recognised as a loop pool."""
    import h5py
    import datagen
    import mg5_pipeline_final as mg
    from tools import kit_hardps as kh
    from experiment import _is_loop_pool
    d = os.path.join(os.environ["DATA_DIR"], "ho_amp")
    os.makedirs(d, exist_ok=True)
    g_ = dict(_q(21, 0.0)); g_["pdg"] = 21
    meta = {"process": "g g -> t t~", "particles": [g_, dict(g_), _q(6, 173.0), _q(-6, 173.0)],
            "targets": {"born_A": {"n_loops": 0},
                        "ratio_to_born": {"signed": True}}}
    with h5py.File(os.path.join(d, "ho_gg_tt.h5"), "w") as f:
        f.attrs["metadata"] = json.dumps(meta)
        for split, n in [("bulk_train", 120), ("bulk_test", 40)]:
            g = f.create_group(f"{split}/bulk")
            g["momenta"] = rng.normal(size=(n, 4, 4))
            g["born_A"] = rng.uniform(0.5, 2.0, n)
            g["ratio_to_born"] = rng.normal(size=n)          # signed
            g["singular_var"] = rng.uniform(0.2, 0.99, n)     # beta
            g["cos_theta"] = rng.uniform(-1, 1, n)
    name = "kit_ho_gg_tt__vb2"
    assert mg.order_vector(mg.register_kit(name)) == [2, 0, 2, 0]
    # D903: a recipe states no file size; "rest", "all" and "atmost:k" are read from the file (120 train, 40 test)
    assert kh.resolve_sizes(name, 100, "rest", "all") == (100, 20, 40)
    assert kh.resolve_sizes(name, 90, "rest", "atmost:1000") == (90, 30, 40)
    assert kh.resolve_sizes(name, 90, 30, 40) == (90, 30, 40)
    # replay of the 2026-12-08 design-review find: the pool check and the prebuild read the raw recipe entries with
    # int(); register_recipe_processes now resolves a symbolic entry in place, so the pool check runs on a ho2-like recipe
    e = {"name": name, "sqrts": [345, 1000], "n_train": 100, "n_val": "rest", "n_test": "atmost:1000"}
    mg.register_recipe_processes([e])
    assert (e["n_train"], e["n_val"], e["n_test"]) == (100, 20, 40), e
    import yaml
    sys.path.insert(0, os.path.join(ROOT, "sweep"))
    from sweep_manager import _spec_fully_cached
    rp = os.path.join(d, "ho2_like.yaml")
    yaml.safe_dump({"processes": [{"name": name, "sqrts": [345, 1000], "n_train": 100, "n_val": "rest",
                                   "n_test": "all"}]}, open(rp, "w"))
    assert _spec_fully_cached(rp, 42) in (True, False)   # raised ValueError on int("rest") before the fix
    p = datagen.ensure_dataset(name, 345, 1000, 100, role="train", seed=42)
    rows, born = np.load(p), np.load(p[:-len(".npy")] + ".born.npy").reshape(-1)
    perm = kh.bulk_order("ho_gg_tt", 120)   # a grid-ordered file: train and val cut from a fixed permutation
    assert perm is not None and sorted(perm) == list(range(120)) and "_perm_" in p
    with h5py.File(os.path.join(d, "ho_gg_tt.h5")) as f:
        r, b = f["bulk_train/bulk/ratio_to_born"][:][perm[:100]], f["bulk_train/bulk/born_A"][:][perm[:100]]
    assert np.allclose(born, b, rtol=1e-14) and np.allclose(rows[:, -1] / born, r, rtol=1e-14), "V/B is not the ratio"
    assert not os.path.exists(p[:-len(".npy")] + ".alphas.npy"), "an alpha_s the file does not state"
    # data.target_loop_subtract=U2: the sidecar is U2 of the pool's own rows (the permuted order), read back by the run
    from loop_factor import u2_tt
    from experiment import AmplitudeExperiment
    with h5py.File(os.path.join(d, "ho_gg_tt.h5")) as f:
        bt, ct = f["bulk_train/bulk/singular_var"][:][perm[:100]], f["bulk_train/bulk/cos_theta"][:][perm[:100]]
    u2 = AmplitudeExperiment._u2_of_pool(p, 100, name).ravel()
    assert np.allclose(u2, u2_tt(bt, ct, "gg"), rtol=1e-14) and np.abs(u2).max() > 0, "U2 sidecar not the pool's rows"
    try:   # a target with a U2 and no sidecar is refused, never trained on plain V2/B
        AmplitudeExperiment._u2_of_pool(p[:-len(".npy")] + "_none.npy", 100, name)
        raise RuntimeError("missing U2 sidecar accepted")
    except AssertionError:
        pass
    va = np.load(datagen.ensure_dataset(name, 345, 1000, 20, role="val", seed=42))
    assert np.allclose(va[:, -1] / np.load(datagen.ensure_dataset(name, 345, 1000, 20, role="val", seed=42)
                                           [:-len(".npy")] + ".born.npy").reshape(-1),
                       h5py.File(os.path.join(d, "ho_gg_tt.h5"))["bulk_train/bulk/ratio_to_born"][:][perm[100:]])
    assert _is_loop_pool(name) and _is_loop_pool("ee_uu_nlo") and not _is_loop_pool("kit_ho_gg_tt__born_A")
    assert not _is_loop_pool("ee_uu") and not _is_loop_pool("kit_ee_uug__me2")
    # tools/audit_pools.py stamps the pool (re-read from the file, no card, no alpha_s), and fails a tampered one
    from tools import audit_pools as ap
    rec = mg.variable_energy_recipe(name, 345, 1000, 100, role="train", seed=42)
    res = ap._audit(name, "train", p, rec, 100, 10, 10)
    assert not res["fail"] and os.path.exists(p + ".audit.json"), res
    rows[3, -1] *= 1.0 + 1e-9
    np.save(p, rows)
    assert any(f.startswith("labels not reproduced") for f in ap._audit(name, "train", p, rec, 100, 10, 10)["fail"])
    print("section 5: two-loop file (ratio x Born, Born and U2 sidecars, val rows, no alpha_s, loop pool) OK")


def section6_u2_truth(tmp, u2=True, sign_head=False):
    """In float32, preds_test.npz scores the exact V/B of each pool row. u2 (data.target_loop_subtract=U2): rebuilt as
    the float32 standardized T plus U2 it lost ~1e-7 |U2| per event, most of V/B where V/B << U2. not u2 (the scratch
    arm on a signed pool, signedlog): rebuilt from the float32 standardized signedlog it lost the events near V/B = 0
    (kit_twoloop_data: 660 of the u u~ g g test events, up to x300). sign_head (abslog:s, log(max(|x|, s))): the
    rebuilt truth was s on every event with |V/B| < s; the exact one is V/B itself there. Synthetic data only."""
    import subprocess
    import h5py
    import yaml
    import datagen
    d = os.path.join(os.environ["DATA_DIR"], "ho_amp")
    with h5py.File(os.path.join(d, "ho_gg_tt.h5"), "a") as f:   # V/B near its zeros, against U2 of order one or more
        r = f["bulk_test/bulk/ratio_to_born"]
        r[:10] = np.linspace(-1e-5, 1e-5, 10)
    recipe = os.path.join(tmp, "kit_u2_run.yaml")
    yaml.safe_dump({"processes": [{"name": "kit_ho_gg_tt__vb2", "sqrts": [345, 1000],
                                   "n_train": 100, "n_val": 20, "n_test": 40}]}, open(recipe, "w"))
    run = os.path.join(tmp, "run_u2" if u2 else ("run_sign_head" if sign_head else "run_signed"))
    ov = ["data.source=recipes", f"data.processes_file={recipe}", "model=lloca", f"run_dir={run}",
          "data.require_cache=true", "data.offshell_per_event=false", "data.internal_mass_scalars=false",
          "data.coupling_scalars=false", "model.use_diagrams=false", "data.target_over_born=true",
          *(["data.target_loop_subtract=U2"] if u2 else []), "data.preprocess_per_dataset=true", "data.eval_subsample=null",
          "evaluation.save_predictions=true", "training.batchsize=32", "evaluation.batchsize=32",
          "training.num_workers=0", "training.dtype=float32", "model.net.num_blocks=2", "model.net.num_heads=2",
          "training.iterations=5", *(["training.sign_head=true"] if sign_head else []), "plot=false", "use_mlflow=false", "count_flops=false", "seed=7"]
    p = subprocess.run([sys.executable, os.path.join(ROOT, "run.py")] + ov, cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    z = np.load(os.path.join(run, "preds_test.npz"))
    pool = datagen.ensure_dataset("kit_ho_gg_tt__vb2", 345, 1000, 40, role="test", seed=42)
    vb = np.load(pool)[:, -1] / np.load(pool[:-len(".npy")] + ".born.npy").reshape(-1)
    t, v = np.ravel(z["raw_truth"]), vb[np.ravel(z["pool_row"])]
    assert np.abs(vb).min() < 1e-5 and (not u2 or np.abs(z["offset"]).max() > 1e-3), "no event where V/B << U2"
    # float64 (V/B - U2) + U2 leaves ~1e-16 |U2/(V/B)|: 1e-10 at V/B ~ 1e-6; the float32 rebuild was off by tens of %
    assert np.allclose(t, v, rtol=1e-9, atol=0), np.abs(t / v - 1).max()
    assert str(z["truth_kind"]) == "exact", z.files   # readers refuse to compare it with a file without the key
    if sign_head:   # events below the abslog floor s are scored on their own V/B, not on s
        fl = re.findall(r"abslog:([0-9.eE+-]+)", open(os.path.join(run, "data_stats.json")).read())
        assert fl, "the sign head did not resolve the signed pool to abslog:s"
        below = np.abs(v) < float(fl[0])
        assert below.any() and np.allclose(t[below], v[below], rtol=1e-9, atol=0), "no event below s, or scored as s"
    print(f"section 6: {'U2 subtraction' if u2 else 'signed pool, sign head (abslog), no subtraction,' if sign_head else 'signed pool, no subtraction,'} scores the exact V/B in float32 OK")


def section7_seed_draw(tmp):
    """D907 ('from now on seeds define the shuffle too'): a run keeping D_train of a train pool trains on D_train rows
    drawn by its seed, val and test the same rows at every seed; the Born and U2 sidecars follow the drawn rows (the
    exact V/B scored on preds_train is the pool row's); data.train_draw=prefix (every run before D907) keeps the
    pool's first rows. Both load routes: the train cap at load, and phase_space_on_pool's cut after the pool."""
    import subprocess
    import yaml
    import datagen
    recipe = os.path.join(tmp, "kit_draw_run.yaml")
    yaml.safe_dump({"processes": [{"name": "kit_ho_gg_tt__vb2", "sqrts": [345, 1000],
                                   "n_train": 100, "n_val": 20, "n_test": 40}]}, open(recipe, "w"))
    pool = datagen.ensure_dataset("kit_ho_gg_tt__vb2", 345, 1000, 100, role="train", seed=42)
    vb = np.load(pool)[:, -1] / np.load(pool[:-len(".npy")] + ".born.npy").reshape(-1)

    def run(seed, on_pool, draw=None):
        out = os.path.join(tmp, f"run_draw_s{seed}_{int(on_pool)}_{draw}")
        ov = ["data.source=recipes", f"data.processes_file={recipe}", "model=lloca", f"run_dir={out}",
              "data.require_cache=true", "data.offshell_per_event=false", "data.internal_mass_scalars=false",
              "data.coupling_scalars=false", "model.use_diagrams=false", "data.target_over_born=true",
              "data.target_loop_subtract=U2", "data.preprocess_per_dataset=true", "data.eval_subsample=null",
              "data.train_subsample=50", f"data.phase_space_on_pool={str(on_pool).lower()}",
              *([f"data.train_draw={draw}"] if draw else []),
              "evaluation.save_predictions=true", "training.batchsize=32", "evaluation.batchsize=32",
              "training.num_workers=0", "training.dtype=float32", "model.net.num_blocks=2", "model.net.num_heads=2",
              "training.iterations=5", "plot=false", "use_mlflow=false", "count_flops=false", f"seed={seed}"]
        p = subprocess.run([sys.executable, os.path.join(ROOT, "run.py")] + ov, cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        z = {s: np.load(os.path.join(out, f"preds_{s}.npz")) for s in ("train", "val", "test")}
        tr = np.ravel(z["train"]["pool_row"])
        assert len(tr) == 50 and len(set(tr)) == 50, tr
        # the scored truth of each train event is its pool row's exact V/B: momenta, Born and U2 drawn together
        assert np.allclose(np.ravel(z["train"]["raw_truth"]), vb[tr], rtol=1e-9, atol=0), "train rows and sidecars disagree"
        return set(tr.tolist()), {s: np.sort(np.ravel(z[s]["raw_truth"])) for s in ("val", "test")}
    for on_pool in (False, True):
        a, va = run(7, on_pool)
        b, vb_ = run(8, on_pool)
        assert a != b, f"seeds 7 and 8 train on the same rows (phase_space_on_pool={on_pool})"
        assert all(np.array_equal(va[s], vb_[s]) for s in ("val", "test")), "val or test differ between seeds"
        c, _ = run(7, on_pool, draw="prefix")
        assert c == set(range(50)), "train_draw=prefix is not the pool's first rows"
        print(f"section 7 (phase_space_on_pool={on_pool}): seed 7 and 8 share {len(a & b)} of 50 train rows; "
              f"val, test identical; prefix = rows 0-49")
    # a new run built on a pre-D907 run's config.yaml (an ftmech-style base_config search, run_trial.build_command):
    # the old file has no data.train_draw, which alone reads as prefix; the builder must make the new run draw by seed
    sys.path.insert(0, os.path.join(ROOT, "sweep"))
    from run_trial import build_command
    base = os.path.join(tmp, "run_draw_s7_0_prefix")
    c = yaml.safe_load(open(os.path.join(base, "config.yaml")))
    c["data"].pop("train_draw", None)
    yaml.safe_dump(c, open(os.path.join(base, "config.yaml"), "w"))
    rows = []
    for seed in (7, 8):
        out = os.path.join(tmp, f"run_draw_base_s{seed}")
        cmd = build_command({"paths": {"project_dir": ROOT}, "sweep_name": "base_draw", "base_config": base,
                             "fixed_params": {"seed": seed, "plot": "false", "use_mlflow": "false"}},
                            {}, out, 0, os.path.join(out, "result.json"), 5, increment_steps=5)
        assert "++data.train_draw=seed" in cmd, "a base_config build does not set the seeded draw"
        assert "++training.allow_tf32=false" in cmd, "a base_config build inherits the base run's TF32 (D829)"
        cmd = [x for x in cmd if x != "training.is_dyhpo_run=true"] + ["training.is_dyhpo_run=false"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        rows.append(set(np.ravel(np.load(os.path.join(out, "preds_train.npz"))["pool_row"]).tolist()))
    assert rows[0] != set(range(50)) and rows[0] != rows[1], "a base_config build trains on the pool's first rows"
    print("section 7: a new run on a pre-D907 base config draws by its seed OK")
    # any other launch path (job_data_saving.sh, job_pre_h5.sh, job_catalog_norm.sh, catalog_ft.py: run.py straight on
    # a parent's config.yaml, no override): run.py itself makes the new run draw by its seed; a resume keeps its rows
    rows = []
    for seed in (7, 8):
        out = os.path.join(tmp, f"run_draw_plain_s{seed}")
        p = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--config-path", base, "--config-name",
                            "config", f"run_dir={out}", "warm_start_idx=null", f"seed={seed}", "training.iterations=5"],
                           cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        rows.append(set(np.ravel(np.load(os.path.join(out, "preds_train.npz"))["pool_row"]).tolist()))
    assert rows[0] != set(range(50)) and rows[0] != rows[1], "run.py on a pre-D907 config trains on the first rows"
    from omegaconf import OmegaConf
    from run import new_run_draws_by_seed
    for ws, want in ((None, "seed"), (0, None)):
        c2 = OmegaConf.create({"warm_start_idx": ws, "data": {"train_subsample": 50}})
        new_run_draws_by_seed(c2)
        assert c2.data.get("train_draw") == want, (ws, c2.data.get("train_draw"))
    c2 = OmegaConf.create({"warm_start_idx": None, "data": {"train_draw": "prefix"}})
    new_run_draws_by_seed(c2)
    assert c2.data.train_draw == "prefix", "an explicit prefix (a rebuild) was overridden"
    print("section 7: run.py makes any new run on a pre-D907 config draw by its seed; resumes and rebuilds keep rows OK")
    print("section 7: seeded train draw (D907) OK")


def main():
    tmp = tempfile.mkdtemp(prefix="kit_test_")
    d = os.path.join(tmp, "kit")
    os.makedirs(d)
    rng = np.random.default_rng(3)
    write_uug(os.path.join(d, "ee_uug.h5"), rng)
    write_tt(os.path.join(d, "ee_tt.h5"), rng)
    os.environ["KIT_HARDPS_DIR"] = d
    for k in ("AMP_FROZEN_DIR", "AMP_TRAIN_CACHE_DIR", "DATA_DIR", "SCRATCH"):
        os.environ[k] = os.path.join(tmp, k.lower())
        os.makedirs(os.environ[k], exist_ok=True)
    os.environ.setdefault("MG5_OUTPUT_DIR", os.path.join(tmp, "mg5_out"))
    os.makedirs(os.environ["MG5_OUTPUT_DIR"], exist_ok=True)
    section1_pools(d)
    section2_float64(d, tmp)
    section3_predict(d, tmp)
    section4_prebuild(tmp)
    section5_twoloop(rng)
    section6_u2_truth(tmp)
    section6_u2_truth(tmp, u2=False)
    section6_u2_truth(tmp, u2=False, sign_head=True)
    section7_seed_draw(tmp)


if __name__ == "__main__":
    main()

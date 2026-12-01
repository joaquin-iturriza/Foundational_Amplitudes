"""relabel_pools.live_reader: a pool a live job may read (its file named, or its process in a recipe the job names
directly, through a sweep config or through --config-path) is refused; an unreadable queue or config refuses too."""
import os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import relabel_pools as rp  # noqa: E402

POOL = "/x/v4_udx_bbxwp_101-6000GeV_train_smix_amplitudes.npy"


def _w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)


def test_live_reader():
    with tempfile.TemporaryDirectory() as d:
        rec = os.path.join(d, "recipes", "r.yaml")
        _w(rec, "processes:\n- name: v4_udx_bbxwp\n- name: v4_bbx_gwpwm\n")
        live = "Command=run.py data.processes_file=%s" % rec
        assert rp.live_reader(POOL, "v4_udx_bbxwp", live=live)
        assert rp.live_reader(POOL, "v4_epem_wpwm", live=live) is None
        assert rp.live_reader(POOL, "v4_epem_wpwm", live="reading " + os.path.basename(POOL))
        assert rp.live_reader(POOL, "v4_epem_wpwm", live="") is None
        # a drive.py trial: --sweep-config naming fixed_params' recipe, or its base_config run's
        sw = os.path.join(d, "sweep", "sweep_config_a.yaml")
        _w(sw, "fixed_params:\n  data.processes_file: %s\n" % rec)
        assert "named by a live job" in rp.live_reader(POOL, "v4_udx_bbxwp", live="run_trial.py --sweep-config " + sw)
        run = os.path.join(d, "runs", "base")
        _w(os.path.join(run, "config.yaml"), "data:\n  processes_file: %s\n" % rec)
        sw2 = os.path.join(d, "sweep", "sweep_config_b.yaml")
        _w(sw2, "base_config: %s\nfixed_params: {}\n" % run)
        assert "named by a live job" in rp.live_reader(POOL, "v4_udx_bbxwp", live="--sweep-config " + sw2)
        assert rp.live_reader(POOL, "v4_epem_wpwm", live="--sweep-config " + sw2) is None
        # run.py --config-path <run dir>
        assert "named by a live job" in rp.live_reader(POOL, "v4_udx_bbxwp", live="python run.py --config-path " + run)
        # a named config that cannot be read refuses
        assert "unreadable" in rp.live_reader(POOL, "v4_epem_wpwm", live="--sweep-config %s/sweep/sweep_config_gone.yaml" % d)
        assert "unreadable" in rp.live_reader(POOL, "v4_epem_wpwm", live="--config-path %s/runs/gone" % d)
    import tools.delete_debris as dd
    old, dd.live_text = dd.live_text, lambda: None
    try:
        assert "unreadable" in rp.live_reader(POOL, "v4_udx_bbxwp")
    finally:
        dd.live_text = old


def test_alphas_refusals():
    import pytest
    good = {"per_event_alphas": True, "physics": {"alpha_s": {"alphas_mz": 0.13, "rule": "1loop_nf5_mu_sqrt_shat"}}}
    assert rp.pool_alphas_mz(good) == 0.13
    for bad in ({"per_event_alphas": True}, {"per_event_alphas": True, "physics": {"alpha_s": {"rule": "1loop_nf5_mu_sqrt_shat"}}},
                dict(good, alphas_mz=0.118)):
        with pytest.raises(AssertionError):
            rp.pool_alphas_mz(bad)
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(OSError):
            rp.alphas_sidecar(os.path.join(d, "missing.alphas.npy"))
        import numpy as np
        np.save(os.path.join(d, "e.alphas.npy"), np.zeros(0))
        with pytest.raises(AssertionError):
            rp.alphas_sidecar(os.path.join(d, "e.alphas.npy"))


def test_apply_rewrites_short_alphas(monkeypatch, tmp_path):
    """--apply: a pool off at the current backend is relabelled (old kept as .pre_relabel), a short alphas sidecar is
    rewritten whole (old kept), a reproduced pool with a full sidecar is left untouched"""
    import json
    import numpy as np
    import pytest
    rng = np.random.default_rng(0)
    n, nf = 50, 4
    m = rng.normal(size=(n, nf, 4)); m[:, :2, 0] = 100 + np.abs(m[:, :2, 0])
    amp = rng.uniform(1, 2, n)
    monkeypatch.setitem(rp.mg.PROCESSES, "v4_fake", {"nfinal": 2, "pdg_ids": [1, -1, 1, -1], "mg5_generate": "x"})
    monkeypatch.setattr(rp.datagen, "ensure_backend", lambda p: "sa")
    monkeypatch.setattr(rp.mg, "detect_compiled_backend", lambda sa: (0, 0, "drv", "eff"))
    monkeypatch.setattr(rp.mg, "row_to_slot_perm", lambda *a: None)
    monkeypatch.setattr(rp, "live_reader", lambda *a: None)
    scale = {"v": 1.0}

    class Pipe:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def compute(self, ev, perm=None, alphas=None): return amp * scale["v"]
    monkeypatch.setattr(rp.mg, "CppDriverPipe", Pipe)
    rec = {"process": "v4_fake", "per_event_alphas": True, "physics": {"alpha_s": {"alphas_mz": 0.118, "rule": "1loop_nf5_mu_sqrt_shat"}}}
    q = m[:, 0] + m[:, 1]
    al = rp.mg.compute_alphas(np.sqrt(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)), alphas_mz=0.118)
    man = str(tmp_path / "man.jsonl")

    def pool(name, short):
        path = str(tmp_path / name)
        np.save(path, np.concatenate([m.reshape(n, 16), np.tile([1, -1, 1, -1], (n, 1)), amp[:, None]], 1))
        json.dump(rec, open(path + ".recipe.json", "w"))
        np.save(path[:-4] + ".alphas.npy", al[:10] if short else al)
        return path
    a = pool("a.npy", short=True)                      # reproduced, short sidecar
    r = rp.relabel(a, apply=True, manifest=man)
    assert r["reproduced"] and r["alphas_rewritten"] == n and not os.path.exists(a[:-4] + ".pre_relabel.npy")
    assert np.array_equal(np.load(a[:-4] + ".alphas.npy"), al) and len(np.load(a[:-4] + ".alphas.pre_relabel.npy")) == 10
    s = pool("s.npy", short=True)                      # short sidecar of another pool: every row off, rewritten
    np.save(s[:-4] + ".alphas.npy", al[:10] * 1.3)
    r = rp.relabel(s, apply=True, manifest=man)
    assert r["alphas_sidecar_stale_rows"] == 10 and r["alphas_rewritten"] == n and np.array_equal(np.load(s[:-4] + ".alphas.npy"), al)
    f = pool("f.npy", short=False)                     # a full-length sidecar off the rule still refuses
    np.save(f[:-4] + ".alphas.npy", al * 1.3)
    with pytest.raises(AssertionError):
        rp.relabel(f, apply=True, manifest=man)
    b = pool("b.npy", short=False)                     # reproduced, full sidecar: untouched
    assert "time" not in rp.relabel(b, apply=True, manifest=man) and not os.path.exists(b[:-4] + ".alphas.pre_relabel.npy")
    scale["v"] = 1.5
    c = pool("c.npy", short=False)                     # off: relabelled, old kept
    r = rp.relabel(c, apply=True, manifest=man)
    assert not r["reproduced"] and "alphas_rewritten" not in r
    assert np.allclose(np.load(c)[:, -1], amp * 1.5) and np.allclose(np.load(c[:-4] + ".pre_relabel.npy")[:, -1], amp)
    assert len(open(man).readlines()) == 3


def test_loaders_refuse_short_alphas(tmp_path):
    """data_mmap.load_alphas (memmap build and experiment.py's in-memory path) refuses a sidecar shorter than its pool"""
    import numpy as np
    import pytest
    from data_mmap import load_alphas
    pool = str(tmp_path / "p_train_smix_amplitudes.npy")
    np.save(pool, np.ones((20, 21)))
    np.save(pool[:-4] + ".alphas.npy", np.full(20, 0.1))
    assert len(load_alphas(pool)) == 20
    np.save(pool[:-4] + ".alphas.npy", np.full(10, 0.1))
    with pytest.raises(AssertionError):
        load_alphas(pool)
    from data_mmap import _alphas_identity   # the cache key path refuses it too, so an old cache is never reopened on it
    with pytest.raises(AssertionError):
        _alphas_identity(pool)
    np.save(pool[:-4] + ".alphas.npy", np.full(20, 0.1))
    assert _alphas_identity(pool) is not None


def test_stale_alphas_runs(tmp_path):
    """a run is listed when orders or alphas_input is on and it read <= 10000 rows of a stale plain pool"""
    from tools import stale_alphas_runs as sa
    proc = next(iter(sa.STALE))
    rec = tmp_path / "r.yaml"
    rec.write_text("processes:\n- {name: %s, n_train: 100000}\n- {name: %s_x, n_train: 1000}\n" % (proc, proc))
    def cfg(**data):
        c = tmp_path / "config.yaml"
        c.write_text("data:\n" + "".join(f"  {k}: {v}\n" for k, v in dict(processes_file=str(rec), **data).items()))
        return str(c)
    assert sa.affected(cfg(target_physics_orders="true", train_subsample=5000)) == [(proc, 5000)]
    assert sa.affected(cfg(target_physics_orders="true")) == []          # 100000 rows: the length check failed it
    assert sa.affected(cfg(target_physics_orders="false", train_subsample=5000)) == []
    rec.write_text("processes:\n- {name: %s, n_train: 1000, sampling: {f_default: 0.25}}\n" % proc)
    assert sa.affected(cfg(alphas_input="true")) == []                   # composed: alpha_s from its rows


if __name__ == "__main__":
    test_live_reader(); test_alphas_refusals(); print("ok")

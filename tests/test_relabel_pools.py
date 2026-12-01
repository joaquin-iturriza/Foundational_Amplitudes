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


if __name__ == "__main__":
    test_live_reader(); test_alphas_refusals(); print("ok")

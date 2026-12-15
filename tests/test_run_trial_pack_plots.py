"""A trial's plots_<i>/ dirs (its own and its sigma_stage's) end in one plots.tar, equal member by member; logs,
models and sigma_stage's data stay (Jean Zay's WORK file quota, 2026-12-15: an s4bft trial had 26 files, 13 of them
plots)."""
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sweep.run_trial import _pack_plots  # noqa: E402

TRIAL = ["plots_0/delta.pdf", "plots_0/loss.png", "plots_0/mse.png", "sigma_stage/plots_0/loss.png",
         "sigma_stage/plots_0/histograms.pdf", "sigma_stage/preds_val.npz", "sigma_stage/config.yaml",
         "out_0.log", "config.yaml", "models/model_run0_best.pt.gz"]


def make(tmp_path):
    for f in TRIAL:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f * 3)
    return str(tmp_path)


def test_packs_plots_only(tmp_path):
    d = make(tmp_path)
    _pack_plots(d)
    with tarfile.open(os.path.join(d, "plots.tar")) as tf:
        names = sorted(tf.getnames())
        assert tf.extractfile("sigma_stage/plots_0/loss.png").read().decode() == "sigma_stage/plots_0/loss.png" * 3
    assert names == sorted(f for f in TRIAL if "plots_0/" in f)
    assert not os.path.exists(os.path.join(d, "plots_0")) and not os.path.exists(os.path.join(d, "sigma_stage/plots_0"))
    for f in TRIAL:
        if "plots_0/" not in f:
            assert os.path.exists(os.path.join(d, f)), f


def test_unwritable_keeps_plots(tmp_path, monkeypatch):
    d = make(tmp_path)

    def full(*a, **k):
        raise OSError(122, "Disk quota exceeded")
    monkeypatch.setattr(tarfile, "open", full)
    _pack_plots(d)
    assert os.path.exists(os.path.join(d, "plots_0/loss.png")) and not os.path.exists(os.path.join(d, "plots.tar"))

"""A trial's plots_<i>/ dirs (its own and its sigma_stage's) end in one plots.tar, equal member by member; logs,
models and sigma_stage's data stay (Jean Zay's WORK file quota, 2026-12-15: an s4bft trial had 26 files, 13 of them
plots)."""
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sweep.run_trial import _pack_plots  # noqa: E402

TRIAL = ["plots_0/delta.pdf", "plots_0/loss.png", "plots_0/mse.png", "sigma_stage/plots_0/loss.png",
         "plots_0/per_process_metrics.json", "sigma_stage/plots_0/per_process_metrics.json",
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
    fig = lambda f: "plots_0/" in f and f.endswith((".png", ".pdf"))
    assert names == sorted(f for f in TRIAL if fig(f))
    for f in TRIAL:                    # per_process_metrics.json (readers.metrics) and every non-figure stay
        assert os.path.exists(os.path.join(d, f)) != fig(f), f


def test_second_pack_own_tar_and_empty_dir_goes(tmp_path):
    p = tmp_path / "plots_0" / "a.png"
    p.parent.mkdir()
    p.write_text("a")
    _pack_plots(str(tmp_path))
    assert not (tmp_path / "plots_0").exists()      # nothing but figures in it: removed
    (tmp_path / "plots_1").mkdir()
    (tmp_path / "plots_1" / "b.pdf").write_text("b")
    _pack_plots(str(tmp_path))
    with tarfile.open(tmp_path / "plots.1.tar") as tf:
        assert tf.getnames() == ["plots_1/b.pdf"]
    with tarfile.open(tmp_path / "plots.tar") as tf:
        assert tf.getnames() == ["plots_0/a.png"]


def test_unwritable_keeps_plots(tmp_path, monkeypatch):
    d = make(tmp_path)

    def full(*a, **k):
        raise OSError(122, "Disk quota exceeded")
    monkeypatch.setattr(tarfile, "open", full)
    _pack_plots(d)
    assert os.path.exists(os.path.join(d, "plots_0/loss.png")) and not os.path.exists(os.path.join(d, "plots.tar"))


def test_nested_plots_dir_packed_once(tmp_path):
    # runs/ho2_pre_TLL_*_perm hold a plots_<i>/ inside another: its files were listed twice and the second remove failed
    d = tmp_path / "plots_0" / "plots_1"
    d.mkdir(parents=True)
    (d / "a.pdf").write_text("a")
    (tmp_path / "plots_0" / "b.png").write_text("b")
    _pack_plots(str(tmp_path))
    assert (tmp_path / "plots.tar").exists() and not (d / "a.pdf").exists()

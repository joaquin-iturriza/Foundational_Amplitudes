"""run.promote_final_model: the stage's checkpoints replace the pre-fit ones, a save_model_at_steps snapshot stays."""
import os
from run import promote_final_model


def test_keeps_step_snapshots(tmp_path):
    run, stage = tmp_path / "run", tmp_path / "run" / "sigma_stage"
    (run / "models").mkdir(parents=True)
    (stage / "models").mkdir(parents=True)
    for f in ("model_run0.pt", "model_run0_best.pt", "model_run0_step3458.pt"):
        (run / "models" / f).write_text("pre")
    for f in ("model_run0.pt", "model_run0_best.pt"):
        (stage / "models" / f).write_text("post")
    promote_final_model(str(run), str(stage))
    m = run / "models"
    assert sorted(os.listdir(m)) == ["model_run0.pt", "model_run0_best.pt", "model_run0_step3458.pt"]
    assert (m / "model_run0.pt").read_text() == "post" and (m / "model_run0_step3458.pt").read_text() == "pre"
    assert os.path.islink(stage / "models")


def test_stage_path_loads_without_the_link(tmp_path):
    """A copied run (site copy) has <run>/models but not the stage's models link: the stage path still loads."""
    import gzip, shutil, torch
    from base_experiment import _torch_load
    run, stage = tmp_path / "run", tmp_path / "run" / "sigma_stage"
    (run / "models").mkdir(parents=True)
    stage.mkdir()
    torch.save({"x": 1}, run / "models" / "model_run0_best.pt")
    with open(run / "models" / "model_run0_best.pt", "rb") as f, gzip.open(run / "models" / "model_run0_best.pt.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    os.remove(run / "models" / "model_run0_best.pt")
    assert _torch_load(str(stage / "models" / "model_run0_best.pt"), weights_only=False) == {"x": 1}
    from experiment import parent_ckpt_exists      # the fine-tune's pre-check takes the same fallback (E27895)
    assert parent_ckpt_exists(str(stage / "models" / "model_run0_best.pt"))
    assert not parent_ckpt_exists(str(stage / "models" / "model_run0.pt"))
    try:
        _torch_load(str(stage / "models" / "model_run0.pt"), weights_only=False)
        assert False, "a missing checkpoint must still raise"
    except FileNotFoundError:
        pass


def test_ckpt_path_falls_back_only_when_the_stage_lost_its_models_link(tmp_path):
    from base_experiment import ckpt_path
    run, stage = tmp_path / "run", tmp_path / "run" / "sigma_stage"
    (run / "models").mkdir(parents=True)
    (run / "models" / "m.pt").write_text("pre-fit")
    stage.mkdir()
    want = str(stage / "models" / "m.pt")
    assert ckpt_path(want) == str(run / "models" / "m.pt")      # link dropped by site copy
    (stage / "models").mkdir()                                  # unpromoted: the stage has its own models dir
    assert ckpt_path(want) is None                              # never the pre-fit model (D276)


def _ck(path, **sd):
    import torch
    torch.save({"model": {k: torch.tensor(v, dtype=torch.float32) for k, v in sd.items()}}, path)


def test_stage_check_passes_when_only_sigma_rows_move(tmp_path):
    """run.check_stage_kept_mean: the sigma stage may move only the readout's last k rows"""
    from run import check_stage_kept_mean
    (tmp_path / "s").mkdir()
    _ck(tmp_path / "pre.pt", **{"b.w": [1.0, 2.0], "out.weight": [[1.0, 1.0], [2.0, 2.0]], "out.bias": [0.0, 0.0]})
    _ck(tmp_path / "s" / "model_run0_best.pt",
        **{"b.w": [1.0, 2.0], "out.weight": [[1.0, 1.0], [9.0, 9.0]], "out.bias": [0.0, 5.0]})
    (tmp_path / "s" / "models").mkdir()
    (tmp_path / "s" / "model_run0_best.pt").rename(tmp_path / "s" / "models" / "model_run0_best.pt")
    check_stage_kept_mean(str(tmp_path / "pre.pt"), str(tmp_path / "s"), {"out.weight": 1, "out.bias": 1}, [])
    assert (tmp_path / "s").is_dir()


def test_stage_check_refuses_a_moved_mu_row_or_trunk(tmp_path):
    """the ft_edge step-16 LP case (the stage re-fitted the mu row) and a trunk change both refuse promotion"""
    import pytest
    from run import check_stage_kept_mean
    pre = {"b.w": [1.0, 2.0], "out.weight": [[1.0, 1.0], [2.0, 2.0]], "out.bias": [0.0, 0.0]}
    _ck(tmp_path / "pre.pt", **pre)
    for change in ({"out.weight": [[1.5, 1.0], [2.0, 2.0]]}, {"b.w": [1.0, 2.5]}):
        d = tmp_path / f"s{len(list(tmp_path.iterdir()))}"
        (d / "models").mkdir(parents=True)
        _ck(d / "models" / "model_run0_best.pt", **{**pre, **change})
        (d / "preds_test.npz").write_text("x")
        with pytest.raises(RuntimeError, match="not promoted"):
            check_stage_kept_mean(str(tmp_path / "pre.pt"), str(d), {"out.weight": 1, "out.bias": 1}, [])
        assert not d.exists() and (tmp_path / ("." + d.name + "_refused") / "preds_test.npz").exists()   # no reader finds it
        (d / "models").mkdir(parents=True)                       # the same run refused again after a resubmission
        _ck(d / "models" / "model_run0_best.pt", **{**pre, **change})
        with pytest.raises(RuntimeError, match="not promoted"):
            check_stage_kept_mean(str(tmp_path / "pre.pt"), str(d), {"out.weight": 1, "out.bias": 1}, [])
        assert not d.exists() and (tmp_path / ("." + d.name + "_refused1")).is_dir()

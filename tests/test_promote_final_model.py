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

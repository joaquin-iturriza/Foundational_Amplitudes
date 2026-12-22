"""Follow-ups of the sigma-stage refusal (analysis/ft_edge/sigma_refusal_cases.txt): a refused stage is a dot directory
no glob reader takes, check and promotion are one function, promotion moves the new files in first, the KIT resume
never retrains over an unpromoted stage, --retry-failed matches the failure's cause (tests/test_drive_retry_failed.py)."""
import json, os, shutil, subprocess, sys, types
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _ck(path, **sd):
    torch.save({"model": {k: torch.tensor(v, dtype=torch.float32) for k, v in sd.items()}}, path)


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_out = torch.nn.Linear(2, 2)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = _Net()


def _stage(tmp_path, w):
    run, st = tmp_path / "run", tmp_path / "run" / "sigma_stage"
    (run / "models").mkdir(parents=True); (st / "models").mkdir(parents=True)
    (run / "models" / "model_run0_best.pt").write_text("pre")
    _ck(tmp_path / "pre.pt", **{"net.linear_out.weight": [[1.0, 1.0], [2.0, 2.0]], "net.linear_out.bias": [0.0, 0.0]})
    _ck(st / "models" / "model_run0_best.pt", **{"net.linear_out.weight": w, "net.linear_out.bias": [0.0, 0.0]})
    cfg = types.SimpleNamespace(run_dir=str(st), model=types.SimpleNamespace(net=types.SimpleNamespace(out_channels=1)),
                                fine_tune=types.SimpleNamespace(pretrained_path=str(tmp_path / "pre.pt")))
    return run, st, cfg


def test_item1_refused_stage_is_a_dot_dir_no_reader_takes(tmp_path):
    from run import check_and_promote_stage
    from analysis.common.readers import run_metrics
    run, st, cfg = _stage(tmp_path, [[1.0, 1.0], [2.0, 2.0]])
    (run / "plots_0").mkdir()
    (run / "plots_0" / "per_process_metrics.json").write_text(json.dumps({"who": "training"}))
    # the refused stage also wrote plots under its own dir (as a real stage does); it must not become the run's
    (st / "plots_0").mkdir()
    (st / "plots_0" / "per_process_metrics.json").write_text(json.dumps({"who": "refused stage"}))
    _ck(st / "models" / "model_run0_best.pt", **{"net.linear_out.weight": [[9.0, 1.0], [2.0, 2.0]], "net.linear_out.bias": [0.0, 0.0]})
    with pytest.raises(RuntimeError, match="not promoted"):
        check_and_promote_stage(str(run), cfg, _Model())
    assert (run / ".sigma_stage_refused" / "plots_0").is_dir() and not st.exists()
    assert run_metrics(str(run)) == {"who": "training"}
    assert (run / "models" / "model_run0_best.pt").read_text() == "pre"   # nothing promoted


def test_item3_one_function_checks_then_promotes(tmp_path):
    from run import check_and_promote_stage
    run, st, cfg = _stage(tmp_path, [[1.0, 1.0], [7.0, 7.0]])   # only the sigma (last) row moved
    check_and_promote_stage(str(run), cfg, _Model())
    assert os.path.islink(st / "models") and torch.load(run / "models" / "model_run0_best.pt")["model"]["net.linear_out.weight"][1, 0] == 7
    src = open(os.path.join(ROOT, "tools", "sigma_stage.py")).read()
    assert "check_and_promote_stage(rd, stage, nxt.model)" in src and 'os.path.exists(os.path.join(rd, "sigma_stage"))' in src


def test_item4_promotion_moves_new_files_in_before_removing_old(tmp_path, monkeypatch):
    from run import promote_final_model
    run, st = tmp_path / "run", tmp_path / "run" / "sigma_stage"
    (run / "models").mkdir(parents=True); (st / "models").mkdir(parents=True)
    for f in ("model_run0.pt", "model_run0_best.pt", "model_run0_old.pt"):
        (run / "models" / f).write_text("pre")
    (st / "models" / "model_run0_best.pt").write_text("post")
    def kill(p):
        raise KeyboardInterrupt   # killed at the first removal
    monkeypatch.setattr(os, "remove", kill)
    with pytest.raises(KeyboardInterrupt):
        promote_final_model(str(run), str(st))
    assert (run / "models" / "model_run0_best.pt").read_text() == "post"      # best model is loadable, never missing
    monkeypatch.undo()


@pytest.mark.parametrize("state,rc", [("refused", 2), ("unpromoted", 2), ("promoted", 0)])
def test_kit_resume_never_retrains_over_an_unpromoted_stage(tmp_path, state, rc):
    """scripts/job_kit_pretrain.sh with KIT_RESUME=1 on a stub project: it sources a stub sites/activate.sh."""
    (tmp_path / "sites").mkdir(); (tmp_path / "recipes").mkdir(); (tmp_path / "scripts").mkdir()
    (tmp_path / "sites" / "activate.sh").write_text('export PROJECT_DIR="$_CCORCH_ROOT"\n')
    (tmp_path / "recipes" / "catalog_v4_kit_pretrain_heldout.yaml").write_text("")
    parent = tmp_path / "runs/catalog_v4_long/best_cov_v4_long_hpo8_cc_68224_trial_1262"
    parent.mkdir(parents=True); (parent / "config.yaml").write_text("")
    out = tmp_path / "runs/kit/kit_pretrain_heldout"
    (out / "models").mkdir(parents=True)
    if state == "refused":
        (out / ".sigma_stage_refused").mkdir()
    elif state == "unpromoted":
        (out / "sigma_stage" / "models").mkdir(parents=True)
    else:
        (out / "sigma_stage").mkdir(); os.symlink(out / "models", out / "sigma_stage" / "models")
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts/job_kit_pretrain.sh"), "heldout"], capture_output=True, text=True,
                       env={**os.environ, "KIT_RESUME": "1", "CCORCH_PROJECT_DIR": str(tmp_path)})
    assert r.returncode == rc, r.stdout + r.stderr
    assert ("RUN_DONE" in r.stdout) == (rc == 0)

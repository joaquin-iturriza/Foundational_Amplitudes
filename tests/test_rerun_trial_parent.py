"""scripts/job_rerun_trial.sh refuses a fine-tune whose parent is a checkpoint-only copy (no data_stats.json) before it
makes any run dir (2026-12-09: 78 redo825 fine-tunes on Jean Zay failed in run.py on such parents and left run dirs
that block their resubmission)."""
import os, stat, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(tmp_path, parent_files):
    proj = tmp_path / "proj"
    (proj / "sites").mkdir(parents=True)
    (proj / "sites" / "activate.sh").write_text(f'export PROJECT_DIR="{proj}"; export SCRATCH="{tmp_path}/scr"\n')
    par = proj / "runs" / "pre" / "trial_0000"
    (par / "models").mkdir(parents=True)
    (par / "models" / "model_run0_best.pt").write_text("")
    for f in parent_files:
        (par / f).write_text("{}")
    trial = proj / "runs" / "ft" / "trial_0001"
    trial.mkdir(parents=True)
    # the trial names the parent under another site's checkout: the script re-roots it under runs/ here
    (trial / "config.yaml").write_text("fine_tune:\n  pretrained_path: /other/site/runs/pre/trial_0000/models/model_run0_best.pt\n"
                                       "  map_head: true\ndata:\n  train_draw: seed\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    py = bin_ / "python"
    py.write_text(f'#!/bin/bash\necho called >> "{tmp_path}/python_calls"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "CCORCH_PROJECT_DIR": str(proj), "PATH": f"{bin_}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "job_rerun_trial.sh"), "runs/ft/trial_0001", "-", "s43",
                        "seed=43"], env=env, capture_output=True, text=True)
    return r, (tmp_path / "python_calls").exists(), (proj / "runs" / "ft" / "trial_0001_reruns43").exists()


def test_checkpoint_only_parent_refused_before_run_dir(tmp_path):
    r, called, made = _run(tmp_path, [])
    assert r.returncode == 1 and "has no data_stats.json" in r.stdout
    assert not called and not made


def test_whole_parent_runs(tmp_path):
    r, called, _ = _run(tmp_path, ["data_stats.json", "particle_tokenizer.json"])
    assert called, r.stdout + r.stderr

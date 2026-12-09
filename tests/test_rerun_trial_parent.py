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


def _leftover(tmp_path, files, age_min):
    """A run dir left at runs/ft/trial_0001_reruns43 -> $SCRATCH (a FA_RUNS_ON_SCRATCH start), files aged age_min"""
    scr = tmp_path / "scr" / "runs" / "ft" / "trial_0001_reruns43"
    scr.mkdir(parents=True)
    for f in files:
        (scr / f).write_text("x")
    t = __import__("time").time() - 60 * age_min
    for p in [*scr.iterdir(), scr]:
        os.utime(p, (t, t))
    link = tmp_path / "proj" / "runs" / "ft" / "trial_0001_reruns43"
    return scr, link


def _run_with(tmp_path, files, age_min):
    # build the tree once (parent whole), then plant the leftover and run again
    _run(tmp_path, ["data_stats.json"])
    (tmp_path / "python_calls").unlink()
    import shutil
    shutil.rmtree(tmp_path / "scr", ignore_errors=True)
    scr, link = _leftover(tmp_path, files, age_min)
    link.symlink_to(scr)
    env = {**os.environ, "CCORCH_PROJECT_DIR": str(tmp_path / "proj"), "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "job_rerun_trial.sh"), "runs/ft/trial_0001", "-", "s43",
                        "seed=43"], env=env, capture_output=True, text=True)
    return r, (tmp_path / "python_calls").exists(), scr


def test_failed_start_removed_then_runs(tmp_path):
    r, called, scr = _run_with(tmp_path, ["out_0.log"], 30)
    assert "removing failed start" in r.stdout and called and not scr.exists()
    assert "trial_0001_reruns43" in (tmp_path / "scr" / "zz_cc_disk" / "deleted_failed_starts.tsv").read_text()


def test_started_run_kept(tmp_path):
    r, called, scr = _run_with(tmp_path, ["data_stats.json"], 30)
    assert r.returncode == 1 and "exists" in r.stdout and not called and scr.exists()


def test_recent_dir_kept(tmp_path):
    r, called, scr = _run_with(tmp_path, ["out_0.log"], 1)
    assert r.returncode == 1 and not called and scr.exists()


def test_own_target_stats_carried_to_parent_shared(tmp_path):
    """a trial searched before D746 (target_stats: own) reruns on the parent's pooled statistics"""
    _run(tmp_path, ["data_stats.json"])
    cfg = tmp_path / "proj" / "runs" / "ft" / "trial_0001" / "config.yaml"
    cfg.write_text(cfg.read_text().replace("  map_head: true\n", "  map_head: true\n  target_stats: own\n"))
    (tmp_path / "bin" / "python").write_text(f'#!/bin/bash\necho "$@" >> "{tmp_path}/python_calls"\n')
    env = {**os.environ, "CCORCH_PROJECT_DIR": str(tmp_path / "proj"), "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    (tmp_path / "python_calls").unlink()
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "job_rerun_trial.sh"), "runs/ft/trial_0001", "-", "s44",
                        "seed=44"], env=env, capture_output=True, text=True)
    run_call = (tmp_path / "python_calls").read_text().splitlines()[0]
    assert "fine_tune.target_stats=parent_shared" in run_call, r.stdout + r.stderr

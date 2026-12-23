"""job_traj.sh starts a run directory once: a start on an existing directory (a job requeued after a node failure) and
all but one of several simultaneous starts end with exit 4 before any training or read."""
import os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = "runs/ftedge_x/trial_1"


def _start(tmp):
    """One start of the job script, python stubbed: run_trial.py's stub notes itself and makes the run directory late."""
    if not (tmp / "bin").exists():   # written once: a rewrite under a running start hands it an empty or busy file
        (tmp / "sites").mkdir(); (tmp / "bin").mkdir()
        (tmp / "sites" / "activate.sh").write_text('export PROJECT_DIR=%s SCRATCH=%s\n' % (tmp, tmp))
        (tmp / "bin" / "python").write_text('#!/bin/bash\necho "$1" >> %s/calls\ncase "$1" in *run_trial.py) sleep 1; mkdir -p %s/%s/models;; esac\n' % (tmp, tmp, RD))
        (tmp / "bin" / "python").chmod(0o755)
    e = dict(os.environ, CCORCH_PROJECT_DIR=str(tmp), PATH="%s/bin:%s" % (tmp, os.environ["PATH"]))
    return subprocess.Popen(["bash", os.path.join(ROOT, "analysis/ft_edge/job_traj.sh"), RD, "--", "--x"], env=e,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _calls(tmp):
    return (tmp / "calls").read_text().split() if (tmp / "calls").exists() else []


def test_simultaneous_starts_one_trains(tmp_path):
    ps = [_start(tmp_path) for _ in range(6)]
    outs = [p.communicate(timeout=60)[0] for p in ps]
    assert sorted(p.returncode for p in ps) == [0, 4, 4, 4, 4, 4], outs
    assert _calls(tmp_path) == ["sweep/run_trial.py", "analysis/ft_edge/trajectory.py"]


def test_existing_run_dir_refused(tmp_path):
    (tmp_path / RD).mkdir(parents=True)
    p = _start(tmp_path); out = p.communicate(timeout=60)[0]
    assert p.returncode == 4 and "exists" in out and _calls(tmp_path) == []


def test_requeue_after_finished_start_refused(tmp_path):
    p = _start(tmp_path); p.communicate(timeout=60); assert p.returncode == 0
    q = _start(tmp_path); q.communicate(timeout=60)
    assert q.returncode == 4 and len(_calls(tmp_path)) == 2

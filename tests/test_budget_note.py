"""D926 (2026-12-09, "don't ask for costs. Do tell me the costs"): a 200 GPU-h submission passes both budget checks
(submit_guard's and the site gate's) with its cost printed, never refused."""
import os, sqlite3, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

GATE = os.path.join(os.path.expanduser("~"), ".local", "bin", "site_gate.py")


def test_submit_guard_notes_200_gpu_h(tmp_path):
    gpu = tmp_path / "gpu.sh"
    gpu.write_text("#!/bin/bash\n#SBATCH --gres=gpu:1\n#SBATCH --time=10:00:00\npython run.py\n")
    db = str(tmp_path / "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, site TEXT, item TEXT, est_gpu_hours REAL, submitted INTEGER, state TEXT, running_seen INTEGER)")
    c.execute("CREATE TABLE items (project TEXT, id TEXT, est_gpu_hours REAL)")
    c.commit(); c.close()
    g.RUNS_DB = db
    cmd = "site submit auto FA %s --item x --est-gpu-hours 200" % gpu
    g.NOTES.clear()
    assert g.budget(cmd, cmdparse.commands(cmd)) == []
    assert any("200.0 GPU-h" in n and "not refused" in n for n in g.NOTES), g.NOTES


def test_site_gate_passes_200_gpu_h_with_cost(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "sbatch").write_text("#!/bin/sh\necho Submitted batch job 1\n")
    (bindir / "sbatch").chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), PATH="%s:%s" % (bindir, os.environ["PATH"]),
               CCORCH_WORK='{"items": ["x"], "budget": {"project": "P", "cap": 30}}')
    r = subprocess.run([sys.executable, GATE, "sbatch", "--gres=gpu:1", "--time=200:00:00", "--job-name=x", "--wrap=true"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "Submitted" in r.stdout, (r.stdout, r.stderr)
    assert "200.0 GPU-h" in r.stderr and "not refused" in r.stderr, r.stderr

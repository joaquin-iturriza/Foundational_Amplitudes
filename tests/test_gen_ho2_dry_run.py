import subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_dry_run_writes_nothing():
    cmd = ["git", "-C", str(ROOT), "status", "--porcelain", "sweep", "recipes"]
    before = subprocess.run(cmd, capture_output=True, text=True).stdout
    subprocess.run([sys.executable, str(ROOT / "sweep/gen_ho2.py"), "ftu2", "--dry-run"], check=False)
    assert subprocess.run(cmd, capture_output=True, text=True).stdout == before

import os
import subprocess
import sys
import time

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "pack_plots_tree.py")


def _trial(d, old):
    os.makedirs(os.path.join(d, "plots_0"))
    for f in ("a.png", "b.pdf", "per_process_metrics.json"):
        open(os.path.join(d, "plots_0", f), "w").write(f)
    if old:
        t = time.time() - 7200
        for r, _, fs in os.walk(d):
            for f in fs:
                os.utime(os.path.join(r, f), (t, t))


def test_packs_old_trials_and_skips_recent(tmp_path):
    root = tmp_path / "runs"
    _trial(str(root / "fam" / "trial_1"), old=True)
    _trial(str(root / "fam" / "trial_2"), old=False)
    out = subprocess.run([sys.executable, TOOL, "--root", str(root)], capture_output=True, text=True, check=True).stdout
    t1, t2 = root / "fam" / "trial_1", root / "fam" / "trial_2"
    assert (t1 / "plots.tar").exists() and not (t1 / "plots_0" / "a.png").exists()
    assert (t1 / "plots_0" / "per_process_metrics.json").exists()
    assert not (t2 / "plots.tar").exists() and (t2 / "plots_0" / "a.png").exists()
    assert not (root / "fam" / "plots.tar").exists()   # the family holds a recent trial: left alone
    assert "SKIP_RECENT" in out and "packed_units=1" in out

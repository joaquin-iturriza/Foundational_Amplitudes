"""Widen finished drive.py searches' lr window to [c/f, f c], c = the geometric centre of each search's own window,
and record it in its sweep config (search_space low/high, lr_law.applied so apply_lr_law keeps it, n_trials), so the
config names the window the continued search draws from. The state is widened by sweep/extend_sweep.py
(observations kept, --n-new candidates in each added zone); then `drive.py --n-trials <n>` continues the searches.

    python sweep/widen_lr.py <sweep_name> ... [--factor 10] [--n-trials 16] [--n-new 1000] [--dry-run]
"""
import argparse, math, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sweep.dyhpo_sampler import DyHPOSampler  # noqa: E402


def widen_config(text, low, high, n_trials, first=None):
    """The config text with training.lr's window set to [low, high], each bound noting the first window it widened
    (`# widened from <x>`, read by edge_trials.window), lr_law marked applied and n_trials set."""
    old = re.search(r"- name: training\.lr\n  type: float_log\n  low: ([0-9.e-]+)(?:\s+# widened from ([0-9.e-]+))?\n"
                    r"  high: ([0-9.e-]+)(?:\s+# widened from ([0-9.e-]+))?\n", text)
    f_lo, f_hi = (float(old.group(2) or old.group(1)), float(old.group(4) or old.group(3))) if old else first
    text, n = re.subn(r"(- name: training\.lr\n  type: float_log\n)(  low: .*\n  high: .*\n)?",
                      lambda m: f"{m.group(1)}  low: {low:.4g}  # widened from {f_lo:.4g}\n"
                                f"  high: {high:.4g}  # widened from {f_hi:.4g}\n", text)
    assert n == 1, "no training.lr float_log entry"
    text = re.sub(r"(?m)^  applied: .*\n", "", text)
    text = re.sub(r"(?m)^(lr_law:\n(?:  .*\n)*)", lambda m: m.group(1) + f"  applied: [{low:.4g}, {high:.4g}]\n", text)
    text, n = re.subn(r"(?m)^n_trials: \d+$", f"n_trials: {n_trials}", text)
    assert n == 1, "no n_trials"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--factor", type=float, default=10.0)
    ap.add_argument("--n-trials", type=int, default=16)
    ap.add_argument("--n-new", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for name in a.names:
        d = os.path.join(ROOT, "sweeps_local", name)
        s = DyHPOSampler.load(os.path.join(d, "dyhpo_state.pkl"), os.path.join(d, "dyhpo_surrogate"), force_cpu=True)
        lr = next(e for e in s.hp_space if e["name"] == "training.lr")
        c = math.sqrt(lr["low"] * lr["high"])
        low, high = float(f"{c / a.factor:.4g}"), float(f"{c * a.factor:.4g}")
        print(f"{name}: c {c:.4g}, [{lr['low']:.4g}, {lr['high']:.4g}] -> [{low:.4g}, {high:.4g}]", flush=True)
        if a.dry_run:
            continue
        if (lr["low"], lr["high"]) != (low, high):
            from sweep.drive import lock_dir
            lock = lock_dir(d, name)   # no live driver may save over the widened state
            subprocess.run([sys.executable, os.path.join(ROOT, "sweep", "extend_sweep.py"), d, "--param", "training.lr",
                            "--low", repr(low), "--high", repr(high), "--n-new", str(a.n_new)], check=True)
            lock.close()
        cfg = os.path.join(ROOT, "sweep", f"sweep_config_{name}.yaml")
        text = widen_config(open(cfg).read(), low, high, a.n_trials, first=(lr["low"], lr["high"]))   # read before open(w) truncates it
        open(cfg, "w").write(text)


if __name__ == "__main__":
    main()

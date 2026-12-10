"""Run one cell of a sweep config at FIXED hyperparameters instead of a DyHPO suggestion: the A/B protocol's
cheap shortcut (CLAUDE.md, A/B testing: the new setting at the baseline's best HPs). The run is built by
run_trial.build_command from the sweep config's fixed_params plus the given HPs, so it is the same run a
sweep trial would be; its result JSON (val_loss = the best checkpoint's val_loss_no_reg) goes to
<sweep_dir>/<name>/results/fixed.json.
    python sweep/run_fixed_hp.py --config sweep/<cfg>.yaml --name <cell name> --steps T key=value [key=value ...]
"""
import argparse, os, subprocess, sys, time
import yaml
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import siteconf
from run_trial import build_command


def set_aside_stale(run_dir, result=None):
    """A run dir left by an attempt that did not finish makes run.py refuse ("already exists"): it is moved aside,
    never deleted, so a resubmission starts fresh. Unfinished: its result file `result` is missing (FA-jeanzay-d12f6c21
    timed out holding a best-so-far model), or, with no result file named, nothing under models/ (FA-jeanzay-520f6398,
    OOM-killed). A finished run is left alone. Returns the new path, or None."""
    m = os.path.join(run_dir, "models")
    done = os.path.exists(result) if result else (os.path.isdir(m) and os.listdir(m))
    if not os.path.isdir(run_dir) or done:
        return None
    # a live run of the same name (submitted twice) keeps writing: no marker file exists, so the mtime rule
    newest = max(os.path.getmtime(os.path.join(run_dir, f)) for f in ["", *os.listdir(run_dir)])
    if time.time() - newest < 900:
        print(f"run_fixed_hp: {run_dir} modified in the last 15 min, not moved aside (a live run?)", flush=True)
        return None
    k = 1
    while os.path.exists(f"{run_dir}.failed{k}"):
        k += 1
    os.rename(run_dir, f"{run_dir}.failed{k}")
    print(f"run_fixed_hp: unfinished run dir moved to {run_dir}.failed{k}", flush=True)
    return f"{run_dir}.failed{k}"


def _val(v):
    """integers (seed) stay integers, numbers become floats, anything else (true/false) stays a string"""
    if v.lstrip("-").isdigit():
        return int(v)
    try:
        return float(v)
    except ValueError:
        return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, required=True); ap.add_argument("hp", nargs="*")
    a = ap.parse_args()
    cfg = siteconf.resolve(yaml.safe_load(open(a.config)))
    cfg["sweep_name"] = a.name
    hp = {k: _val(v) for k, v in (x.split("=", 1) for x in a.hp)}
    out = os.path.join(siteconf.SWEEP_DIR, a.name); os.makedirs(os.path.join(out, "results"), exist_ok=True)
    run_dir = os.path.join(siteconf.PROJECT_DIR, "runs", a.name)
    result = os.path.join(out, "results", "fixed.json")
    set_aside_stale(run_dir, result)
    cmd = build_command(cfg, hp, run_dir, 0, result, a.steps, increment_steps=a.steps)
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))

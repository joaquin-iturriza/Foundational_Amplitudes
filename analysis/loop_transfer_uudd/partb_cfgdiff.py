"""loop_transfer_uudd step 37 Part B (repo-reviewer FIX at a848a2a92): each B2 arm's resolved run config (sweep/run_trial.py's
command from submit_edge.py's hp, `run.py --cfg job` in .venv-cpu) against its control's frozen config.yaml (the F
reruns trial_<k>_rerunfbs<s>, read from the site), so the arm differs from its control only in its own keys.
    python analysis/loop_transfer_uudd/partb_cfgdiff.py <dir with ft_d4.yaml ft_d6.yaml scr_d4.yaml scr_d6.yaml>
Exit 1 if any key outside the arm's own and the run's bookkeeping differs."""
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import submit_edge as E  # noqa: E402

OWN = {"Sinp": {"data.input_stats_from", "data.input_stats_parts", "data.offshell_stats"}}   # FnoLD: submit_pt.py, one override on its control
# the run's bookkeeping: where it writes, its names and indices, its checkpoint steps, the step count it is told twice
BOOK = ("run_dir", "base_dir", "exp_name", "run_name", "warm_start_idx", "training.result_path", "training.is_dyhpo_run",
        "training.increment_steps", "training.save_model_at_steps", "training.save_model_at_steps_dir", "plot",
        "data.processes_file", "fine_tune.pretrained_path",
        "data.dataset", "data.amp_orders", "data.memmap_in_ram", "run_idx")   # filled at run time (first run of this script)


def same(k, a, b):
    """equal as written; training.lr to 1e-6 relative (the control's config rounds it, 1e-9 apart on the first run)"""
    if k == "training.lr" and a is not None and b is not None:
        return abs(float(a) - float(b)) <= 1e-6 * abs(float(a))
    return str(a) == str(b)


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out


def resolved(j):
    c = yaml.safe_load(open(f"{R}/sweep/sweep_config_{j['sweep']}.yaml"))
    hp = {**j["hp"], "seed": j["seed"]}
    cmd = [sys.executable, "run.py", "local=none"] + [f"{k}={v}" for k, v in c["fixed_params"].items()
                                                      if k != "training.iterations"]
    cmd += [f"{k}={v}" for k, v in hp.items()] + [f"training.iterations={j['t_steps']}", "--cfg", "job"]
    env = dict(os.environ, PROJECT_DIR=R, DATA_DIR=os.environ.get("DATA_DIR", f"{R}/data"))
    r = subprocess.run(cmd, cwd=R, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return flat(yaml.safe_load(r.stdout[r.stdout.index("exp_type"):]))


def main():
    ctl_dir, bad = sys.argv[1], 0
    for j in E.jobs():
        if j["arm"] not in OWN or j["seed"] != 42:
            continue
        ctl = flat(yaml.safe_load(open(os.path.join(ctl_dir, f"{E.CFG[j['arm']]}_d{j['k']}.yaml"))))
        arm = resolved(j)
        diff = {k for k in set(ctl) | set(arm) if not same(k, ctl.get(k), arm.get(k))}
        other = sorted(k for k in diff - OWN[j["arm"]] if not k.startswith(BOOK) and k not in ("seed", "data.seed"))
        for k in sorted(diff & OWN[j["arm"]]):
            print(f"d{j['k']} {j['arm']} own   {k}: {ctl.get(k)} -> {arm.get(k)}")
        for k in other:
            print(f"d{j['k']} {j['arm']} OTHER {k}: {ctl.get(k)} -> {arm.get(k)}")
        bad += len(other)
    print("PARTB_CFGDIFF", "ok" if not bad else f"{bad} other keys differ")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()

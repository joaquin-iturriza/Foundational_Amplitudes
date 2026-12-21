"""loop_transfer_uudd step 37 Part B (repo-reviewer FIX at a848a2a92): each B2 arm's resolved run config (sweep/run_trial.py's
command from submit_edge.py's hp, `run.py --cfg job` in .venv-cpu) against its control's frozen config.yaml (the F
reruns trial_<k>_rerunfbs<s>, read from the site), so the arm differs from its control only in its own keys.
    python analysis/loop_transfer_uudd/partb_cfgdiff.py <dir with scr_d4.yaml scr_d6.yaml>          Sinp, SPT vs S at B2
    python analysis/loop_transfer_uudd/partb_cfgdiff.py repair <dir with edge35_{S,SP,SatF}_d4.yaml>  the step-35 repair
        (--idx-add 200, drop_properties []) against step 35's own read runs (Jean Zay, idx+100)
    python analysis/loop_transfer_uudd/partb_cfgdiff.py pt <dir with L22ddg.yaml>   P_T against ltu_pre_vb_L22ddg's run
Exit 1 if any key outside the arm's own and the run's bookkeeping differs (design-reviewer FIX on rev 3.1: every launched
config diffed against the run it is compared with)."""
import os
import re
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, R)
sys.path.insert(0, HERE)
import submit_edge as E  # noqa: E402

OWN = {"Sinp": {"data.input_stats_from", "data.input_stats_parts", "data.offshell_stats"},   # FnoLD: submit_pt.py, one override on its control
       "SPT": {"data.target_stats_from"}, "Sb2": set()}
CTL = {"Sinp": "scr", "SPT": "scr", "Sb2": "scr"}   # both against S at B2 (SPT's config is the sp one, its control is S)
REPAIR = {"S": {"data.drop_properties"}, "SP": {"data.drop_properties"}, "SatF": {"data.drop_properties"}}
# P_T against L22ddg: the new pool (recipe), the cache rule, its own name
PT_OWN = {"data.processes_file", "data.require_cache", "sweep_name"}
# data.train_draw: L22ddg predates D907 (no key: the first rows); P_T pins prefix
# the run's bookkeeping: where it writes, its names and indices, its checkpoint steps, the step count it is told twice
BOOK = ("run_dir", "base_dir", "exp_name", "run_name", "warm_start_idx", "training.result_path", "training.is_dyhpo_run",
        "training.increment_steps", "training.save_model_at_steps", "training.save_model_at_steps_dir", "plot",
        "data.dataset", "data.amp_orders", "data.memmap_in_ram", "run_idx",   # filled at run time (first run of this script)
        "mlflow.")   # paths under base_dir/exp_name (resolved here, interpolations in a saved config)


def same(k, a, b):
    """equal as written; training.lr to 1e-6 relative (the control's config rounds it, 1e-9 apart on the first run)"""
    if k == "training.lr" and a is not None and b is not None:
        return abs(float(a) - float(b)) <= 1e-6 * abs(float(a))
    if k == "data.train_draw" and {str(a), str(b)} <= {"None", "prefix"}:   # no key (pre-D907) reads the first rows
        return True
    root = lambda v: re.sub(r"^\S*?/(runs|recipes)/", r"\1/", str(v))   # a site's absolute checkout path = ${PROJECT_DIR}/
    return root(a) == root(b)


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out


def resolved(j):
    c = yaml.safe_load(open(f"{R}/sweep/sweep_config_{j['sweep']}.yaml"))
    hp = {**j["hp"], "seed": j["seed"], **({} if j.get("arm") in E.B2_ARMS + (None,) else {"data.train_draw": "prefix"})}
    # the launched command itself (repo-reviewer FIX at 6fbd7b4fa): run_trial's own parse_hp (YAML, ${PROJECT_DIR}
    # expansion) and build_command (fixed_params, format_value, ++), so a value the launch changes is diffed as launched
    sys.path.insert(0, os.path.join(R, "sweep"))
    from run_trial import build_command, parse_hp, load_config
    cfg = load_config(f"{R}/sweep/sweep_config_{j['sweep']}.yaml")
    cfg["paths"] = {**(cfg.get("paths") or {}), "project_dir": R}
    hp = parse_hp([f"{k}={v}" for k, v in hp.items()])
    run = build_command(cfg, hp, "RUN_DIR", 0, "RESULT", j["t_steps"], increment_steps=j["t_steps"])
    cmd = [sys.executable, "run.py", *run[2:], "--cfg", "job", "--resolve"]   # --resolve: an unresolvable interpolation fails here
    env = dict(os.environ, PROJECT_DIR=R, DATA_DIR=os.environ.get("DATA_DIR", f"{R}/data"))
    r = subprocess.run(cmd, cwd=R, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return flat(yaml.safe_load(r.stdout[r.stdout.index("exp_type"):]))


def report(tag, ctl, arm, own):
    diff = {k for k in set(ctl) | set(arm) if not same(k, ctl.get(k), arm.get(k))}
    other = sorted(k for k in diff - own if not k.startswith(BOOK) and k not in ("seed", "data.seed"))
    for k in sorted(diff & own):
        print(f"{tag} own   {k}: {ctl.get(k)} -> {arm.get(k)}")
    for k in other:
        print(f"{tag} OTHER {k}: {ctl.get(k)} -> {arm.get(k)}")
    return len(other)


def main():
    mode = sys.argv[1] if sys.argv[1] in ("repair", "pt") else "partb"
    d, bad = sys.argv[-1], 0
    load = lambda f: flat(yaml.safe_load(open(os.path.join(d, f))))
    if mode == "pt":
        j = dict(sweep="ltu_pre_vb_L22uuddgtree", hp={"training.lr": 1.33e-3}, seed=42, t_steps=64000, arm=None)
        bad += report("P_T", load("L22ddg.yaml"), resolved(j), PT_OWN)
    for j in E.jobs():
        if j["seed"] != 42:
            continue
        if mode == "partb" and j["arm"] in OWN:
            bad += report(f"d{j['k']} {j['arm']}", load(f"{CTL[j['arm']]}_d{j['k']}.yaml"), resolved(j), OWN[j["arm"]])
        if mode == "repair" and j["arm"] in REPAIR and j["k"] == 4:
            bad += report(f"d4 {j['arm']}", load(f"edge35_{j['arm']}_d4.yaml"), resolved(j), REPAIR[j["arm"]])
    print("PARTB_CFGDIFF", mode, "ok" if not bad else f"{bad} other keys differ")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()

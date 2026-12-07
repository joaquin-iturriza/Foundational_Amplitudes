#!/usr/bin/env python3
"""preproc_settle step 18 (D672 b, D674): the production runs of one model once its Z+4g search has ended.

    python analysis/preproc_settle/zngarch_launch.py <lloca|slim> --hours h1,h2,h3,h4 [--dry]

Reads the search's best trial (lowest val_loss among observed trials, sweeps_local/preproc_zngarch_<m>_z4g/
driver_state.json), then submits through scripts/job_kit.sh, at site pick's allotment:
  - the best trial's scoring (KIT_SCORE_ONLY on its trial dir: kit_predict on the 5e5 test events): the n=4
    heteroscedastic cell is the best trial itself;
  - 7 runs at the best trial's HPs: n=1..3 heteroscedastic, n=1..4 MSE, 2e5 steps on Suprio's uq2 split.
Every other setting is the search's fixed_params (sweep/sweep_config_preproc_zngarch_<m>_z4g.yaml)."""
import argparse
import json
import os
import re
import subprocess

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCS = {1: "zg", 2: "zgg", 3: "zggg", 4: "zgggg"}
BASE = {"lloca": "analysis/preproc_settle/zng_lloca_base", "slim": "analysis/preproc_settle/zng_slim_base"}
# job_kit.sh sets these itself (data, recipe, dtype, selection, seed, steps); the rest of fixed_params is passed on
OWN = {"data.source", "data.processes_file", "data.train_subsample", "data.eval_subsample", "data.memmap",
       "training.dtype", "training.heterosc_select", "evaluation.train_subsample", "seed", "plot", "warm_start_idx",
       "fine_tune.pretrained_path", "training.loss"}


def best_trial(sweep):
    st = json.load(open(os.path.join(ROOT, "sweeps_local", sweep, "driver_state.json")))["trials"]
    ok = [t for t in st.values() if t.get("status") == "observed" and t.get("val_loss") is not None]
    assert ok, f"{sweep}: no observed trial"
    return min(ok, key=lambda t: t["val_loss"]), len(ok)


EDGE = 0.1   # a searched value within this fraction of its window (log scale for float_log) is at the edge


def at_edge(hp, space):
    """[(name, position in its window)] of the searched floats of `hp` within EDGE of a window end: the design's rule,
    a best trial at a window edge is a finding fixed before any production run (preproc_settle step 18)"""
    import math
    out = []
    for d in space:
        if d["type"] not in ("float_log", "float_uniform") or d["name"] not in hp:
            continue
        f = math.log if d["type"] == "float_log" else (lambda x: x)
        x = (f(float(hp[d["name"]])) - f(d["low"])) / (f(d["high"]) - f(d["low"]))
        if x < EDGE or x > 1 - EDGE:
            out.append((d["name"], round(x, 3)))
    return out


def pick(n, hours):
    out = subprocess.run(["site", "pick", "FA", "--jobs", str(n), "--hours", "%.2f" % hours, "--mem", "32G", "--cpus", "4",
                          "--allow-jeanzay", "--json", "--no-record"], cwd=ROOT, stdout=subprocess.PIPE, text=True, errors="replace").stdout
    plan = json.loads(out)["plan"]
    sites = [s for s, k in plan.items() for _ in range(k)]
    assert len(sites) >= n, f"site pick allotted {plan} for {n} jobs"
    return sites


def submit(site, name, hours, env, args, dry):
    cmd = ["site", "submit", site, "FA", "scripts/job_kit.sh", "--item", "preproc_settle", "--allow-dirty",
           "--est-gpu-hours", "%.2f" % hours, "--disk-gb", "0.1", "--note", "preproc_settle " + name,
           "--hdr=--time=%02d:00:00" % int(hours * 1.3 + 1), "--hdr=--mem=32G"]
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    cmd += ["--"] + args
    print(" ".join(cmd), flush=True)
    if dry:
        return None
    out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout
    m = re.findall(r"FA-[a-z0-9]+-[0-9a-f]{8}", out)   # site names carry digits (ccin2p3)
    print(out.strip().splitlines()[-1] if out.strip() else "(no output)", flush=True)
    if m:
        subprocess.run(["python3", "tools/plan.py", "run", "preproc_settle", m[-1]], cwd=ROOT)
        return m[-1]
    print(out, flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(BASE))
    ap.add_argument("--hours", required=True, help="wall hours per run at n=1..4 (the smoke's step rate)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sweep", default=None, help="another search of the same model (the smoke, for a --dry check)")
    a = ap.parse_args()
    hours = [float(x) for x in a.hours.split(",")]
    assert len(hours) == 4
    sweep = a.sweep or f"preproc_zngarch_{a.model}_z4g"
    cfg = yaml.safe_load(open(os.path.join(ROOT, "sweep", f"sweep_config_{sweep}.yaml")))
    best, n_obs = best_trial(sweep)
    assert n_obs == cfg["n_trials"], f"{sweep}: {n_obs} of {cfg['n_trials']} trials observed"
    keys = [f"++{k}={v}" for k, v in cfg["fixed_params"].items() if k not in OWN]
    keys += [f"++{k}={v}" for k, v in best["hp"].items()]
    print(f"{sweep}: best trial hp{best['hp_idx']:04d} ({best['rid']}, {best['site']}) val_loss {best['val_loss']:.6g}",
          flush=True)
    edge = at_edge(best["hp"], cfg["search_space"])
    assert a.dry or not edge, f"{sweep}: the best trial sits at a window edge {edge}: widen and extend the search first"
    runs = [(n, "HETEROSC") for n in (1, 2, 3)] + [(n, "MSE") for n in (1, 2, 3, 4)]
    sites = pick(len(runs), max(hours))
    env = {"KIT_PARENT": BASE[a.model], "KIT_NTEST": "500000"}
    ids = {}
    tdir = f"runs/{sweep}/trial_{best['hp_idx']:04d}"
    ids["score_best"] = submit(best["site"], f"zngarch_{a.model}_score_best", 0.5,
                               dict(env, KIT_SCORE_ONLY="1", KIT_SCORE_DIR=tdir),
                               ["kit_uq2_zgggg__me2", "1000000", "200000", "A"], a.dry)
    for (n, loss), site in zip(runs, sites):
        name = f"preproc_zngarch_{a.model}_n{n}_{'het' if loss == 'HETEROSC' else 'mse'}"
        ids[name] = submit(site, name, hours[n - 1], env,
                           [f"kit_uq2_{PROCS[n]}__me2", "1000000", "200000", "A", "tag=" + name,
                            f"training.loss={loss}"] + keys, a.dry)
    print("ZNGARCH_IDS " + json.dumps(ids), flush=True)
    assert all(ids.values()) or a.dry, f"a submission failed: {ids}"


if __name__ == "__main__":
    main()

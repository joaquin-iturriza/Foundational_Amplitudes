"""Plan loop_transfer_uudd step 35 (D844 "We need to understand why nothing is transfering here in this example"):
ft_edge's decomposition of the fine-tune path (analysis/ft_edge/submit_step2.py, steps 2, 6 and 8) on one-loop
u u~ -> d d~ g, parent ltu_pre_vb_L22 (the one-loop 2->2 pretraining the ftLvbpropsrch searches fine-tune from),
D_train 10^2 and 10^3, seeds 42-44, each run then read along its checkpoints by analysis/ft_edge/trajectory.py in the
same job (analysis/ft_edge/job_traj.sh).
  S     scratch at its search's pick (scrvbpropsrch)      F     fine-tune at its search's pick (ftLvbpropsrch)
  SP    S with the target standardized by the parent's pooled (mu, sigma) (the standardization alone)
  NatS  the fine-tune path from a fresh muP init (shrink_perturb [0,1]), S's lr and batch, layer_decay 1
  FatS  the fine-tune path from the parent's weights, S's lr and batch, layer_decay 1
  SatF  scratch at F's lr and batch
The fine-tune configs fix fine_tune.lr_scale 1.0, so an arm's training.lr is the pick's own. Every run reads the pool's
first rows (data.train_draw=prefix, D921), as the searches' runs did.
    python analysis/loop_transfer_uudd/submit_edge.py --site <site> [--dry] [--only REGEX]"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import uuddg_read as U  # noqa: E402

P = U.P
KS = (4, 6)
SEEDS = (42, 43, 44)
ARMS = ("S", "F", "SP", "NatS", "FatS", "SatF")
CFG = {"S": "scr", "SatF": "scr", "SP": "sp", "F": "ft", "NatS": "ft", "FatS": "ft"}
OUT = os.path.join(HERE, "data", "edge_runs.json")


def pick(a, k):
    """(trial dir, its searched HPs) of the search's best trial (uuddg_read.tag, the cells' rule)"""
    sw, tr = U.tag(a, k, 42).split("__")
    st = json.load(open(f"{R}/sweeps_local/{sw}/driver_state.json"))["trials"]
    v = next(x for x in (st.values() if isinstance(st, dict) else st) if x.get("hp_idx") == int(tr.split("_")[1]))
    return f"runs/{sw}/{tr}", dict(v["hp"])


def jobs():
    out = []
    for k in KS:
        (sd, s), (fd, f) = pick("scrvbpropsrch", k), pick("ftLvbpropsrch", k)
        assert set(s) == set(f) == {"training.lr", "training.batchsize"}, (s, f)
        for ai, arm in enumerate(ARMS):
            hp = dict(f if arm in ("F", "SatF") else s)
            if arm in ("NatS", "FatS"):
                hp["fine_tune.layer_decay"] = 1.0
            if arm == "NatS":
                hp["fine_tune.shrink_perturb"] = "[0.0,1.0]"
            name = f"ltumk_edge_{CFG[arm]}_{P}_d{k}"
            c = yaml.safe_load(open(f"{R}/sweep/sweep_config_{name}.yaml"))
            T = int(c["fidelity_schedule"]["t_steps"][0])
            assert c["fixed_params"].get("fine_tune.lr_scale", 1.0) == 1.0, name
            ck = sorted({int(x) for x in np.round(np.geomspace(1, T, 25))})   # ft_edge's 24 log-spaced checkpoints
            for si, seed in enumerate(SEEDS):
                out.append(dict(k=k, arm=arm, seed=seed, sweep=name, hp=hp, idx=10 * ai + si, t_steps=T, ckpt=ck,
                                source=fd if CFG[arm] == "ft" else sd))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default=None, help="regex on 'd<k> <arm> <seed>'")
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--idx-add", type=int, default=0, help="a rerun under trial indices idx + this (100: the second attempt)")
    ap.add_argument("--adopt", action="store_true", help="record runs already submitted (the registry's notes) without submitting")
    a = ap.parse_args()
    # the parent ltu_pre_vb_L22 and the u u~ -> d d~ g smix pools are on both (site run ls, 2026-12-14); the picks'
    # trial dirs (trajectory.py --source, a config diff) ran on Jean Zay
    assert a.site in ("jeanzay", "ccin2p3"), a.site
    taken = {r["run_dir"] for r in json.load(open(OUT))} if os.path.exists(OUT) else set()
    done = []
    for j in jobs():
        tag = f"d{j['k']} {j['arm']} {j['seed']}"
        if a.only and not re.search(a.only, tag):
            continue
        j["idx"] += a.idx_add
        rd = f"runs/{j['sweep']}/trial_{j['idx']:04d}"
        if rd in taken and not a.dry:   # already out (OUT): a rerun of the submitter sends only the rest
            print(tag, rd, "already submitted"); continue
        hp = {**j["hp"], "seed": j["seed"], "data.train_draw": "prefix",
              "training.save_model_at_steps": "[" + ",".join(map(str, j["ckpt"])) + "]"}
        cmd = ["site", "submit", a.site, "FA", "analysis/ft_edge/job_traj.sh", "--item", "loop_transfer_uudd",
               "--est-gpu-hours", "0.5", *(["--no-sync", "--allow-stale"] if a.no_sync else []), "--disk-gb", "0.25",
               "--note", f"loop_transfer_uudd step 35 {tag}" + (f" idx+{a.idx_add}" if a.idx_add else ""), "--hdr=--time=01:00:00", "--hdr=--cpus-per-task=4",
               "--", rd, *(["--source", j["source"]] if a.site == "jeanzay" else []),
               "--", "--sweep-config", f"sweep/sweep_config_{j['sweep']}.yaml", "--detached",
               "--trial-idx", str(j["idx"]), "--hp-idx", str(j["idx"]), "--t-steps", str(j["t_steps"])]
        if a.site == "ccin2p3":
            cmd.insert(cmd.index("--hdr=--cpus-per-task=4"), "--hdr=--mem=16G")
        for key, v in hp.items():
            cmd += ["--hp", f"{key}={v}"]
        print(tag, rd, json.dumps(hp))
        if a.adopt:   # a run the registry has under this job's note, never recorded here
            import sqlite3
            row = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db")).execute(
                "select id, site from runs where note = ? order by submitted desc", (f"loop_transfer_uudd step 35 {tag}",)).fetchone()
            if row and rd not in taken:
                old = json.load(open(OUT)) if os.path.exists(OUT) else []
                json.dump(old + [dict(j, run_dir=rd, site=row[1], rid=row[0], err=None)], open(OUT, "w"), indent=1)
                print("   adopted", row[0])
            continue
        if a.dry:
            print("  " + " ".join(cmd))
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"\brun\s+(FA-\S+)", r.stdout + r.stderr)
        done.append(dict(j, run_dir=rd, site=a.site, rid=m.group(1) if m else None, err=None if m else (r.stdout + r.stderr)[-400:]))
        print("  ", done[-1]["rid"] or done[-1]["err"], flush=True)
        # written after every submission: a submitter killed mid-batch (2026-12-14: 19 of 36 out, none recorded) keeps its record
        old = json.load(open(OUT)) if os.path.exists(OUT) else []
        json.dump(old + done[-1:], open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

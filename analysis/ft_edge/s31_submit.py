"""Submit step 31's fixed-setting runs (step31_design.txt) on CC: the five arms on one-loop b b~ -> Z Z at the pick
of the search ftedge_s31_scr_bbx_zz_nlo, once the gate passed (data/s31_gate.json, the pick's read by job_outputs.sh), and S, SP, LP on one-loop t t~ at other training sizes, through
job_traj.sh (train, then the read of every checkpoint). Runs recorded in data/step31_runs.json.
    python3 analysis/ft_edge/s31_submit.py --part B|C [--dry] [--only REGEX] [--idx-add N] [--extra-seeds]
"""
import argparse, json, math, os, re, subprocess

import yaml

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = f"{R}/analysis/ft_edge/data/step31_runs.json"
SEEDS, T, LR0 = (43, 44, 45, 46), 8500, 0.007817   # source: the design; LR0: training.lr of the fine-tune configs
SRCH = "ftedge_s31_scr_bbx_zz_nlo"
RHO = 9.6   # source: the design, sigma_parent / sigma_own on one-loop b b~ -> Z Z
GATE = 8.8e-5   # source: the design, 1e-5 x 21.4 / 2.4
TT = {"training.batchsize": 385, "training.lr": 0.0018284819059873334}   # step 7's trial 1915, as steps 11 and 17


def pick():
    """of the search's first 8 trials: step 32 extended the search after its arms had run at this pick"""
    tr = list(json.load(open(f"{R}/sweeps_local/{SRCH}/driver_state.json"))["trials"].values())
    tr = [v for v in tr if v["idx"] < 8]
    assert len(tr) == 8 and all(v["status"] in ("observed", "failed") for v in tr), "the search has not ended"
    best = min((v for v in tr if v["status"] == "observed"), key=lambda v: v["val_loss"])
    hp = best["hp"]
    for x in yaml.safe_load(open(f"{R}/sweep/sweep_config_{SRCH}.yaml"))["search_space"]:
        u = math.log(hp[x["name"]] / x["low"]) / math.log(x["high"] / x["low"])
        # source: the design, step 7's edge rule; the batch's top is the whole training sample, no window to extend
        assert u > 0.05 and (u < 0.95 or x["name"] == "training.batchsize") or len(tr) >= 11, f"{x['name']} at the window's edge ({u:.3f}): extend it by 3 trials first"
    return hp, best["hp_idx"]


def gate(hp_idx, path=f"{R}/analysis/ft_edge/data/s31_gate.json"):
    """the design's gate, read once: E(S) of the pick at step 8500"""
    g = json.load(open(path))
    assert re.search(rf"{SRCH}/trial_0*{hp_idx}$", g["run_dir"].rstrip("/")), f"{path} reads {g['run_dir']}, not the pick {hp_idx}"
    e = [x["med_r"] for x in g["steps"] if x["step"] == T]
    assert len(e) == 1 and e[0] <= GATE, f"the gate is not passed: E(S) = {e} against {GATE}: no arm goes out on this process"
    print(f"gate passed: E(S) = {e[0]:.3g} <= {GATE}")


def ft(hp, **kw):
    return {"training.batchsize": hp["training.batchsize"], "fine_tune.lr_scale": hp["training.lr"] / LR0,
            "fine_tune.layer_decay": 1.0, "fine_tune.linear_probe": "true", **kw}


def jobs(part, hp):
    """(sweep, arm, hp overrides, first trial index)"""
    if part == "B":
        return [(SRCH, "S", hp, 13100), ("ftedge_s31_sp_bbx_zz_nlo", "SP", hp, 13110), ("ftedge_s31_spw_bbx_zz_nlo", "SPw", hp, 13120),
                ("ftedge_s31_ft_bbx_zz_nlo", "LP", ft(hp), 13130),
                ("ftedge_s31_ft_bbx_zz_nlo", "LPs", ft(hp, **{"fine_tune.head_lr_scale": repr(1 / RHO)}), 13140)]
    t = "ee_ttbar_nlo"
    return [(f"ftedge_s31_{c}_{t}_d{d}", f"{a} d{d}", TT if a != "LP" else ft(TT), 13200 + 100 * (d - 3) + 10 * i)
           for d in (3, 4) for i, (a, c) in enumerate((("S", "scr"), ("SP", "sp"), ("LP", "ft")))]


def submit(rows, part, step, out, ck, wall, idx_add=0, only="", dry=False, est="0.4"):
    """rows: [(sweep, arm, hp overrides, first trial index, seeds)], one job_traj.sh run a seed, recorded in out"""
    done = json.load(open(out)) if os.path.exists(out) else []
    taken = {r["run_dir"] for r in done if r["rid"]}
    for sweep, arm, over, i0, seeds in rows:
        for i, s in enumerate(seeds):
            if not re.search(only, f"{arm} {s}"):
                continue
            idx = i0 + i + idx_add
            rd = f"runs/{sweep}/trial_{idx}"
            assert rd not in taken, f"{rd} is submitted: a rerun takes --idx-add 4"
            cmd = ["site", "submit", "ccin2p3", "FA", "analysis/ft_edge/job_traj.sh", "--item", "ft_edge", "--est-gpu-hours", est,
                   "--allow-dirty", "--disk-gb", "0.25", "--note", f"ft_edge step {step} {arm} seed {s}", f"--hdr=--time={wall}",
                   "--hdr=--cpus-per-task=4", "--hdr=--mem=16G", "--", rd, "--", "--sweep-config", f"sweep/sweep_config_{sweep}.yaml",
                   "--detached", "--trial-idx", str(idx), "--hp-idx", str(idx), "--t-steps", str(T)]
            for k, v in {**over, "seed": s, "training.save_model_at_steps": "[" + ",".join(map(str, ck)) + "]"}.items():
                cmd += ["--hp", f"{k}={v}"]
            print(arm, s, rd, json.dumps(over))
            if dry:
                continue
            r = subprocess.run(cmd, capture_output=True, text=True)
            m = re.search(r"\brun\s+(FA-\S+)", r.stdout + r.stderr)
            done = json.load(open(out)) if os.path.exists(out) else []   # read again: another part's call may have written since
            done.append(dict(part=part, arm=arm, seed=s, sweep=sweep, hp=over, idx=idx, t_steps=T, run_dir=rd,
                             rid=m.group(1) if m else None, err=None if m else (r.stdout + r.stderr)[-1500:]))
            json.dump(done, open(out, "w"), indent=1)
            print("  ", done[-1]["rid"] or done[-1]["err"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("B", "C"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--idx-add", type=int, default=0, choices=(0, 4), help="4: a rerun under new trial indices")
    ap.add_argument("--extra-seeds", action="store_true", help="S and LP of part B at seeds 47-50 (the design: c1 costs, w not resolved), trial indices from +50")
    a = ap.parse_args()
    if a.extra_seeds:
        assert a.part == "B" and not a.only, "the extra seeds are S and LP of part B"
        a.only, a.idx_add = "^(S|LP) ", a.idx_add + 50
    seeds = (47, 48, 49, 50) if a.extra_seeds else SEEDS
    ck = sorted({round(T ** (i / 24)) for i in range(25)})   # source: steps 2 to 17, 25 log-spaced points
    hp = TT
    if a.part == "B":
        hp, idx = pick()
        gate(idx)
    submit([(*r, seeds) for r in jobs(a.part, hp)], a.part, 31, OUT, ck, "00:50:00", a.idx_add, a.only, a.dry)


if __name__ == "__main__":
    main()

"""fg_preproc fine-tune comparison (design passed 2026-12-14T20:14): each fgft_full_ search's pick (lowest val_loss_no_reg
over its observed trials) rerun at seeds 42, 43, 44 through the search's own config and launch path (sweep/trial_job.sh,
as sweep/drive.py submits a trial), only the seed and the pick's HPs set.

    python analysis/fg_preproc/ft_rerun.py --site <site> <search> ...   [--dry]
Run dirs runs/<search>/trial_<9000 + seed>; submissions appended to data/ft_rerun_runs.json.
A search with fewer than its n_trials ended trials refuses (it is not done)."""
import argparse, json, os, re, subprocess

import yaml

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEEDS = (42, 43, 44)
IDX0 = 9000   # trial indices 9042-9044: above every hp index of the 2000 candidates
OUT = os.path.join(R, "analysis", "fg_preproc", "data", "ft_rerun_runs.json")


def pick(search):
    """(hp dict, trial record) of the search's lowest observed val_loss; refuses an unfinished search"""
    tr = list(json.load(open(f"{R}/sweeps_local/{search}/driver_state.json"))["trials"].values())
    n = yaml.safe_load(open(cfg_path(search)))["n_trials"]
    assert sum(v.get("status") in ("observed", "failed") for v in tr) >= n, f"{search}: fewer than {n} trials ended"
    ok = [v for v in tr if v.get("status") == "observed" and v.get("val_loss") is not None]
    best = min(ok, key=lambda v: v["val_loss"])
    return dict(best["hp"]), best


def cfg_path(search):
    return f"{R}/sweep/sweep_config_{search.replace('fgft_full_', 'fgft_')}.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="a subset, to resubmit a refused submission")
    ap.add_argument("searches", nargs="+")
    a = ap.parse_args()
    old = json.load(open(OUT)) if os.path.exists(OUT) else []
    taken = {r["run_dir"] for r in old if r.get("rid")}
    done = []
    for s in a.searches:
        c = yaml.safe_load(open(cfg_path(s)))
        assert c["sweep_name"] == s, (s, c["sweep_name"])
        hp, best = pick(s)
        T = c["fidelity_schedule"]["t_steps"][0]
        for seed in map(int, a.seeds.split(",")):
            idx = IDX0 + seed
            rd = f"runs/{s}/trial_{idx:04d}"
            assert a.dry or rd not in taken, f"{rd} already submitted"
            cmd = ["site", "submit", a.site, "FA", "sweep/trial_job.sh", "--item", "fg_preproc", "--est-gpu-hours", "1.3",
                   "--no-sync", "--allow-stale",   # site sync first: other agents' uncommitted files block a sync here
                   "--disk-gb", "0.3", "--note", f"fgft rerun {s} seed {seed} (pick trial {best['idx']}, hp {best['hp_idx']})",
                   f"--hdr=--time={c['cluster']['time']}", "--hdr=--cpus-per-task=4",
                   *(["--hdr=--mem=32G"] if a.site == "ccin2p3" else []),
                   "--", "--sweep-config", f"sweep/{os.path.basename(cfg_path(s))}", "--detached",
                   "--trial-idx", str(idx), "--hp-idx", str(idx), "--t-steps", str(T)]
            for k, v in {**hp, "seed": seed}.items():
                cmd += ["--hp", f"{k}={v}"]
            print(s, seed, rd, json.dumps(hp))
            if a.dry:
                print("  " + " ".join(cmd)); continue
            r = subprocess.run(cmd, capture_output=True, text=True)
            m = re.search(r"\brun\s+(FA-\S+)", r.stdout + r.stderr)
            done.append(dict(search=s, seed=seed, hp=hp, pick_trial=best["idx"], pick_hp_idx=best["hp_idx"],
                             pick_val_loss=best["val_loss"], run_dir=rd, site=a.site,
                             rid=m.group(1) if m else None, err=None if m else (r.stdout + r.stderr)[-400:]))
            print("  ", done[-1]["rid"] or done[-1]["err"])
    if done:
        json.dump(old + done, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

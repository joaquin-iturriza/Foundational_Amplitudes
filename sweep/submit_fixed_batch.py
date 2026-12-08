"""kit_twoloop_data, D904 with scope D906 ("all of them"): every finished batch search of the batch-choice figure
(analysis/hp_defaults/data/batch_choice.json) rerun at one fixed batch, the second-smallest batch the search offered
(choices[1]), with every other HP of the search's kept trial (lowest val_loss_no_reg, sweeps_local/<sweep>/
driver_state.json), at the search's steps and each seed the cell already has. A cell whose kept trial already ran at
that batch is not rerun (its runs are the fixed-batch runs). Launch path: scripts/job_rerun_trial.sh on the kept trial's
own site, into runs/<sweep>/trial_<hp_idx>_rerunfb<s> (fbp43<s> from the seed-43 tree parent); it ends with the
bulk Delta read (eval_delta). No literal of a two-loop file: batches, seeds and hours are read at submission.

Seeds of a cell: 42 (the search's trial) plus the seed of every seed-rerun dir of its kept trial on the sites
(runs/<sweep>/trial_<k>_rerun{s<seed>[b],<seed>,p43s<seed>}, read by one `find` login read per site; other rerun
dirs, e.g. _rerunshort_s<seed> or _rerunT<steps>s<seed>, belong to other studies). Hours per run: the median
est_gpu_hours the registry holds for the cell's earlier jobs; wall limit 1.5x + 6 min.

Arms (plan kit_twoloop_data step 23): F = the kept trial at B2 (cells whose kept batch differs), tag fb; K = the kept
trial as it ran (every cell; the matched control on the same per-seed draw, D908), tag kb; M = K with the checkpoint
picked on the mu MSE (training.heterosc_select=mu_mse, D913; two-loop cells only), tag km. Hours per run: the median
running time (registry running_seen to finished) of the search's trials at the arm's batch; a batch the search never
ran takes the longest trial of the search at a batch at least as large, else the search's longest trial.

    python sweep/submit_fixed_batch.py --list [--study two-loop|one-loop]      # cells, runs, GPU-h per site and arm
    python sweep/submit_fixed_batch.py --arm F|K|M --study S jeanzay:N ccin2p3:M [--dry-run] [--skip <an earlier output>]
"""
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P43 = "runs/ho2_pre_T_s43/trial_0000_r1/models/model_run0_best.pt"   # sweep/gen_ho2.py ft_u2_p43_cells' parent


def study(sweep):
    return "two-loop" if sweep.startswith("ho2_") else "one-loop"


SITES = ("jeanzay", "ccin2p3", "lxplus")
RERUN = re.compile(r"runs/(\S+)/trial_(\d+)_rerun(?:s(4\d)b?|(4[34])|p43s(4\d))$")


def site_seeds():
    """{(sweep, hp_idx): {(parent tag, seed)}} from the seed-rerun dirs on every site."""
    out = defaultdict(set)
    for site in SITES:
        txt = subprocess.run(["site", "run", site, "FA", "--", "find", "runs", "-maxdepth", "2", "-name", "'trial_*_rerun*'"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300).stdout
        for line in txt.splitlines():
            m = RERUN.match(line.strip())
            if m:
                out[(m.group(1), int(m.group(2)))].add(("p43", int(m.group(5))) if m.group(5) else ("", int(m.group(3) or m.group(4))))
    return out


def hours(names):
    """Per sweep: the est_gpu_hours of its registered jobs."""
    c = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    longest = sorted(names, key=len, reverse=True)
    est = defaultdict(list)
    for note, e in c.execute("select note, est_gpu_hours from runs where project='FA' and est_gpu_hours > 0"):
        n = next((x for x in longest if re.search(r"\b" + re.escape(x) + r"(\b|/)", note or "")), None)
        if n:
            est[n].append(e)
    return est


def run_hours():
    """{run id: hours from running_seen to finished} of every finished FA run in the registry."""
    c = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    return {i: (f - r) / 3600 for i, r, f in c.execute("select id, running_seen, finished from runs where project='FA'")
            if r and f and f > r}


def batch_hours(obs, rh, B):
    """Hours per run at batch B from the search's own trials (module docstring)."""
    by = defaultdict(list)
    for t in obs:
        if t.get("rid") in rh:
            by[int(float(t["hp"]["training.batchsize"]))].append(rh[t["rid"]])
    if by.get(B):
        return statistics.median(by[B])
    big = [h for b, v in by.items() if b >= B for h in v]
    return max(big or [h for v in by.values() for h in v] or [None])


def cells():
    rh = run_hours()
    R = json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]
    est, seeds = hours([r["sweep"] for r in R]), site_seeds()
    out = []
    for r in R:
        B2 = r["choices"][1]
        st = json.load(open(os.path.join(ROOT, "sweeps_local", r["sweep"], "driver_state.json")))
        obs = [t for t in st["trials"].values() if isinstance(t.get("val_loss"), (int, float))]
        kept = min(obs, key=lambda t: t["val_loss"])
        assert int(float(kept["hp"]["training.batchsize"])) == r["best_batch"], (r["sweep"], kept["hp"])
        out.append({"sweep": r["sweep"], "study": study(r["sweep"]), "B2": B2, "rerun": r["best_batch"] != B2,
                    "trial": f"runs/{r['sweep']}/trial_{kept['hp_idx']:04d}", "site": kept["site"],
                    "seeds": sorted(seeds[(r["sweep"], kept["hp_idx"])] | {("", 42)}),
                    "hours": statistics.median(est[r["sweep"]]) if est[r["sweep"]] else None,
                    "h_kept": batch_hours(obs, rh, r["best_batch"]), "h_B2": batch_hours(obs, rh, B2)})
    return out


ARMS = {"F": "fb", "K": "kb", "M": "km"}


def in_arm(c, arm):
    return {"F": c["rerun"], "K": True, "M": c["study"] == "two-loop"}[arm]


def arm_hours(c, arm):
    return (c["h_B2"] if arm == "F" else c["h_kept"]) or c["hours"]


def jobs(which, arm):
    for c in cells():
        if in_arm(c, arm) and c["study"] == which:
            assert arm_hours(c, arm), c["sweep"]
            for p, s in c["seeds"]:
                yield c, p, s


def main():
    a = sys.argv[1:]
    which = a[a.index("--study") + 1] if "--study" in a else None
    if "--list" in a:
        C = [c for c in cells() if which in (None, c["study"])]
        agg = defaultdict(lambda: [0, 0, 0.0, 0.0])
        for c in C:
            for arm in ARMS:
                if in_arm(c, arm):
                    k = (arm, c["study"], c["site"])
                    h = arm_hours(c, arm) or 0
                    agg[k][0] += 1
                    agg[k][1] += len(c["seeds"])
                    agg[k][2] += len(c["seeds"]) * h
                    agg[k][3] = max(agg[k][3], h)
        print(f"{len(C)} searches, {sum(c['rerun'] for c in C)} to rerun at B2, {sum(not c['rerun'] for c in C)} already at the batch")
        for k, (n, r, h, mx) in sorted(agg.items()):
            print(f"  arm {k[0]} {k[1]:9s} {k[2]:9s} cells {n:4d} runs {r:4d} GPU-h {h:6.1f} longest run {mx:5.2f} h")
        print("  no measured hours:", [c["sweep"] for c in C if not (c["h_kept"] and c["h_B2"])])
        if "--json" in a:
            json.dump(C, open(a[a.index("--json") + 1], "w"), indent=0)
        return
    arm = a[a.index("--arm") + 1]
    dry = "--dry-run" in a
    slots = defaultdict(int)
    for x in a:
        if re.fullmatch(r"[a-z0-9]+:\d+", x):
            slots[x.split(":")[0]] += int(x.split(":")[1])
    done = set()
    if "--skip" in a:
        done = set(re.findall(r"^(\S+ \S+): FA-", open(a[a.index("--skip") + 1]).read(), re.M))
    todo = [j for j in jobs(which, arm) if f"{j[0]['sweep']} {arm} {j[1]}s{j[2]}" not in done]
    need = Counter(c["site"] for c, _, _ in todo)
    assert all(slots[s] == n for s, n in need.items()) and set(slots) <= set(need), \
        f"allotment {dict(slots)} != the runs' home sites {dict(need)} (a trial reruns where its config lives)"
    for c, p, s in todo:
        h = arm_hours(c, arm)
        what = {"F": "kept trial at the fixed batch (D904)", "K": "kept trial as run, per-run training draw (D908)",
                "M": "kept trial, checkpoint on the mu MSE (D913)"}[arm]
        args = ["site", "submit", c["site"], "FA", "scripts/job_rerun_trial.sh", "--no-sync", "--allow-dirty",
                "--allow-stale", "--item", "kit_twoloop_data",
                "--note", f"{c['sweep']} arm {arm}: {what}, {p}s{s}",
                "--hdr=--time=%02d:%02d:00" % divmod(round((h * 1.5 + 0.1) * 60), 60),
                "--est-gpu-hours", "%.2f" % h, "--disk-gb", "0.1"]
        args += ["--allow-jeanzay"] if c["site"] == "jeanzay" else []
        args += ["--", c["trial"], P43 if p else "-", f"{ARMS[arm]}{p}s{s}", f"seed={s}"]
        args += {"F": [f"training.batchsize={c['B2']}"], "K": [], "M": ["training.heterosc_select=mu_mse"]}[arm]
        if dry:
            print(" ".join(args))
            continue
        out = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        m = re.search(r"\brun\s+(FA-\S+)", out)
        print(f"{c['sweep']} {arm} {p}s{s}: {m.group(1) if m else 'NO RUN ID: ' + out[-400:]}", flush=True)


if __name__ == "__main__":
    main()

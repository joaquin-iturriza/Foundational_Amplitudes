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

    python sweep/submit_fixed_batch.py --list [--study two-loop|one-loop]      # cells, runs, GPU-h per site
    python sweep/submit_fixed_batch.py --study S jeanzay:N ccin2p3:M [--dry-run] [--skip <an earlier output>]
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


def cells():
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
                    "hours": statistics.median(est[r["sweep"]]) if est[r["sweep"]] else None})
    return out


def jobs(which):
    for c in cells():
        if c["rerun"] and c["study"] == which:
            assert c["hours"], c["sweep"]
            for p, s in c["seeds"]:
                yield c, p, s


def main():
    a = sys.argv[1:]
    which = a[a.index("--study") + 1] if "--study" in a else None
    if "--list" in a:
        C = [c for c in cells() if which in (None, c["study"])]
        agg = defaultdict(lambda: [0, 0, 0.0])
        for c in C:
            k = (c["study"], c["site"])
            agg[k][0] += c["rerun"]
            agg[k][1] += len(c["seeds"]) * c["rerun"]
            agg[k][2] += len(c["seeds"]) * c["rerun"] * (c["hours"] or 0)
        print(f"{len(C)} searches, {sum(c['rerun'] for c in C)} to rerun, {sum(not c['rerun'] for c in C)} already at the batch")
        for k, (n, r, h) in sorted(agg.items()):
            print(f"  {k[0]:9s} {k[1]:9s} cells {n:4d} runs {r:4d} GPU-h {h:6.1f}")
        print("  no hours:", [c["sweep"] for c in C if c["hours"] is None])
        return
    dry = "--dry-run" in a
    slots = defaultdict(int)
    for x in a:
        if re.fullmatch(r"[a-z0-9]+:\d+", x):
            slots[x.split(":")[0]] += int(x.split(":")[1])
    done = set()
    if "--skip" in a:
        done = set(re.findall(r"^(\S+ \S+): FA-", open(a[a.index("--skip") + 1]).read(), re.M))
    todo = [j for j in jobs(which) if f"{j[0]['sweep']} {j[1]}s{j[2]}" not in done]
    need = Counter(c["site"] for c, _, _ in todo)
    assert all(slots[s] == n for s, n in need.items()) and set(slots) <= set(need), \
        f"allotment {dict(slots)} != the runs' home sites {dict(need)} (a trial reruns where its config lives)"
    for c, p, s in todo:
        h = c["hours"]
        args = ["site", "submit", c["site"], "FA", "scripts/job_rerun_trial.sh", "--no-sync", "--allow-dirty",
                "--allow-stale", "--item", "kit_twoloop_data",
                "--note", f"{c['sweep']} kept trial at the fixed batch, {p}seed {s} (D904)",
                "--hdr=--time=%02d:%02d:00" % divmod(round((h * 1.5 + 0.1) * 60), 60),
                "--est-gpu-hours", "%.2f" % h, "--disk-gb", "0.1"]
        args += ["--allow-jeanzay"] if c["site"] == "jeanzay" else []
        args += ["--", c["trial"], P43 if p else "-", f"fb{p}s{s}", f"training.batchsize={c['B2']}", f"seed={s}"]
        if dry:
            print(" ".join(args))
            continue
        out = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        m = re.search(r"\brun\s+(FA-\S+)", out)
        print(f"{c['sweep']} {p}s{s}: {m.group(1) if m else 'NO RUN ID: ' + out[-400:]}", flush=True)


if __name__ == "__main__":
    main()

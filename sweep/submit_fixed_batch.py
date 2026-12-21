"""kit_twoloop_data, D904 with scope D906 ("all of them"): every finished batch search of the batch-choice figure
(analysis/hp_defaults/data/batch_choice.json) rerun at one fixed batch, the second-smallest batch the search offered
(choices[1]), with every other HP of the search's kept trial (lowest val_loss_no_reg, sweeps_local/<sweep>/
driver_state.json), at the search's steps and each seed the cell already has. A cell whose kept trial already ran at
that batch is not rerun (its runs are the fixed-batch runs). Launch path: scripts/job_rerun_trial.sh on the kept trial's
own site, into runs/<sweep>/trial_<hp_idx>_rerunfb<s> (fbp43<s> from the seed-43 tree parent); it ends with the
bulk Delta read (eval_delta). No literal of a two-loop file: batches, seeds and hours are read at submission.

Seeds of a cell: 42 (the search's trial) plus the seed of every seed-rerun dir of its kept trial on the sites
(runs/<sweep>/trial_<k>_rerun{s<seed>[b],<seed>,p43s<seed>}, read by one `find` login read per site; other rerun
dirs, e.g. _rerunshort_s<seed> or _rerunT<steps>s<seed>, belong to other studies); a one-loop cell with seed 42 only
gets 43 and 44 (D914).

Arms (plan kit_twoloop_data step 23): F = the kept trial at B2 (cells whose kept batch differs), tag fb; K = the kept
trial as it ran (every cell; the matched control on the same per-seed draw, D908), tag kb; M = K with the checkpoint
picked on the mu MSE (training.heterosc_select=mu_mse, D913; two-loop cells only), tag km. Hours per run: a V100's
(v100_hours: the scheduler's start-to-end times of the cell's own jobs, sacct) for the GPU-h estimate; the wall limit
is the work (work_hours, from --work, required to submit) x 1.5 + 15 min. --move
SRC:DST runs a home site's cells on another after `site copy` of what --copies lists.

    python sweep/submit_fixed_batch.py --list [--study two-loop|one-loop] [--work <grep output> ...]   # cells, runs, GPU-h per site and arm
--work: each site's `grep -H 'Finished training' runs/<sweep>/trial_*/out_0.log`: the training time of the searches'
own trials, V100 as the hours (work_hours), printed beside as the batch's wall-time target (the work, no overhead).
    python sweep/submit_fixed_batch.py --arm F|K|M --study S [--move jeanzay:ccin2p3] --copies     # what moved runs read
    python sweep/submit_fixed_batch.py --arm F|K|M --study S --work <grep> ... [--move SRC:DST] site:N ... [--dry-run] [--skip <an earlier output>]
site:N submits at most N of the site's runs (a capped queue); the rest go by the same call again with --skip <its output>.
--only REGEX: only the searches whose name matches (re.search), e.g. the ones added to the figure after a batch went.
--part I/N: only every N-th run from the I-th (0-based), so N calls submit side by side, disjoint.
--scratch-runs SITE: that site's runs write their run dir under $SCRATCH with a symlink in runs/ (FA_RUNS_ON_SCRATCH).
"""
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict

import cfg_pairs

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


V100 = {"gpu_p13", "gpu_p2", "gpu_v100"}   # sites/sites.yaml partitions: Jean Zay V100 (p13, p2), CC-IN2P3 V100


REGISTRY_TIMED = set()   # run ids whose hours came from the registry, not sacct (printed beside the GPU-h)


def sched_hours(rids):
    """{run id: (hours from the job's start to its end, partition)} of the COMPLETED Slurm jobs among rids, read by
    one sacct login read per site (the scheduler's own times). A Slurm site whose sacct answers no line (unreachable,
    e.g. Jean Zay 2026-12-17) gives the registry's times instead, an estimate: running_seen to finished, both poll
    times (one supervisor interval each, ~20 min); its GPU from the run summary,
    V100 or A100 only (another or unknown GPU gives no entry, so it never enters the V100/A100 ratio). lxplus stays out."""
    c = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    by = defaultdict(dict)
    for i, site, sid in c.execute("select id, site, sched_id from runs where project='FA'"):
        if i in rids and sid and site != "lxplus":
            by[site][sid] = i
    out, silent = {}, set()
    for site, ids in by.items():
        txt = subprocess.run(["site", "run", site, "FA", "--", "sacct", "-X", "-n", "-P", "-o",
                              "JobID,Elapsed,Partition,State", "-j", ",".join(ids)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300).stdout
        lines = [p for p in (x.strip().split("|") for x in txt.splitlines()) if len(p) == 4 and p[0] in ids]
        if not lines:
            silent.add(site)
        for p in lines:
            if p[3] == "COMPLETED":
                d, _, t = p[1].rpartition("-")
                h, m, sec = map(int, t.split(":"))
                out[ids[p[0]]] = (int(d or 0) * 24 + h + m / 60 + sec / 3600, p[2])
    for i, site, rs, fin, summ in c.execute("select id, site, running_seen, finished, summary from runs "
                                            "where project='FA' and state='COMPLETED'"):
        if i in rids and site in silent and i not in out and rs and fin and fin > rs:
            gpu = (json.loads(summ) if summ else {}).get("gpu") or ""
            part = "gpu_v100" if "V100" in gpu else "gpu_p5" if "A100" in gpu else None
            if part:
                out[i] = ((fin - rs) / 3600, part)
                REGISTRY_TIMED.add(i)
    return out


def rerun_ids(names):
    """{sweep: [run ids]} of the registry's COMPLETED job_rerun_trial.sh runs of each sweep at its own steps (notes
    naming a T<steps>s<seed> rerun are another horizon)."""
    c = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    longest = sorted(names, key=len, reverse=True)
    out = defaultdict(list)
    for i, note in c.execute("select id, note from runs where project='FA' and job like '%rerun_trial%' "
                             "and state='COMPLETED'"):
        n = next((x for x in longest if re.search(r"\b" + re.escape(x) + r"(\b|/)", note or "")), None)
        if n and not re.search(r"T\d+s\d+ rerun", note):
            out[n].append(i)
    return out


def v100_hours(tv, ta, ratio, B):
    """Hours of one run at batch B on a V100 (CC-IN2P3's slowest GPU; V100 has no TF32, so the searches' TF32 does not
    move it): the longest V100 job of the cell at B (search trials, and at the kept batch the TF32-off reruns), else
    its longest A100 job at B times the measured V100/A100 ratio, else the same at the smallest measured batch above B
    (same steps, so a larger batch bounds it), else the cell's longest job."""
    for b in [B] + sorted(x for x in set(tv) | set(ta) if x > B):
        if tv.get(b):
            return max(tv[b])
        if ta.get(b):
            return max(ta[b]) * ratio
    allv = [h for v in tv.values() for h in v] + [h * ratio for v in ta.values() for h in v]
    return max(allv or [None])


WORK_FILES = []   # --work: `grep -H 'Finished training' runs/<sweep>/trial_*/out_0.log` outputs, one per site
WORK = re.compile(r"^(?:\S*/)?runs/([^/\s]+)/trial_(\d+)/out_0\.log:.*Finished training: \d+ iterations .* in ([\d.]+)min")


def work_hours():
    """{(sweep, hp_idx): hours of training, every stage (the sigma stage's included)} of the searches' own trials, from
    their logs' 'Finished training' lines: the time of the work, no start-up, data load or read (the wall target)."""
    out = defaultdict(float)
    for f in WORK_FILES:
        for line in open(f):
            m = WORK.match(line.strip())
            if m:
                out[(m.group(1), int(m.group(2)))] += float(m.group(3)) / 60
    return out


def cells():
    R = json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]
    seeds, reruns = site_seeds(), rerun_ids([r["sweep"] for r in R])
    obs = {}
    for r in R:
        st = json.load(open(os.path.join(ROOT, "sweeps_local", r["sweep"], "driver_state.json")))
        obs[r["sweep"]] = [t for t in st["trials"].values() if isinstance(t.get("val_loss"), (int, float))]
    sh = sched_hours({t.get("rid") for o in obs.values() for t in o} | {i for v in reruns.values() for i in v})
    wh = work_hours()
    tv, ta = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    wv, wa = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))   # the same, work time only
    db = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    gp = {i: "gpu_v100" if "V100" in g else "gpu_p5" for i, g in
          ((i, (json.loads(m) if m else {}).get("gpu") or "") for i, m in db.execute("select id, summary from runs where project='FA'"))
          if "V100" in g or "A100" in g}   # a trial's GPU from its run summary, for its work time when no hours came back
    for r in R:
        for t in obs[r["sweep"]]:
            if t.get("rid") not in sh and t.get("rid") in gp and (r["sweep"], t["hp_idx"]) in wh:
                b = int(float(t["hp"]["training.batchsize"]))
                (wv if gp[t["rid"]] in V100 else wa)[r["sweep"]][b].append(wh[(r["sweep"], t["hp_idx"])])
            if t.get("rid") in sh:
                h, part = sh[t["rid"]]
                b = int(float(t["hp"]["training.batchsize"]))
                (tv if part in V100 else ta)[r["sweep"]][b].append(h)
                if (r["sweep"], t["hp_idx"]) in wh:
                    (wv if part in V100 else wa)[r["sweep"]][b].append(wh[(r["sweep"], t["hp_idx"])])
        for i in reruns[r["sweep"]]:
            if i in sh and sh[i][1] in V100:
                tv[r["sweep"]][r["best_batch"]].append(sh[i][0])
    # V100 over A100 of the same cell and batch, 90th percentile over the pairs (measured here, not assumed)
    pairs = sorted(max(tv[s][b]) / max(ta[s][b]) for s in tv for b in tv[s] if ta[s].get(b))
    ratio = pairs[int(0.9 * (len(pairs) - 1))] if pairs else None
    wpairs = sorted(max(wv[s][b]) / max(wa[s][b]) for s in wv for b in wv[s] if wa[s].get(b))
    wratio = wpairs[int(0.9 * (len(wpairs) - 1))] if wpairs else ratio
    out = []
    for r in R:
        B2, o = r["choices"][1], obs[r["sweep"]]
        kept = min(o, key=lambda t: t["val_loss"])
        assert int(float(kept["hp"]["training.batchsize"])) == r["best_batch"], (r["sweep"], kept["hp"])
        sd = sorted(seeds[(r["sweep"], kept["hp_idx"])] | {("", 42)})
        # every cell to seeds 42-44: D914 'Yes, add those extra seeds.' (one-loop; a two-seed cell, 42 and 43, lacked
        # 44 before 2026-12-13) and D633 for the later two-loop searches whose kept trial has no seed reruns (ho2_ftTb_*)
        sd = sorted(set(sd) | {("", 43), ("", 44)})
        out.append({"sweep": r["sweep"], "study": study(r["sweep"]), "B2": B2, "rerun": r["best_batch"] != B2,
                    "trial": f"runs/{r['sweep']}/trial_{kept['hp_idx']:04d}", "site": kept["site"], "seeds": sd,
                    "h_kept": v100_hours(tv[r["sweep"]], ta[r["sweep"]], ratio, r["best_batch"]),
                    "h_B2": v100_hours(tv[r["sweep"]], ta[r["sweep"]], ratio, B2), "v100_over_a100": ratio,
                    "n_pairs": len(pairs),
                    "w_kept": v100_hours(wv[r["sweep"]], wa[r["sweep"]], wratio, r["best_batch"]) if WORK_FILES else None,
                    "w_B2": v100_hours(wv[r["sweep"]], wa[r["sweep"]], wratio, B2) if WORK_FILES else None,
                    "work_v100_over_a100": wratio, "n_work_pairs": len(wpairs)})
    return out


ARMS = {"F": "fb", "K": "kb", "M": "km"}


def in_arm(c, arm):
    return {"F": c["rerun"], "K": True, "M": c["study"] == "two-loop"}[arm]


def arm_hours(c, arm, work=False):
    return c["w_B2" if work else "h_B2"] if arm == "F" else c["w_kept" if work else "h_kept"]


def moves(a):
    """--move SRC:DST[,DST2...] (repeatable): the cells whose kept trial lives on SRC run on the DSTs (SRC may be one
    of them), after `site copy` of what --copies lists (their trial dirs and parents; pools by the recipes)."""
    return {k: v.split(",") for k, v in (a[i + 1].split(":") for i, x in enumerate(a) if x == "--move")}


def sites_of(c, mv):
    """the sites a cell's runs may go to, in order: its move's DSTs, else its home site"""
    return mv.get(c["site"], [c["site"]])


def where(c, mv):
    return sites_of(c, mv)[0]


def parent(c):
    """The run dir of a fine-tune cell's parent, from its sweep config (None for scratch)."""
    m = re.search(r"pretrained_path:\s*\$\{PROJECT_DIR\}/(runs/[^/\s]+/[^/\s]+)/",
                  open(os.path.join(HERE, f"sweep_config_{c['sweep']}.yaml")).read())
    return m.group(1) if m else None


def inputs(c, p):
    """the files a run reads from its site's checkout: the kept trial's config and its parent's model"""
    par = P43.split("/models")[0] if p else parent(c)
    return [f"{c['trial']}/config.yaml"] + ([f"{par}/models/model_run0_best.pt*"] if par else [])


def missing(site, paths):
    """the paths (globs) absent on the site, read in one login-node ls (2026-12-09: three one-loop parents present only
    on CC failed nine Jean Zay runs at init, as --copies lists only moved cells' parents)"""
    out = subprocess.run(["site", "run", site, "FA", "--", "ls -1d " + " ".join(sorted(paths)) + " >/dev/null"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300).stdout
    return sorted(set(re.findall(r"cannot access '([^']+)'", out)))


def jobs(which, arm, only=None):
    for c in cells():
        if in_arm(c, arm) and c["study"] == which and (only is None or re.search(only, c["sweep"])):
            assert arm_hours(c, arm) or arm_hours(c, arm, True), c["sweep"]
            for p, s in c["seeds"]:
                yield c, p, s


SUBMITTED = re.compile(r"^(\S+) (?:([FKM]) )?(\S+): FA-", re.M)


def skipped(text):
    """{"<sweep> <arm> <parent>s<seed>"} of the runs an earlier output submitted: the three-token lines this script
    prints, and the two-token lines of its first version (arm F only, then)"""
    return {f"{sw} {arm or 'F'} {ps}" for sw, arm, ps in SUBMITTED.findall(text)}


def main():
    a = sys.argv[1:]
    WORK_FILES.extend(a[i + 1] for i, x in enumerate(a) if x == "--work")
    which = a[a.index("--study") + 1] if "--study" in a else None
    mv = moves(a)
    if "--copies" in a:   # what the moved runs of --arm read from their home site
        arm = a[a.index("--arm") + 1]
        C = [c for c in cells() if which in (None, c["study"]) and in_arm(c, arm) and sites_of(c, mv) != [c["site"]]]
        for src in sorted({c["site"] for c in C}):
            S = [c for c in C if c["site"] == src]
            print(src, ",".join(mv[src]), "trials:", " ".join(sorted({c["trial"] for c in S})))
            print(src, ",".join(mv[src]), "parents:", " ".join(sorted({parent(c) for c in S if parent(c)} |
                                                           ({P43.split("/models")[0]} if any(p for c in S for p, _ in c["seeds"]) else set()))))
        return
    if "--list" in a:
        C = [c for c in cells() if which in (None, c["study"])]
        agg = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0, 0.0])
        for c in C:
            for arm in ARMS:
                if in_arm(c, arm):
                    k = (arm, c["study"], where(c, mv))
                    h, w = arm_hours(c, arm) or 0, arm_hours(c, arm, True) or 0
                    agg[k][0] += 1
                    agg[k][1] += len(c["seeds"])
                    agg[k][2] += len(c["seeds"]) * h
                    agg[k][3] = max(agg[k][3], h)
                    agg[k][4] += len(c["seeds"]) * w
                    agg[k][5] = max(agg[k][5], w)
        print(f"{len(C)} searches, {sum(c['rerun'] for c in C)} to rerun at B2, {sum(not c['rerun'] for c in C)} already at the batch")
        for k, (n, r, h, mx, w, wmx) in sorted(agg.items()):
            print(f"  arm {k[0]} {k[1]:9s} {k[2]:9s} cells {n:4d} runs {r:4d} GPU-h {h:6.1f} longest run {mx:5.2f} h"
                  + (f" | work GPU-h {w:6.1f} longest run's work {wmx:5.2f} h" if WORK_FILES else ""))
        if WORK_FILES:
            print("  no work time:", [c["sweep"] for c in C if not (c["w_kept"] and c["w_B2"])])
            print(f"  work V100 over A100 (90th percentile of {C[0]['n_work_pairs']} pairs): {C[0]['work_v100_over_a100']:.2f}")
        print(f"  hours of {len(REGISTRY_TIMED)} runs from the registry's poll times (sacct silent; an estimate, +-20 min per run)")
        print("  no measured hours:", [c["sweep"] for c in C if not (c["h_kept"] and c["h_B2"])])
        print(f"  V100 over A100 (90th percentile of {C[0]['n_pairs']} cell-batch pairs): {C[0]['v100_over_a100']:.2f}")
        if "--json" in a:
            json.dump(C, open(a[a.index("--json") + 1], "w"), indent=0)
        return
    arm = a[a.index("--arm") + 1]
    item = a[a.index("--item") + 1] if "--item" in a else "kit_twoloop_data"   # the study item of the submissions and of cfg_pairs's record
    dry = "--dry-run" in a
    slots = defaultdict(int)
    for x in a:
        if re.fullmatch(r"[a-z0-9]+:\d+", x):
            slots[x.split(":")[0]] += int(x.split(":")[1])
    scratch_sites = {a[i + 1] for i, x in enumerate(a) if x == "--scratch-runs"}
    done = skipped(open(a[a.index("--skip") + 1]).read()) if "--skip" in a else set()
    only = a[a.index("--only") + 1] if "--only" in a else None   # --only REGEX: the searches whose name it matches
    todo = [j for j in jobs(which, arm, only) if f"{j[0]['sweep']} {arm} {j[1]}s{j[2]}" not in done]
    if "--part" in a:   # --part I/N: every N-th run from the I-th, so N submitters run side by side (16 s per submit)
        i, n = map(int, a[a.index("--part") + 1].split("/"))
        todo = todo[i::n]
    assert WORK_FILES, "the wall-time target is the runs' work time: pass --work <each site's 'Finished training' grep>"
    need = Counter(x for c, _, _ in todo for x in sites_of(c, mv))   # runs each site may take
    # a capped site (CC: 100 jobs per user) takes part of its runs; the rest go by a later call with --skip
    assert all(slots[s] <= need[s] for s in slots) and sum(slots.values()) <= len(todo), \
        f"allotment {dict(slots)} exceeds the runs' sites {dict(need)} (home site, or --move SRC:DST after site copy)"
    if not dry:   # every run's trial config and parent on each site it may go to, before any submit
        for site in slots:
            gone = missing(site, {x for c, p, _ in todo if site in sites_of(c, mv) for x in inputs(c, p)})
            assert not gone, f"{site} lacks {gone}: site copy them first"
    for c, p, s in todo:
        site = next((x for x in sites_of(c, mv) if slots[x] > 0), None)
        if site is None:
            continue
        slots[site] -= 1
        h, w = arm_hours(c, arm), arm_hours(c, arm, True)
        h = h or w * 1.5 + 0.25   # no scheduler hours (site silent, registry times unusable): the wall limit as the estimate
        assert w, f"{c['sweep']}: no work time in the --work files (its searches' 'Finished training' lines)"
        what = {"F": "kept trial at the fixed batch (D904)", "K": "kept trial as run, per-run training draw (D908)",
                "M": "kept trial, checkpoint on the mu MSE (D913)"}[arm]
        args = ["site", "submit", site, "FA", "scripts/job_rerun_trial.sh", "--no-sync", "--allow-dirty",
                "--allow-stale", "--item", item,
                "--note", f"{c['sweep']} arm {arm}: {what}, {p}s{s}",
                # the wall limit: the work (training steps at the measured V100 rate, 'Finished training') with room
                # for start-up, data load and the read
                "--hdr=--time=%02d:%02d:00" % divmod(round((w * 1.5 + 0.25) * 60), 60),
                "--est-gpu-hours", "%.2f" % h, "--disk-gb", "0.1"]
        args += ["--allow-jeanzay"] if site == "jeanzay" else []
        # --scratch-runs SITE: the run dir on SCRATCH, a symlink in runs/ (scripts/job_rerun_trial.sh; WORK out of inodes)
        args += ["--env", "FA_RUNS_ON_SCRATCH=1"] if site in scratch_sites else []
        args += ["--", c["trial"], P43 if p else "-", f"{ARMS[arm]}{p}s{s}", f"seed={s}"]
        args += {"F": [f"training.batchsize={c['B2']}"], "K": [], "M": ["training.heterosc_select=mu_mse"]}[arm]
        ctl, csite, dec = cfg_pairs.fixed_batch(arm, c["trial"], p, s)   # tools/cfg_check.py reads them in the run (step 40)
        args = cfg_pairs.add_env(args, ctl, dec)
        if dry:
            print(" ".join(args))
            continue
        out = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        m = re.search(r"\brun\s+(FA-\S+)", out)
        if m and ctl:
            cfg_pairs.record(item, f"{c['trial']}_rerun{ARMS[arm]}{p}s{s}", site, ctl, csite, dec)
        print(f"{c['sweep']} {arm} {p}s{s}: {m.group(1) if m else 'NO RUN ID: ' + out[-400:]}", flush=True)


if __name__ == "__main__":
    main()

"""Per-probe median |log(|M|^2_pred / |M|^2_true)| of the zero-shot reads in data/reads/<run>_<axis>.json (D714, plan
draft_rewrite: the draft's Sec. 3-6 figures in the median), from the per-event predictions the read jobs saved on
CC-IN2P3 ($SCRATCH/<pred dir>/<axis>[.prev_<job>]/<probe>.npz, tools/zero_shot_parent.py --save-dir: t and q, both
log|M|^2 on the read's split). Per probe: med = median |q - t| (natural log) and mse = mean (q - t)^2.
A read folder can hold a later re-read (<axis>) and the earlier one (<axis>.prev_<job>): the folder used is the one
whose per-probe MSE equals the read file's on every probe it has (largest relative difference below 1e-3, float32
storage), and the read's probe set is kept (probes the read excluded stay out). A run whose folders all differ is
listed and not written.
    python3 analysis/catalog_v4/med_reads.py            (a CPU job on CC; call again once it has ended)
      -> data/reads_med/<run>_<axis>.json {run, axis, folder, n, max_rel_mse_diff, med: {probe: med}}
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from analysis.common.readers import site_python  # noqa: E402

READS = os.path.join(HERE, "data", "reads")
OUT = os.path.join(HERE, "data", "reads_med")
# run -> its prediction folder under $SCRATCH (scripts/job_catalog_v3_short.sh PRED of the run's ARM)
PRED = {"FA-ccin2p3-1805e04b": "zz_v4_long_v4_het_default25_w8_x1_pidqn_pid",      # mixture_ab.PIDQN pid
        "FA-ccin2p3-65103811": "zz_v4_long_v4_het_default25_w8_x1_pidqn_qn",       # mixture_ab.PIDQN qn
        "FA-ccin2p3-1a46f3e0": "zz_v4_long_best_cov_v4_long_hpo8_cc_68224_trial_1262",  # muon_long.RUNS muon
        "FA-ccin2p3-f08e90e8": "zz_v4_long_v4_het_default25_w8_x16_hp1262_adamw"}     # muon_long.RUNS adamw
# eval-only re-reads of the same checkpoints (plan qn_embedding step 3, 2026-11-30) into the same folders: the pid
# arm's own 2026-11-12 predictions were overwritten there (no .prev kept), so fig:pidqn's median version reads both
# arms from these re-reads, one code and one time; checked against the original read's MSE, the differences listed
REREAD = {"FA-ccin2p3-1aa3602e": "FA-ccin2p3-1805e04b", "FA-ccin2p3-1423578c": "FA-ccin2p3-65103811"}
PRED.update({r: PRED[o] for r, o in REREAD.items()})
AXES = ("PP4", "EE4", "HD4", "HD5", "H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c")

REMOTE = r'''
import glob, json, os, sys
import numpy as np
S, out = os.environ["SCRATCH"], {}
for d in sys.argv[1:]:
    for sub in sorted(glob.glob(os.path.join(S, d, "*/"))):
        rows = {}
        for f in glob.glob(sub + "*.npz"):
            z = np.load(f)
            if "q" not in z.files or len(z["q"]) == 0:
                continue
            e = z["q"].astype(float) - z["t"].astype(float)
            rows[os.path.basename(f)[:-4]] = [float(f"{np.mean(e ** 2):.6g}"), float(f"{np.median(np.abs(e)):.6g}")]
        out.setdefault(d, {})[os.path.basename(sub.rstrip("/"))] = rows
print("MEDREADS " + json.dumps(out))
'''


def main():
    raw = os.path.join(OUT, "_site_raw.json")    # the CPU job's output, kept: its result is read once
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(raw):
        r = json.load(open(raw))
    else:
        r = site_python(REMOTE, sorted(set(PRED.values())), "MEDREADS")
        json.dump(r, open(raw, "w"))
    for run, d in PRED.items():
        if run in REREAD:
            continue
        for ax in AXES:
            f = os.path.join(READS, f"{run}_{ax}.json")
            if not os.path.exists(f):
                continue
            mse = json.load(open(f))["mse"]
            best = None
            for sub, rows in r.get(d, {}).items():
                if sub.split(".prev_")[0] != ax or not set(mse) <= set(rows):
                    continue
                diff = max(abs(rows[p][0] / mse[p] - 1) for p in mse)
                if best is None or diff < best[1]:
                    best = (sub, diff, rows)
            if best is None or best[1] > 1e-3:
                print(f"{run} {ax}: no folder of {d} matches the read" + (f" (closest {best[0]}, {best[1]:.3g})" if best else ""))
                continue
            sub, diff, rows = best
            json.dump({"run": run, "axis": ax, "folder": f"{d}/{sub}", "n": len(mse), "max_rel_mse_diff": diff,
                       "med": {p: rows[p][1] for p in mse}},
                      open(os.path.join(OUT, f"{run}_{ax}.json"), "w"), indent=0, sort_keys=True)
            print(f"{run} {ax}: {len(mse)} probes from {d}/{sub}, max rel MSE diff {diff:.2g}")
    for run, orig in REREAD.items():   # the re-read's own folder (<axis>), on the original read's probes it has
        for ax in AXES:
            f = os.path.join(READS, f"{orig}_{ax}.json")
            rows = r.get(PRED[run], {}).get(ax)
            if not os.path.exists(f) or rows is None:
                continue
            mse = json.load(open(f))["mse"]
            ps_ = sorted(set(mse) & set(rows))
            rel = {p: rows[p][0] / mse[p] - 1 for p in ps_}
            off = {p: round(v, 4) for p, v in rel.items() if abs(v) > 1e-3}
            # kept: the probes the re-read reproduces (MSE within 1% of the plotted read's: GPU nondeterminism is
            # <0.7% on every axis but one loop, where 16 of 28 probes differ 1.3-43x in both arms: a different read)
            ps_ = [p for p in ps_ if abs(rel[p]) < 1e-2]
            json.dump({"run": run, "reread_of": orig, "axis": ax, "folder": f"{PRED[run]}/{ax}", "n": len(ps_),
                       "missing": sorted(set(mse) - set(rows)), "rel_mse_diff_above_1e-3": off,
                       "dropped_not_reproduced": sorted(p for p, v in rel.items() if abs(v) >= 1e-2),
                       "med": {p: rows[p][1] for p in ps_}},
                      open(os.path.join(OUT, f"{run}_{ax}.json"), "w"), indent=0, sort_keys=True)
            print(f"{run} {ax}: {len(ps_)} probes kept (re-read of {orig}), missing {sorted(set(mse) - set(rows))}, "
                  f"MSE off the original's by >1e-3 on {len(off)}: {off}")


if __name__ == "__main__":
    main()

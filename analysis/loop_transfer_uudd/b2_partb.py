"""loop_transfer_uudd step 36 Part B design rev 2 (D904/D906, "all of them"): the runs that move the remaining one-loop
transfer results to the fixed batch B2 (choices[1] of each search, at its found lr), counted and costed on CPU.
  B1  the seven fixed-HP parents' fine-tunes on u u~ -> d d~ g (par:uuddg-pool/none/split) at ftLvbpropsrch[16k]'s B2
  B2  the mixture-pool retrains (data/smix_retrain_cells.json) whose source search kept another batch
  B3  D774's short reruns (data/short_rerun_cells.json) of cells whose search kept another batch, only where a B2 run's
      curve is flagged by D774's check (short_rerun.flagged) in data/fixed_batch_curves.json
  B4  the D831 MSE reruns at D_train 10^3.5, 10^4 (sec:uuddg-mse), seed 42, at the NLL searches' B2
  B5  step 35's four edge arms not yet at B2 (SP, NatS, FatS, SatF; S and F at B2 are Part A's F reruns; FnoLD and Sinp
      are step [37]'s Part B), D_train 10^2, 10^3, seeds 42-44
Hours per run: the registry's estimate of the source search's own B2 F reruns (V100), else the u u~ -> d d~ g F reruns'
at the same D_train.
    python analysis/loop_transfer_uudd/b2_partb.py"""
import json
import os
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from short_rerun import flagged  # noqa: E402

BC = {r["sweep"]: r for r in json.load(open(f"{R}/analysis/hp_defaults/data/batch_choice.json"))["searches"]}
DB = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
UUDDG = {k: f"ltumk_shstd_ftLvbpropsrch{'16k' if k >= 7 else ''}_uubar_ddbarg_qcdborn_nlo_d{k}" for k in range(4, 9)}


def hours(sw):
    h = [x for x, in DB.execute("select est_gpu_hours from runs where note like ? and state = 'COMPLETED'", (f"{sw} arm F:%",))]
    return max(h) if h else None


H0 = {k: hours(s) for k, s in UUDDG.items()}
assert all(H0.values()), H0


def h(sw, k):
    return hours(sw) or H0[k]


def main():
    out = {}
    # B1: 7 parents x 5 D_train x 3 seeds at ftLvbpropsrch's B2 (that search kept another batch at every D_train)
    assert all(BC[s]["best_batch"] != BC[s]["choices"][1] for s in UUDDG.values())
    out["B1"] = (7 * 5 * 3, 7 * 3 * sum(H0.values()))
    cells = [c for c in json.load(open(f"{HERE}/data/smix_retrain_cells.json"))
             if int(float(c["hp"]["training.batchsize"])) != BC[c["source_sweep"]]["choices"][1]]
    out["B2"] = (3 * len(cells), 3 * sum(h(c["source_sweep"], c["k"]) for c in cells))
    cv = json.load(open(f"{HERE}/data/fixed_batch_curves.json"))
    b3, nocurve = [], []
    for c in json.load(open(f"{HERE}/data/short_rerun_cells.json")):
        b = BC[c["sweep"]]
        if b["best_batch"] == b["choices"][1]:
            continue
        cur = [v for kk, v in cv.items() if kk.startswith(f"{c['sweep']}__{c['trial']}_rerunfbs")]
        if not cur:
            nocurve.append(c["sweep"]); continue
        if any(flagged(np.asarray(v[1], float)) for v in cur):
            b3.append(c["sweep"])
    k_of = lambda s: int(s.rsplit("_d", 1)[1])
    out["B3"] = (3 * len(b3), 3 * sum(h(s, k_of(s)) for s in b3))
    # the cells with no B2 curve in the file (their F runs' logs not yet read by fixed_batch_read.py's curves path): an upper bound
    out["B3_unread_max"] = (3 * len(nocurve), 3 * sum(h(s, k_of(s)) for s in nocurve))
    out["B4"] = (4, 2 * (H0[7] + H0[8]))
    out["B5"] = (4 * 2 * 3, 4 * 3 * (H0[4] + H0[6]))
    for kk, (n, gh) in out.items():
        print(f"{kk}: {n} runs, {gh:.1f} GPU-h")
    print(f"B3 flagged cells {len(b3)}: {b3}; short cells with no B2 curve {len(nocurve)}: {nocurve}")
    cnt = {kk: v for kk, v in out.items() if kk != "B3_unread_max"}   # counted runs, the unread-B3 upper bound apart
    print(f"TOTAL counted {sum(n for n, _ in cnt.values())} runs, {sum(g for _, g in cnt.values()):.1f} GPU-h; "
          f"plus at most {out['B3_unread_max'][0]} runs, {out['B3_unread_max'][1]:.1f} GPU-h (B3 cells with no B2 curve read) "
          f"(registry estimates, V100; per D_train u u~ -> d d~ g {H0})")


if __name__ == "__main__":
    main()

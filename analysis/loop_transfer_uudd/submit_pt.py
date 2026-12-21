"""loop_transfer_uudd step 37 (D844 "We need to understand why nothing is transfering here in this example"; D904/D906:
the fixed batch B2 at the search's lr): reruns of the one-loop u u~ -> d d~ g searches' kept trials at B2, seeds 42-44,
by scripts/job_rerun_trial.sh, beside the F controls (the same trial, seed and batch: run dirs trial_<k>_rerunfbs<s>,
sweep/submit_fixed_batch.py), one change on the control:
  PT     the fine-tune's kept trial from the parent P_T (L22 + tree u u~ -> d d~ g) instead of L22, D_train 10^2..10^4
  noLD   Part B's FnoLD: the fine-tune's kept trial from L22 (its own parent, '-') with fine_tune.layer_decay=1.0, D_train
         10^2 and 10^3 (step 35's sizes)
  CC     the F control itself replayed on this site at this commit (D_train 10^2, the seed list cut by --seeds): the
         site and commit drift against the Jean Zay control (design-reviewer FIX on rev 3.1)
  Scc    from scratch at B2 on this site, D_train 10^2.5, 10^3.5, 10^4 (repo-reviewer item 1 at 71c011555): the Jean Zay
         S control run dir itself (trial_<k>_rerun{f|k}bs<s>, site copy'd here; k where the search kept B2, arm K) rerun
         from its own config.yaml (its seed, batch and train_draw: seed), so the twin differs only in site and commit
(Part B's Sinp goes by analysis/loop_transfer_uudd/submit_edge.py: the kept scratch trials' run dirs are on no site.)
Training rows: drawn by seed as the controls' (no data.train_draw override, D907). Hours: the F control's registry
estimate (V100) per sweep; wall limit x 1.5 + 15 min as submit_fixed_batch.py.
    python analysis/loop_transfer_uudd/submit_pt.py --arm PT|noLD|CC --site S [--parent <P_T best.pt>] [--dry]"""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(R, "sweep"))
from submit_fixed_batch import missing  # noqa: E402
import cfg_pairs  # noqa: E402

P = "uubar_ddbarg_qcdborn_nlo"
SEEDS = (42, 43, 44)
KS = {"PT": (4, 5, 6, 7, 8), "noLD": (4, 6), "CC": (4, 5, 6, 7, 8), "Scc": (5, 7, 8)}   # CC: every size PT reads (the drift gate failed, design (4))
FAM = {"PT": "ftLvbpropsrch", "noLD": "ftLvbpropsrch", "CC": "ftLvbpropsrch", "Scc": "scrvbpropsrch"}
EXTRA = {"PT": [], "noLD": ["fine_tune.layer_decay=1.0"], "CC": [], "Scc": []}
TAG = {"PT": "fbPT", "noLD": "fbnoLD", "CC": "fbCC", "Scc": "CC"}
OUT = os.path.join(HERE, "data", "pt_runs.json")
# the F controls' work, minutes: max over seeds 42-44 of their 'Finished training' lines, both stages (Jean Zay out_0.log of
# trial_<k>_rerunfbs4*, read 2026-12-21)
W_F = {4: 4.9, 5: 6.5, 6: 11.7, 7: 28.5, 8: 22.6}
# the S controls' work, the same rule (site logs of the Jean Zay arm K d5 / arm F d7, d8 runs, read 2026-12-21)
W_S = {5: 9.7, 7: 28.6, 8: 34.1}
L22 = "runs/ltu_pre_vb_L22/trial_0000/models/model_run0_best.pt"


def sweep(fam, k):
    return f"ltumk_shstd_{fam}{'16k' if k >= 7 else ''}_{P}_d{k}"


def cell(sw):
    """(kept trial dir, B2, the F control's hours): kept = lowest val_loss of the search (submit_fixed_batch.cells)"""
    bc = next(r for r in json.load(open(f"{R}/analysis/hp_defaults/data/batch_choice.json"))["searches"] if r["sweep"] == sw)
    st = json.load(open(f"{R}/sweeps_local/{sw}/driver_state.json"))["trials"].values()
    kept = min((t for t in st if isinstance(t.get("val_loss"), (int, float))), key=lambda t: t["val_loss"])
    assert int(float(kept["hp"]["training.batchsize"])) == bc["best_batch"], sw
    db = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    for arm in "FK":   # K: the search kept B2 itself, its control is the kept trial as run (submit_fixed_batch.py)
        h = [x for x, in db.execute("select est_gpu_hours from runs where note like ? and state = 'COMPLETED'", (f"{sw} arm {arm}:%",))]
        if h:
            return f"runs/{sw}/trial_{kept['hp_idx']:04d}", bc["choices"][1], max(h), arm.lower()
    return f"runs/{sw}/trial_{kept['hp_idx']:04d}", bc["choices"][1], None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(KS))
    ap.add_argument("--site", required=True)
    ap.add_argument("--parent", default=None, help="P_T's models/model_run0_best.pt, relative to the checkout (arm PT)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seeds", default="42,43,44")
    a = ap.parse_args()
    assert (a.arm == "PT") == bool(a.parent), "--parent is P_T's checkpoint, for arm PT only"
    cells = {k: cell(sweep(FAM[a.arm], k)) for k in KS[a.arm]}
    for k, (t, b2, h, ca) in cells.items():
        assert h, f"d{k}: no COMPLETED F or K control in the registry"
        assert a.arm in ("PT", "CC") or ca == "f" or a.arm == "Scc", (k, ca)
        print(f"d{k} {t} B2={b2} F-control est {h} GPU-h")
    par = a.parent or L22   # noLD and CC rerun the trial's own parent, L22
    src = lambda t, s, ca: f"{t}_rerun{ca}bs{s}" if a.arm == "Scc" else t   # Scc reruns the control's own run dir
    seeds = list(map(int, a.seeds.split(",")))
    need = {f"{src(t, s, ca)}/config.yaml" for t, _, _, ca in cells.values() for s in seeds} | {par + "*", f"{par.split('/models')[0]}/data_stats.json"}
    gone = missing(a.site, need) if not a.dry else []
    assert not gone, f"{a.site} lacks {gone}: site copy them first"
    taken = {r["run_dir"] for r in json.load(open(OUT))} if os.path.exists(OUT) else set()
    tag = TAG[a.arm]
    for k, (t0, b2, h, ca) in cells.items():
        for s in seeds:
            t = src(t0, s, ca)
            rd = f"{t}_rerun{tag}" if a.arm == "Scc" else f"{t}_rerun{tag}s{s}"
            if rd in taken and not a.dry:
                print(rd, "already submitted"); continue
            cmd = ["site", "submit", a.site, "FA", "scripts/job_rerun_trial.sh", "--item", "loop_transfer_uudd",
                   "--no-sync", "--allow-dirty", "--allow-stale",   # synced once before (site sync --allow-dirty): others' WIP stays local
                   "--note", f"loop_transfer_uudd step 37 {a.arm} d{k} s{s}: {t} at B2={b2}",
                   "--hdr=--time=%02d:%02d:00" % divmod(round(1.5 * (W_S if a.arm == "Scc" else W_F)[k] + 15), 60),   # the F controls' rule (submit_fixed_batch.py): 1.5 x work + 15 min
                   "--est-gpu-hours", f"{h:.2f}", "--disk-gb", "0.1",
                   "--", t, a.parent or "-", *([tag] if a.arm == "Scc" else [f"{tag}s{s}", f"seed={s}", f"training.batchsize={b2}"]), *EXTRA[a.arm]]
            ctl, csite, dec = cfg_pairs.pt(a.arm, t0, s, ca)   # tools/cfg_check.py reads them in the run (step 40)
            cmd = cfg_pairs.add_env(cmd, ctl, dec)
            if a.dry:
                print(" ".join(cmd)); continue
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            m = re.search(r"\brun\s+(FA-\S+)", r)
            rec = dict(arm=a.arm, k=k, seed=s, trial=t, B2=b2, run_dir=rd, site=a.site, rid=m.group(1) if m else None,
                       err=None if m else r[-400:])
            print(rd, rec["rid"] or rec["err"], flush=True)
            if rec["rid"]:
                cfg_pairs.record("loop_transfer_uudd", rd, a.site, ctl, csite, dec)
            old = json.load(open(OUT)) if os.path.exists(OUT) else []   # after every submission: a killed batch keeps its record
            json.dump(old + [rec], open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

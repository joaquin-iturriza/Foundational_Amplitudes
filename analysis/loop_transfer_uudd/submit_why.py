"""loop_transfer_uudd step 44 (Joaquin 2026-12-23 on pt_transfer: "Okay, but this is not an answer or an explanation.";
D946 "the preprocessing is V/B-U now, not V/B"): one-loop u u~ -> d d~ g on V/B - U, from scratch and fine-tuned from
three one-loop parents that differ only in their pools (step44_design.txt), D_train 10^2..10^4, seeds 42-44:
  S     from scratch, full property table (loop_r step 9's V/B - U scratch runs dropped six properties)
  L22   from the five 2 -> 2 processes (runs/ltu_pre_vb_L22tf32off/trial_0095_rerunvbsu, loop_r step 9)
  L22ddg from the same five and one-loop e+e- -> d d~ g (pretrained here)
  self  from u u~ -> d d~ g itself on the train-pool rows no fine-tune draws (pretrained here): the positive control
Every run is scripts/job_rerun_trial.sh on a saved config: the fine-tunes on the V/B fine-tune search's kept trials
(ftLvbpropsrch), S on loop_r step 9's V/B - U runs, the two pretrainings on the L22 parent's own config.
    python analysis/loop_transfer_uudd/submit_why.py rows
    python analysis/loop_transfer_uudd/submit_why.py submit [--dry]     # one site, after `site sync`; rerun: skips what is sent"""
import json
import os
import re
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import submit_pt as SP  # noqa: E402

SITE, P, SEEDS, KS = "ccin2p3", SP.P, (42, 43, 44), (4, 5, 6, 7, 8)
D = {4: 100, 5: 316, 6: 1000, 7: 3162, 8: 10000}
N_POOL = 50000
ROWS = "analysis/loop_transfer_uudd/data/why_self_rows.json"
OUT = os.path.join(HERE, "data", "why_runs.json")
VBSU = ["data.target_loop_subtract=U", "data.target_loop_factor_forward=true", "data.target_loop_factor_soft_x0=0.7"]
L22 = "runs/ltu_pre_vb_L22tf32off/trial_0095_rerunvbsu"
PRE = {"L22ddg": ("whyL22ddg", ["data.processes_file=recipes/ltu_mk_L22ddg.yaml"]),
       "self": ("whyself", [f"data.processes_file=recipes/transfer_probe_{P}.yaml", "data.train_draw=seed",
                            f"++data.train_rows_add={ROWS}"])}
T_PRE, H_PRE = "05:15:00", 3.4   # L22ddg trained 3.36 h on a V100 (2026-12-08); 1.5 x + 15 min
H_FT = {4: 0.1, 5: 0.15, 6: 0.25, 7: 0.45, 8: 0.45}   # loop_r step 9's estimates (m9_submit.sh)


def rows():
    """the train rows no fine-tune seed draws at any D_train (the draws nest in D: experiment._train_rows)"""
    import numpy as np
    used = np.unique(np.concatenate([np.random.default_rng(s).permutation(N_POOL)[:max(D.values())] for s in SEEDS]))
    r = np.setdiff1d(np.arange(N_POOL), used)
    json.dump(r.tolist(), open(os.path.join(SP.R, ROWS), "w"))
    print(len(r), "rows for the own-process parent")


def scratch_hp(k):
    """step 9's V/B - U from-scratch lr, batch and steps at D_train index k, from the args file it was submitted with. Its
    saved configs differ only in these (d4 against d5, read on CC 2026-12-23; the sweep configs at d6-d8), so the d5 one, on
    CC, serves every D_train and Jean Zay's copies are not needed"""
    w = open(os.path.join(SP.R, f"analysis/loop_r/chunks/lr_m9_vbsu_{P}_d{k}_s42.txt")).read().split()
    hp = [x for x in w if x.startswith(("training.lr=", "training.batchsize="))]
    assert len(hp) == 2 and w[2].isdigit() and set(VBSU) <= set(w), w
    return [f"data.train_subsample={D[k]}", f"training.iterations={w[2]}", f"training.increment_steps={w[2]}", *hp]


def jobs():
    """(name, args of job_rerun_trial.sh, wall, GPU-h, the pretraining it waits on)"""
    n = len(json.load(open(os.path.join(SP.R, ROWS))))
    for a, (tag, ov) in PRE.items():
        yield f"pre {a}", [L22, "-", tag, *ov, *([f"data.train_subsample={n}"] if a == "self" else [])], T_PRE, H_PRE, None
    wall = lambda w: "%02d:%02d:00" % divmod(round(1.5 * w + 15), 60)
    for k in KS:
        ft = SP.cell(SP.sweep("ftLvbpropsrch", k))[0]
        for s in SEEDS:
            yield (f"S d{k} s{s}", [f"runs/lr_m9_vbsu_{P}_d5_s42", "-", f"why_d{k}s{s}", *scratch_hp(k), f"seed={s}",
                                    "data.train_draw=seed", "data.drop_properties=[]"], wall({**SP.W_F, **SP.W_S}[k]), H_FT[k], None)
            for a in ("L22", *PRE):
                par = L22 if a == "L22" else f"{L22}_rerun{PRE[a][0]}"
                yield (f"{a} d{k} s{s}", [ft, f"{par}/models/model_run0_best.pt", f"why{a}s{s}", f"seed={s}", *VBSU],
                       wall(SP.W_F[k]), H_FT[k], f"pre {a}" if a in PRE else None)


def main():
    if sys.argv[1] == "rows":
        return rows()
    dry = "--dry" in sys.argv
    sent = {r["name"]: r for r in (json.load(open(OUT)) if os.path.exists(OUT) else [])}
    db = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    js = list(jobs())
    print(len(js), "jobs,", round(sum(j[3] for j in js), 1), "GPU-h")
    for name, args, wall, h, dep in js:
        if name in sent:
            continue
        cmd = ["site", "submit", SITE, "FA", "scripts/job_rerun_trial.sh", "--item", "loop_transfer_uudd", "--no-sync", "--allow-dirty",
               "--allow-stale", "--note", f"loop_transfer_uudd step 44 {name}", f"--hdr=--time={wall}", "--est-gpu-hours", str(h), "--disk-gb", "0.1"]
        if dep and not dry:
            cmd.append("--hdr=--dependency=afterok:%s" % db.execute("select sched_id from runs where id=?", (sent[dep]["rid"],)).fetchone()[0])
        cmd += ["--", *args]
        if dry:
            print(" ".join(cmd)); continue
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        m = re.search(r"\brun\s+(FA-\S+)", out)
        assert m, f"{name}: {out[-600:]}"
        sent[name] = dict(name=name, rid=m.group(1), run_dir=f"{args[0]}_rerun{args[2]}")
        json.dump(list(sent.values()), open(OUT, "w"), indent=1)   # after every submission: a killed batch keeps its record
        print(name, m.group(1), flush=True)


if __name__ == "__main__":
    main()

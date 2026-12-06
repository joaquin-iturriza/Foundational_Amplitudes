"""The scratch arm of the two-loop transfer study (plan kit_twoloop_data, D811/D812): per KIT two-loop target and
D_train, the 8-trial search's best trial (lowest val_loss_no_reg) and its per-event error on bulk_test.

    python3 analysis/kit_twoloop/scratch_read.py best                       # local: sweeps_local/ho2_scr_*
    python analysis/kit_twoloop/scratch_read.py collect <zz_delta dir> ...  # on the site (site run): one SCRREAD line each

Outputs hold KIT's confidential values (D808/D809): `best` writes under backups/ (gitignored), `collect` only prints.
Per run, from tools/eval_delta.py's preds_test.npz (raw = the trained target, KIT's ratio times its Born):
med_i |ln(|pred_i|/|true_i|)| (headline, D613/D636) and the wrong-sign share, mean(sign(pred_i) != sign(true_i)).
"""
import glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "backups", "kit_2026-12-04", "scratch_read")


def best():
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "sweeps_local", "ho2_scr_*"))):
        name = os.path.basename(d)
        res = [json.load(open(f)) for f in glob.glob(os.path.join(d, "results", "*.json"))]
        res = [r for r in res if r.get("val_loss") is not None]
        if not res:
            continue
        b = min(res, key=lambda r: r["val_loss"])
        proc, n = re.match(r"ho2_scr_(\w+?)_n(\d+)$", name).groups()
        rows.append({"search": name, "process": proc, "D": int(n), "n_trials": len(res), "best_hp": b["hp_idx"],
                     "trial": os.path.basename(b["run_dir"]), "val_loss_no_reg": b["val_loss"], "gpu": b.get("gpu")})
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "best.json"), "w"), indent=1)
    for r in rows:
        print(json.dumps(r))


def measure(pred, true):
    pred, true = np.ravel(pred), np.ravel(true)
    return {"med_abs_ln": float(np.median(np.abs(np.log(np.abs(pred) / np.abs(true))))),
            "wrong_sign": float(np.mean(np.sign(pred) != np.sign(true))), "n": int(true.size)}


def collect(dirs):
    for d in dirs:
        p = np.load(os.path.join(d, "preds_test.npz"))
        print("SCRREAD " + json.dumps({"dir": os.path.basename(d.rstrip("/")), **measure(p["raw_pred"], p["raw_truth"])}))


PROC = [("uugg", r"$e^+e^-\to u\bar u gg$ (LC)"), ("ggtt", r"$gg\to t\bar t$"), ("qqtt", r"$q\bar q\to t\bar t$"),
        ("gghh", r"$gg\to HH$")]


def plot():
    """med|ln| against D_train per target, from the SCRREAD lines saved under OUT (*.jsonl), seed 42 apart."""
    recs = []
    for f in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            m = re.match(r"ho2_scr_(\w+?)_n(\d+)__trial_\d+(_reruns(4[34]))?b?$", d["dir"])
            proc, n, _, seed = m.groups()
            recs.append({"panel": proc, "arm": "s42" if seed is None else "s4344", "x": int(n), "y": d["med_abs_ln"]})
    spec = {"kind": "panels", "out": os.path.join(OUT, "scratch_medln_D"), "records": recs, "xscale": "log",
            "yscale": "log", "xlabel": r"$D_{\rm train}$",
            "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
            "panels": [{"label": lab} for p, lab in PROC], "legend_panel": 3, "legend": "upper right", "panel_loc": "lower left",
            "arms": {"s42": {"label": "seed 42, reduced-precision matmul", "color": "blue", "marker": "o", "line": ""},
                     "s4344": {"label": "seeds 43, 44", "color": "vermillion", "marker": "s", "line": "", "open": True}}}
    for r in recs:
        r["panel"] = [p for p, _ in PROC].index(r["panel"])
    path = os.path.join(OUT, "scratch_medln_D.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "tools", "plot.py"), path])


if __name__ == "__main__":
    if sys.argv[1:2] == ["best"]:
        best()
    elif sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2:])
    elif sys.argv[1:2] == ["plot"]:
        plot()
    else:
        sys.exit(__doc__)

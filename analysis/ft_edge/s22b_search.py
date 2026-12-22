"""ft_edge step 22 Part B, step [18] (words-check 2026-12-22, item 4): is the 34000-step search's pick, the lowest validation
loss, also the setting of lowest median |ln r|? Descriptive, after the data. Needs `readout.py collect s22srch`.
    python3 analysis/ft_edge/s22b_search.py   -> figs/ft_edge_s22b_search.{png,pdf}, data/s22b_search.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import readout as RO  # noqa: E402
from s22b_read import r3  # noqa: E402
from s22b_traj_fig import LAB  # noqa: E402


def search():
    """per observed trial of the 34000-step search (one seed): its ranking loss (driver_state val_loss) and, at its selected
    checkpoint, the val and test median and MSE of ln V/B (reread s22srch); the ranks of the search's choice and of the lowest median"""
    d = json.load(open(os.path.join(ROOT, "sweeps_local", "ftedge_s22_spsrch34k_ee_ttbar_nlo", "driver_state.json")))["trials"]
    val, test, rows = RO.load("s22srch", "val")[1], RO.load("s22srch")[1], []
    for v in (d.values() if isinstance(d, dict) else d):
        if v.get("status") != "observed":
            continue
        k = [t for t in test if f"_t{v['hp_idx']}|" in t]
        assert len(k) == 1, (v["hp_idx"], k)
        a, b = RO.measures(val[k[0]]["r"].astype(float)), RO.measures(test[k[0]]["r"].astype(float))
        rows.append({"trial": v["hp_idx"], "hp": v.get("hp") or v.get("params"), "loss": v["val_loss"], "val_med": a["med_r"],
                     "val_mse": a["mse"], "test_med": b["med_r"], "test_mse": b["mse"]})
    rows.sort(key=lambda r: r["loss"])
    rank = lambda k: [sorted(x[k] for x in rows).index(r[k]) for r in rows]
    rho = lambda k: r3(np.corrcoef(rank("loss"), rank(k))[0, 1])   # Spearman's, no ties
    best = min(rows, key=lambda r: r["val_med"])
    # the settings the search did not try, at its seed (42), the same read: their lr lies in the widest gap of its trials' lr
    known = {}
    for st, a in (("s21", "SP"), ("s21", "SPatS"), ("s22b", "SPc")):
        k, = [t for t in RO.load(st, "val")[1] if f"|{a}_t" in t and t.endswith("|s42")]
        m = RO.measures(RO.load(st, "val")[1][k]["r"].astype(float))
        known[a] = {"val_med": r3(m["med_r"]), "val_mse": r3(m["mse"]), "pick_over_val_med": r3(rows[0]["val_med"] / m["med_r"]),
                    "val_mse_over_pick": r3(m["mse"] / rows[0]["val_mse"])}
    lr = sorted(r["hp"]["training.lr"] for r in rows)
    lo, hi = max(zip(lr, lr[1:]), key=lambda q: q[1] / q[0])
    KLR = {"SP": 2.83e-3, "SPatS": 1.83e-3, "SPc": 1.11e-3}   # data/step21_runs.json, step22_runs.json
    rec = [{"panel": i, "arm": "pick" if r is rows[0] else "trial", "x": r["hp"]["training.lr"], "y": r[k]}
           for i, k in enumerate(("val_med", "val_mse")) for r in rows]
    rec += [{"panel": i, "arm": a, "x": KLR[a], "y": m[k]} for i, k in enumerate(("val_med", "val_mse")) for a, m in known.items()]
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s22b_search", "records": rec, "ncols": 3, "legend_spare": True, "sharey": False, "xscale": "log",
            "arms": {"trial": {"label": "batch 237 to 2751", "color": "grey", "marker": "o", "line": ""},
                     "pick": {"label": "batch 710, lowest MSE\nof the filled points", "color": "purple", "marker": "X", "line": ""},
                     **{a: {"label": LAB[a][0].split("\n")[1], "color": LAB[a][1], "marker": LAB[a][2], "line": "", "open": True} for a in known}},
            "panels": [{"label": "", "ylabel": yl, "yscale": "log", "xlabel": "learning rate"} for yl in (r"$\mathrm{med}_{\rm val}|\ln r|$", r"MSE$_{\rm val}(\ln V/B)$")],
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", "s22b_search_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    out = {"rows": rows, "known_s42": known, "lr_gap": [r3(lo), r3(hi)], "n": len(rows), "spearman_val_med": rho("val_med"), "spearman_val_mse": rho("val_mse"), "spearman_test_med": rho("test_med"),
            "pick_val_med_rank": 1 + rank("val_med")[0], "pick_test_med_rank": 1 + rank("test_med")[0], "pick_val_med": r3(rows[0]["val_med"]),
            "best_val_med": r3(best["val_med"]), "best_trial": best["trial"], "pick_over_best_val_med": r3(rows[0]["val_med"] / best["val_med"])}
    json.dump(out, open(os.path.join(HERE, "data", "s22b_search.json"), "w"), indent=1)
    print(json.dumps(out))   # one line, read by tools/verify_claims.py


if __name__ == "__main__":
    search()

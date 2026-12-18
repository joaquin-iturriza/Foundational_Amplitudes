"""Plan loop_r step [20] (D904, D906 "all of them"): every best-against-best matched comparison of loop_r, drawn at the
batch each search kept (B*, left: its kept trial rerun, arm K) and at the fixed batch B2 (right: arm F, or K where the
search kept B2), the same rerun path and seed draw on both sides: med|ln(|V_pred|/|V_true|)| against D_train, 3-seed
median, bar min to max over seeds, from data/matched_step<N>Bs.json and <N>B2.json (matched.py read). Prints each
panel's verdicts and the B*/B2 per D_train for the caption. Figures figs/b2_<N>_<proc>.

    .venv-cpu/bin/python analysis/loop_r/b2_fig.py
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matched as M   # noqa: E402

BC = {x["sweep"]: x for x in json.load(open(M._BC))["searches"]}
STEPS = ("3c", "17s", "20s", "2m", "13", "17", "20", "23")


def pts(cells, arm, panel):
    out = []
    for k, d in sorted(cells.get(arm, {}).items(), key=lambda x: int(x[0])):
        v = list(d["bulk"].values())
        m = float(np.median(v))
        out.append({"panel": panel, "arm": arm, "x": 10 ** (int(k) / 2), "y": m, "yerr": [m - min(v), max(v) - m]})
    return out


for st in STEPS:
    S = M.STEPS[st + "B2"]
    for proc in S["procs"]:
        recs, R = [], {}
        for i, s in enumerate((st + "Bs", st + "B2")):
            R[s] = json.load(open(M.OUT % s))["procs"][proc]
            assert not json.load(open(M.OUT % s))["missing"], s
            for a in S["arms"]:
                recs += pts(R[s]["cells"], a, i)
        lo = min(r["y"] - r["yerr"][0] for r in recs) / 1.5
        hi = max(r["y"] + r["yerr"][1] for r in recs) * 1.5
        dec = [10.0 ** e for e in range(int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi))) + 1)]
        pan = {"yticks": dec} if len(dec) >= 2 else {}
        sys.stdout.flush()   # our lines out before plot.py writes to the same stdout
        M._draw({"kind": "panels", "records": recs, "arms": {a: M.ARM[a] for a in S["arms"]}, "xlabel": M.DLAB,
                 "ylabel": M.YLAB, "xscale": "log", "yscale": "log", "ylim": [lo, hi], "fixed_y": True,
                 "ncols": 3, "legend_spare": True, "legend": "upper left",
                 "panels": [{"label": f"{M.LAB[proc]}, batch $B^*$", **pan}, {"label": f"{M.LAB[proc]}, batch $B_2$", **pan}]},
                f"b2_{st}_{proc}")
        bt = {}
        for a in S["arms"]:
            for k in S["ks"]:
                t = S["tags"][a](proc, k, 42).split("__")[0]
                bt.setdefault(a, []).append(f"D_train={10 ** (k / 2):.0f}: B*={BC[t]['best_batch']}, B2={BC[t]['choices'][1]}")
        for s in R:
            for pair, d in R[s]["comparison"].items():
                b = d["bulk"]
                print("VERDICT", json.dumps({"step": s, "proc": proc, "pair": pair, "verdict": b["verdict"],
                                             "mean_r": b["mean_r"], "mean_s": b["mean_s"], "paired": b["paired_verdict"],
                                             "paired_mean": b["paired_mean"], "paired_se": b["paired_se"]}))
        print("BATCH", json.dumps({"fig": f"b2_{st}_{proc}", **bt}))
        print("FIG", os.path.join(M.FIG, f"b2_{st}_{proc}.png"))

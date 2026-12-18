"""Plan loop_r step [20] (D904, D906 "all of them"): the matched comparisons whose verdict changes at the fixed batch B2,
each drawn at the batch its search kept (B*, left) and at B2 (right): med|ln(|V_pred|/|V_true|)| against D_train,
3-seed median, bar min to max over seeds (3c at B*: seed 42 alone, no bar), from data/matched_step<N>.json and
data/matched_step<N>B2.json (matched.py read). Figures figs/b2_change_<N>_<proc>.

    .venv-cpu/bin/python analysis/loop_r/b2_fig.py
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matched as M   # noqa: E402

# (step, process, arm against V/B) of every changed verdict (section step [20]); 3c compares V/(BK_soft) with V/(BK)
CHANGED = (("3c", "uubar_Zg_nlo", ("vbks", "vbk")), ("17s", "v4_epem_ccxg_nlo", ("vbklo", "vb")),
           ("20s", "uubar_Zg_nlo", ("vbslo", "vb")), ("17", "uubar_ZZ_nlo", ("vbklo", "vb")),
           ("20", "uubar_ZZ_nlo", ("vbslo", "vb")))


def pts(cells, arm, panel):
    out = []
    for k, d in sorted(cells.get(arm, {}).items(), key=lambda x: int(x[0])):
        v = [x for x in d.get("bulk", {}).values() if x is not None]
        if not v:
            continue
        m = float(np.median(v))
        out.append({"panel": panel, "arm": arm, "x": 10 ** (int(k) / 2), "y": m,
                    **({"yerr": [m - min(v), max(v) - m]} if len(v) > 1 else {})})
    return out


for st, proc, arms in CHANGED:
    recs = []
    for i, s in enumerate((st, st + "B2")):
        C = json.load(open(M.OUT % s))["procs"][proc]["cells"]
        for a in arms:
            recs += pts(C, a, i)
    ks = {r["x"] for r in recs if r["panel"] == 1}
    recs = [r for r in recs if r["x"] in ks]   # the D_train both batches have (the B2 step's own range)
    lo = min(r["y"] - r.get("yerr", [0, 0])[0] for r in recs) / 1.5
    hi = max(r["y"] + r.get("yerr", [0, 0])[1] for r in recs) * 1.5
    M._draw({"kind": "panels", "records": recs, "arms": {a: M.ARM[a] for a in arms}, "xlabel": M.DLAB,
             "ylabel": M.YLAB, "xscale": "log", "yscale": "log", "ylim": [lo, hi], "fixed_y": True,
             "legend_each": False, "legend": "lower left", "legend_panel": 1,
             "panels": [{"label": f"{M.LAB[proc]}, batch $B^*$ (search's)"}, {"label": f"{M.LAB[proc]}, batch $B_2$"}]},
            f"b2_change_{st}_{proc}")
    print("FIG", os.path.join(M.FIG, f"b2_change_{st}_{proc}.png"))

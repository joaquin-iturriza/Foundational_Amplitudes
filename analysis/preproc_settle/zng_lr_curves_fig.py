#!/usr/bin/env python3
"""q qbar -> Z + n g, n = 1..4: the validation mu-MSE curve of every finished trial of the lr-only searches (D771 at
n = 1..3, D747 at n = 4), coloured by its peak lr, beside the one-run D749 configs at n = 1..3 (Joaquin 2026-12-04:
"Can you send me the plots for the lr optimization, training curves and a preliminary version of the final figure
for z+ng?"). One figure per network, one panel per n.

Reads data/kit_curves_zng123_search.json (the n <= 3 searches) and data/kit_curves_zng_collab.json (the n = 4 searches
and the D749 runs), both written by tools/kit_curves.py sweep (val_mse_curve per trial, every 1000 steps), and
data/zng_collab_runs.json for the D749 run that blew up (its blow-up step, drawn as a vertical line: its result.json
was never written, so no mu-MSE curve exists). Writes data/zng_lr_curves_{lloca,slim}.plot.json for tools/plot.py.
    python analysis/preproc_settle/zng_lr_curves_fig.py
    for m in lloca slim; do python tools/plot.py analysis/preproc_settle/data/zng_lr_curves_$m.plot.json; done"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(HERE, "data")
SEARCH = json.load(open(os.path.join(D, "kit_curves_zng123_search.json")))
COLLAB = json.load(open(os.path.join(D, "kit_curves_zng_collab.json")))
RUNS = json.load(open(os.path.join(D, "zng_collab_runs.json")))
YLAB = r"$\langle(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2\rangle/\sigma^2_{\ln R}$"
EDGES = [5e-4, 1.5e-3, 3e-3, 6e-3, 1.2e-2, 2e-2]           # peak-lr bins, one colour each
COLS = ["#0d0887", "#7e03a8", "#cc4778", "#f89540", "#c8a000"]


def fmt(v):
    e = int(math.floor(math.log10(v))); m = v / 10 ** e
    return rf"{m:.2g}\times10^{{{e}}}" if abs(m - 1) > 1e-6 else rf"10^{{{e}}}"


def lr_bin(lr):
    return next(i for i in range(len(COLS)) if lr < EDGES[i + 1])


def main():
    for net in ("lloca", "slim"):
        recs, used, div, trials = [], set(), None, []
        for n in (1, 2, 3, 4):
            name = f"zng{n}_{net}_lr_search" if n < 4 else f"zng4_{net}_lr_defaults"
            src = SEARCH if n < 4 else COLLAB
            for t in src.get(name, {}).get("trials", []):
                b = lr_bin(t["hp"]["training.lr"]); used.add(b)
                st = t.get("steps") or [1000 * (i + 1) for i in range(len(t["val"]))]
                arm = f"b{b}|{name}|{t['file']}"   # one arm per trial (plot.py sorts an arm's points by x)
                trials.append((arm, b))
                recs += [{"panel": n - 1, "arm": arm, "x": s, "y": y} for s, y in zip(st, t["val"]) if y]
            if n < 4:
                rows = COLLAB.get(f"zng{n}_{net}_lr_fixed", {}).get("trials", [])
                for t in rows:
                    st = t.get("steps") or [1000 * (i + 1) for i in range(len(t["val"]))]
                    recs += [{"panel": n - 1, "arm": "fixed", "x": s, "y": y} for s, y in zip(st, t["val"]) if y]
                r = RUNS.get(f"{net}|{n}", {})
                if not rows and r.get("diverged_step"):
                    div = (n, r["diverged_step"])
        ys = [d["y"] for d in recs if d["y"] == d["y"]]
        lo, hi = 10 ** math.floor(math.log10(min(ys))), 10 ** math.ceil(math.log10(max(ys)))
        if div:   # the blow-up step over the plotted range, whole decades (a stray tick at the data's edge fails layout)
            recs += [{"panel": div[0] - 1, "arm": "div", "x": div[1], "y": y} for y in (lo, hi)]
        lr_fixed = RUNS[f"{net}|1"]["lr"]
        # each bin's legend entry is a key arm with no records (the legend box names every bin and line
        # style, also those drawn only in a later panel)
        arms = {f"key{b}": {"label": rf"$\eta_{{\max}}\in[{fmt(EDGES[b])},\,{fmt(EDGES[b + 1])})$", "color": COLS[b],
                            "marker": None, "lw": 1, "key": True} for b in sorted(used)}
        arms.update({arm: {"label": None, "color": COLS[b], "marker": None, "lw": 1} for arm, b in trials})
        arms["fixed"] = {"label": rf"single run, $\eta_{{\max}}={fmt(lr_fixed)}$", "color": "black", "marker": None,
                         "line": "--", "lw": 1}
        if div:
            arms["div"] = {"label": None, "color": "black", "marker": None, "line": ":", "lw": 1}
            arms["keydiv"] = {"label": "single run, diverged", "color": "black", "marker": None, "line": ":", "lw": 1, "key": True}
        spec = {"kind": "panels", "out": f"analysis/preproc_settle/figs/zng_lr_curves_{net}", "ncols": 5, "legend": "upper left",
                "panels": [{"label": rf"$q\bar q\to Z+{n}g$"} for n in (1, 2, 3, 4)], "panel_loc": "upper right",
                "xlabel": "training step", "ylabel": YLAB, "yscale": "log", "ylim": [lo, hi * 10],   # the legend in the grid's spare box, one row (ncols 5): in a panel it covered the curves, a 2x3 grid leaves a hole (2026-12-04)
                "records": recs, "arms": arms}
        p = os.path.join(D, f"zng_lr_curves_{net}.plot.json")
        json.dump(spec, open(p, "w"), indent=1)
        print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    main()

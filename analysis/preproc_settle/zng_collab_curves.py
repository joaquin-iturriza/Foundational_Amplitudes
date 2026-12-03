#!/usr/bin/env python3
"""q qbar -> Z + n g: validation and training mu-MSE against step of every current-setup run (D749 n=1..3, D747 n=4
bests), one figure per network, beside the earlier-setup LLoCa runs (Joaquin 2026-12-03: "the results you are showing
to me don't make sense at all, they are orders of magnitude worse that the arbitrary setup doing nothing at all, can
you explain to me how this is possible?").

Reads data/kit_curves_zng_collab.json (tools/kit_curves.py sweep: val_mse_curve, train_eval_mse_curve per trial) and
data/zng_collab_early_curves.json (the earlier runs' result.json curves and config.yaml, read on CC). Writes
data/zng_collab_curves_{lloca,slim}.plot.json for tools/plot.py.
    python analysis/preproc_settle/zng_collab_curves.py && for m in lloca slim; do
        python tools/plot.py analysis/preproc_settle/data/zng_collab_curves_$m.plot.json; done"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CUR = json.load(open(os.path.join(HERE, "data", "kit_curves_zng_collab.json")))
EARLY = json.load(open(os.path.join(HERE, "data", "zng_collab_early_curves.json")))
BEST4 = {"lloca": "hp0670", "slim": "hp1333"}   # the n=4 points of the zng_collab figures (search bests)
COL = {1: "blue", 2: "green", 3: "orange", 4: "purple"}
YLAB = r"$\langle(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2\rangle/\sigma^2_{\ln R}$"   # F cancels in the difference; sigma: the standardization of ln R


def curve(r):
    st = r.get("steps") or [1000 * (i + 1) for i in range(len(r["val"]))]
    return st, r["val"], r["train"]


def main():
    for net in ("lloca", "slim"):
        arms, recs = {}, []
        for n in (1, 2, 3, 4):
            name = f"zng{n}_{net}_lr_fixed" if n < 4 else f"zng4_{net}_lr_defaults"
            rows = [r for r in CUR.get(name, {}).get("trials", []) if n < 4 or r["file"].startswith(BEST4[net])]
            if not rows:   # LLoCa n=2 diverged (FA-ccin2p3-c6f6acfa): no result file, no mu-MSE curves
                continue
            st, v, t = curve(rows[0])
            arms[f"v{n}"] = {"label": f"$n={n}$", "color": COL[n], "marker": None, "lw": 1}
            arms[f"t{n}"] = {"label": None, "color": COL[n], "marker": None, "line": "--", "lw": 1}
            recs += [{"arm": f"v{n}", "x": s, "y": y} for s, y in zip(st, v) if y]
            recs += [{"arm": f"t{n}", "x": s, "y": y} for s, y in zip(st, t or []) if y]
        if net == "lloca":
            for key, lab in (("zng1", r"$n=1$, Adam"), ("zng3", r"$n\leq3$, Adam")):
                c = EARLY[key]["curves"]
                st = [1000 * (i + 1) for i in range(len(c["val_mse_curve"]))]
                arms["ev" + key] = {"label": lab, "color": "vermillion" if key == "zng1" else "sky", "marker": None, "lw": 1}
                recs += [{"arm": "ev" + key, "x": s, "y": y} for s, y in zip(st, c["val_mse_curve"])]
                if c.get("train_eval_mse_curve"):
                    arms["et" + key] = {"label": None, "color": "vermillion", "marker": None, "line": "--", "lw": 1}
                    recs += [{"arm": "et" + key, "x": s, "y": y} for s, y in zip(st, c["train_eval_mse_curve"])]
        # legend entries for the line styles
        arms["sv"] = {"label": "validation", "color": "black", "marker": None, "lw": 1}
        arms["st"] = {"label": "training", "color": "black", "marker": None, "line": "--", "lw": 1}
        recs += [{"arm": "sv", "x": 1, "y": float("nan")}, {"arm": "st", "x": 1, "y": float("nan")}]
        ys = [r["y"] for r in recs if r["y"] == r["y"]]
        spec = {"kind": "metric", "out": f"analysis/preproc_settle/figs/zng_collab_curves_{net}",
                "arms": arms, "records": recs, "xlabel": "training step", "ylabel": YLAB, "yscale": "log",
                "ylim": [min(ys) / 3, max(ys) * 1e9], "legend": "upper right", "process": r"$q\bar q\to Z+ng$",
                "process_loc": "lower left"}
        p = os.path.join(HERE, "data", f"zng_collab_curves_{net}.plot.json")
        json.dump(spec, open(p, "w"), indent=1)
        print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    main()

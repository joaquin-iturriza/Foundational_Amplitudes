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
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CUR = json.load(open(os.path.join(HERE, "data", "kit_curves_zng_collab.json")))
EARLY = json.load(open(os.path.join(HERE, "data", "zng_collab_early_curves.json")))
DIV = {k: r for k, r in json.load(open(os.path.join(HERE, "data", "zng_collab_runs.json"))).items() if "diverged_step" in r}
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
            if not rows:   # a run that blew up has no result file and its log no mu-MSE: its blow-up step is drawn
                d = DIV.get(f"{net}|{n}")
                if d:
                    arms[f"d{n}"] = {"label": f"$n={n}$, diverged", "color": COL[n],
                                     "marker": None, "line": ":", "lw": 1}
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
        for n in (1, 2, 3, 4):   # the blow-up step as a vertical line over the plotted range
            if f"d{n}" in arms:
                recs += [{"arm": f"d{n}", "x": DIV[f"{net}|{n}"]["diverged_step"], "y": y} for y in (10 ** math.ceil(math.log10(min(ys))), 10 ** math.floor(math.log10(max(ys))))]   # whole decades: the
                # exact data extremes made plot_style's layout check fail on a stray 1e-18 tick
        spec = {"kind": "metric", "out": f"analysis/preproc_settle/figs/zng_collab_curves_{net}",
                "arms": arms, "records": recs, "xlabel": "training step", "ylabel": YLAB, "yscale": "log",
                "ylim": [min(ys) / 3, max(ys) * 1e9], "legend": "upper right", "process": r"$q\bar q\to Z+ng$",
                "process_loc": "lower left"}
        p = os.path.join(HERE, "data", f"zng_collab_curves_{net}.plot.json")
        json.dump(spec, open(p, "w"), indent=1)
        print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


def nll(log, key="lloca|2"):
    """The validation NLL against step of a run that blew up, read from its log (`site logs <run> -n 100000`; its
    'Val loss: <v> | step <s>' lines, the HETEROSC Gaussian NLL of the standardised target), to its blow-up step:
    data/zng_collab_nll_<net>_n<n>.json and its plot spec."""
    import re
    net, n = key.split("|")
    pts = [(int(m.group(2)), float(m.group(1))) for m in re.finditer(r"Val loss: (\S+) \| step (\d+)", open(log).read())]
    d = DIV[key]
    best = min(pts, key=lambda p: p[1])
    arms = {"v": {"label": "validation", "color": COL[int(n)], "marker": "o", "lw": 1},
            "b": {"label": "lowest", "color": "black", "marker": "*", "line": ""}}
    ck = d["checkpoint_step"]   # the checkpoint the per-n figures read (heterosc_select mu_mse), from zng_collab_runs.json
    arms["c"] = {"label": "checkpoint read", "color": "vermillion", "marker": "D", "line": "", "open": True}
    arms["d"] = {"label": "diverged", "color": "grey", "marker": None, "line": ":", "lw": 1}
    ys = [v for _, v in pts]
    recs = ([{"arm": "v", "x": s, "y": v} for s, v in pts] + [{"arm": "b", "x": best[0], "y": best[1]}]
            + [{"arm": "c", "x": s, "y": v} for s, v in pts if s == ck]
            + [{"arm": "d", "x": d["diverged_step"], "y": y} for y in (min(ys) - 0.3, max(ys) + 1.2)])
    base = f"zng_collab_nll_{net}_n{n}"
    json.dump({"run": d["rid"], "log_points": pts, "diverged_step": d["diverged_step"]},
              open(os.path.join(HERE, "data", base + ".json"), "w"), indent=1)
    ys = [v for _, v in pts]
    spec = {"kind": "metric", "out": f"analysis/preproc_settle/figs/{base}", "arms": arms, "records": recs,
            "xlabel": "training step", "ylabel": r"$\langle(y_{\rm pred}-y_{\rm true})^2/2\sigma^2+\ln\sigma\rangle$",
            "ylim": [min(ys) - 0.3, max(ys) + 1.2], "xlim": [0, d["diverged_step"] * 1.05], "legend": "upper right",
            "process": r"$q\bar q\to Z+2g$", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", base + ".plot.json")
    json.dump(spec, open(p, "w"), indent=1)
    print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    import sys
    nll(sys.argv[2]) if sys.argv[1:2] == ["nll"] else main()

#!/usr/bin/env python3
"""q qbar -> Z + n g, n = 1..4: the validation mu-MSE curve of every finished trial of the lr-only searches (D771 at
n = 1..3, D747 at n = 4), coloured by its peak lr, beside the one-run D749 configs at n = 1..3 (Joaquin 2026-12-04:
"Can you send me the plots for the lr optimization, training curves and a preliminary version of the final figure
for z+ng?"). One figure per network, one panel per n.

Reads data/kit_curves_zng123_search.json (the n <= 3 searches) and data/kit_curves_zng_collab.json (the n = 4 searches
and the D749 runs), both written by tools/kit_curves.py sweep (val_mse_curve per trial, every 1000 steps), and
data/zng_collab_runs.json for the D749 run that blew up (its blow-up step, drawn as a vertical line: its result.json
was never written, so no mu-MSE curve exists). Writes data/zng_lr_curves_{lloca,slim}.plot.json (the records and arm
styles) and draws figs/zng_lr_curves_{lloca,slim}.png/.pdf, a 2x2 of n = 1..4.
    python analysis/preproc_settle/zng_lr_curves_fig.py
# plot.py cannot: a 2x2 with its own y range per panel and the legend split over two panels (one 7-entry legend
# in a shared-y panel covered the Z+1g curves and grew the range to 1e25; panel files are refused by send_check)."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(HERE, "data")
SEARCH = json.load(open(os.path.join(D, "kit_curves_zng123_search.json")))
COLLAB = json.load(open(os.path.join(D, "kit_curves_zng_collab.json")))
RUNS = json.load(open(os.path.join(D, "zng_collab_runs.json")))
YLAB = r"$\langle(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2\rangle/\sigma^2_{\ln R}$"
EDGES = [1.5e-4, 5e-4, 1.5e-3, 3e-3, 6e-3, 1.2e-2, 2.5e-2, 7e-2]   # peak-lr bins over the widened windows (D792)
COLS = ["#0d0887", "#5302a3", "#8b0aa5", "#b83289", "#db5c68", "#f48849", "#c8a000"]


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
        lr_fixed = RUNS[f"{net}|1"]["lr"]
        # each bin's legend entry is a key arm with no records (the legend box names every bin and line
        # style, also those drawn only in a later panel)
        arms = {f"key{b}": {"label": rf"$10^3\eta_{{\max}}\in[{EDGES[b] * 1e3:g},\,{EDGES[b + 1] * 1e3:g})$", "color": COLS[b],
                            "marker": None, "lw": 1, "key": True} for b in sorted(used)}
        arms.update({arm: {"label": None, "color": COLS[b], "marker": None, "lw": 1} for arm, b in trials})
        arms["fixed"] = {"label": rf"single run, $10^3\eta_{{\max}}={lr_fixed * 1e3:.2g}$", "color": "black", "marker": None,
                         "line": "--", "lw": 1}
        if div:
            arms["div"] = {"label": None, "color": "black", "marker": None, "line": ":", "lw": 1}
            arms["xdiv"] = {"label": "single run, diverged", "color": "black", "marker": None, "line": ":", "lw": 1, "key": True}
        spec = {"out": f"analysis/preproc_settle/figs/zng_lr_curves_{net}", "div": div, "records": recs, "arms": arms}
        json.dump(spec, open(os.path.join(D, f"zng_lr_curves_{net}.plot.json"), "w"), indent=1)
        draw(spec)


def draw(spec):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plot_style as ps
    from plot import _style
    ps.use()
    fig, axs = ps.figure(ncols=2, nrows=2)   # own y range per panel (no sharey): a shared range grew to 1e25
    for i, ax in enumerate(axs.ravel()):
        for arm, a in spec["arms"].items():
            r = sorted((d for d in spec["records"] if d["arm"] == arm and d["panel"] == i), key=lambda d: d["x"])
            if r:
                ax.plot([d["x"] for d in r], [d["y"] for d in r], **dict(_style(ps, a), label=None))
        if spec["div"] and spec["div"][0] - 1 == i:   # the diverged single run's blow-up step
            ax.axvline(spec["div"][1], **dict(_style(ps, spec["arms"]["div"]), label=None, marker=None))
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_ylabel(YLAB)
        ps.process_label(ax, rf"$q\bar q\to Z+{i + 1}g$", loc="upper right")
        # the keys of all four panels, split so each legend fits its panel: the lr bins in Z+3g, the single runs in
        # Z+1g (one 7-entry legend squashed the Z+3g curves into a corner, 2026-12-04)
        keys = [a for arm, a in spec["arms"].items() if a.get("label") and arm.startswith("key") == (i == 2)]
        if i in (0, 2) and keys:
            for a in keys:
                ax.plot([], [], **_style(ps, a))
            ps.legend(ax, "lower left", **({"ncol": 2} if len(keys) > 5 else {}))   # 7 lr bins in one column grew the y range to 1e-29
            ps.make_room(ax, max_growth=3.0)
    ps.save(fig, os.path.join(ROOT, spec["out"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""q qbar -> Z + n g, n = 1..4: the validation mu-MSE curve of every finished trial of the lr-only searches (D771 at
n = 1..3, D747 at n = 4), coloured by its peak lr (Joaquin 2026-12-04:
"Can you send me the plots for the lr optimization, training curves and a preliminary version of the final figure
for z+ng?"). One figure per network, one panel per n.

Reads data/kit_curves_zng123_search.json (the n <= 3 searches) and data/kit_curves_zng4_search.json (the n = 4
searches), both written by tools/kit_curves.py sweep (val_mse_curve per trial, every 1000 steps); the D749 single runs
are left out (Joaquin 2026-12-07: "you are trying to show too much"). Writes data/zng_lr_curves_{lloca,slim}.plot.json (the records and arm
styles) and draws figs/zng_lr_curves_{lloca,slim}.png/.pdf, a 2x2 of n = 1..4.
    python analysis/preproc_settle/zng_lr_curves_fig.py
# plot.py cannot: a 2x2 with its own y range per panel and the legend in one chosen panel (one 7-entry legend
# in a shared-y panel covered the Z+1g curves and grew the range to 1e25; panel files are refused by send_check)."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(HERE, "data")
SEARCH = json.load(open(os.path.join(D, "kit_curves_zng123_search.json")))
COLLAB = json.load(open(os.path.join(D, "kit_curves_zng4_search.json")))
YLAB = r"$\langle(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2\rangle/\sigma^2_{\ln R}$"
EDGES = [1.5e-4, 5e-4, 1.5e-3, 3e-3, 6e-3, 1.2e-2, 2.5e-2, 7e-2, 2.4e-1]   # peak-lr bins over the widened windows (D792; last bin: the Z+4g slim decade up)
COLS = ["#0d0887", "#5302a3", "#8b0aa5", "#b83289", "#db5c68", "#f48849", "#c8a000", "#6b4f00"]


def fmt(v):
    e = int(math.floor(math.log10(v))); m = v / 10 ** e
    return rf"{m:.2g}\times10^{{{e}}}" if abs(m - 1) > 1e-6 else rf"10^{{{e}}}"


def lr_bin(lr):
    return next(i for i in range(len(COLS)) if lr < EDGES[i + 1])


def lr_of(name, f):
    """A trial's lr from the local driver state (its run dir's config.yaml may sit in a site archive)."""
    st = json.load(open(os.path.join(ROOT, "sweeps_local", name, "driver_state.json")))["trials"].values()
    return next(t["hp"]["training.lr"] for t in st if t["hp_idx"] == int(f[2:6]))


def main():
    for net in ("lloca", "slim"):
        recs, used, trials = [], set(), []
        for n in (1, 2, 3, 4):
            name = f"zng{n}_{net}_lr_search" if n < 4 else f"zng4_{net}_lr_defaults"
            src = SEARCH if n < 4 else COLLAB
            for t in src.get(name, {}).get("trials", []):
                b = lr_bin(t["hp"].get("training.lr") or lr_of(name, t["file"])); used.add(b)
                st = t.get("steps") or [1000 * (i + 1) for i in range(len(t["val"]))]
                arm = f"b{b}|{name}|{t['file']}"   # one arm per trial (plot.py sorts an arm's points by x)
                trials.append((arm, b))
                recs += [{"panel": n - 1, "arm": arm, "x": s, "y": y} for s, y in zip(st, t["val"]) if y]
        # each bin's legend entry is a key arm with no records (the legend box names every bin and line
        # style, also those drawn only in a later panel)
        arms = {f"key{b}": {"label": rf"$[{EDGES[b] * 1e3:g},\,{EDGES[b + 1] * 1e3:g})$", "color": COLS[b],
                            "marker": None, "lw": 1, "key": True} for b in sorted(used)}
        arms.update({arm: {"label": None, "color": COLS[b], "marker": None, "lw": 1} for arm, b in trials})
        for n in (1, 2, 3, 4):   # the caption's counts, read from the drawn records
            drawn = {d["arm"] for d in recs if d["panel"] == n - 1}
            print(f"{net} Z+{n}g: {len(drawn)} trial curves drawn, every 1000 steps to step "
                  f"{max([d['x'] for d in recs if d['panel'] == n - 1], default=0)}")
        spec = {"out": f"analysis/preproc_settle/figs/zng_lr_curves_{net}", "records": recs, "arms": arms}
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
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_ylabel(YLAB)
        ps.process_label(ax, rf"$q\bar q\to Z+{i + 1}g$", loc="upper right")
        # the lr-bin keys of all four panels in one panel only (in Z+3g the legend grew the y range by 9 decades)
        keys = [a for arm, a in spec["arms"].items() if a.get("label")]
        if i == 0 and keys:   # Z+1g: its lower left is empty; in Z+4g a 2e6 spike (lr 7.4e-2) left no room (2026-12-08)
            for a in keys:
                ax.plot([], [], **_style(ps, a))
            ps.legend(ax, "lower left", ncol=4, fontsize=ps.LEGEND_MIN_PT, title=r"$10^3\eta_{\max}\in$", title_fontsize=ps.LEGEND_MIN_PT)   # 4 columns at the smallest font: taller legends grew the y range by 6-9 decades (2026-12-07; 8 bins in 3 columns pushed a tick off the canvas, 2026-12-08)
            ps.make_room(ax, max_growth=2.0)
    ps.save(fig, os.path.join(ROOT, spec["out"]))


if __name__ == "__main__":
    main()

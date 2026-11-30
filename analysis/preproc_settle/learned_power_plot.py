"""Figures of learned_power.py (D662): per process the fitted-power target's half-width against the fixed-power one,
and per category the target distributions of the process at that category's median ratio, in target_hists' layout."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
NAMES = {"plain": "no preprocessing", "suprio": "R as in eq. 3,\nfixed power", "learned": "R as in eq. 3,\nfitted power"}
CATS = ("massive line", "one in one out", "several lines", "all-gluon")
SYM = {1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e", 13: r"\mu", 15: r"\tau", 12: r"\nu_e", 14: r"\nu_\mu",
       16: r"\nu_\tau", 21: "g", 22: r"\gamma", 23: "Z", 24: "W", 25: "h"}


def label(pdgs):
    def one(p):
        s = SYM[abs(p)]
        if abs(p) in (11, 13, 15, 24):   # e-, mu-, tau- and W+ have positive ids
            return s + ("^-" if (p > 0) == (abs(p) != 24) else "^+")
        return r"\bar " + s if p < 0 else s
    return "$" + " ".join(one(p) for p in pdgs[:2]) + r"\to " + " ".join(one(p) for p in pdgs[2:]) + "$"


def _band(ax, x, v, nb, **st):
    e = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
    k = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
    ax.plot([np.median(x[k == i]) for i in range(len(e) - 1)], [np.median(v[k == i]) for i in range(len(e) - 1)],
            marker="o", **st)


def plot():
    import matplotlib.pyplot as plt
    import plot_style as ps
    m = json.load(open(os.path.join(HERE, "data", "learned_power.json")))
    z = np.load(os.path.join(HERE, "data", "learned_power.npz"))
    col = {"plain": ps.C.blue, "suprio": ps.C.green, "learned": ps.C.vermillion}
    ccol = dict(zip(CATS, (ps.C.blue, ps.C.orange, ps.C.green, ps.C.purple)))
    rows = [(s, n, r) for s, d in m["rows"].items() for n, r in d.items()]
    # 1. half-widths, fitted against fixed power
    fig, ax = ps.figure(1, 1)
    for c in CATS:
        for held, mk in ((False, "o"), (True, "^")):
            rr = [r for s, n, r in rows if r["cat"] == c and (s != "train") == held]
            if rr:
                ax.scatter([r["hw"]["suprio"] for r in rr], [r["hw"]["learned"] for r in rr], s=12, marker=mk,
                           color=ccol[c], label=f"{c}, {'held out' if held else 'training'}")
    lo = min(min(r["hw"]["suprio"], r["hw"]["learned"]) for *_, r in rows)
    hi = max(max(r["hw"]["suprio"], r["hw"]["learned"]) for *_, r in rows)
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.8, label="equal width")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("half-width of the target, fixed power"); ax.set_ylabel("half-width of the target, fitted power")
    ps.legend(ax, "upper left", fontsize=7)
    ps.save(fig, os.path.join(HERE, "figs", "learned_power_widths"))
    plt.close(fig)
    # 2. per category, the process at the category's median ratio
    for c in CATS:
        rr = sorted([(r["hw"]["learned"] / r["hw"]["suprio"], s, n, r) for s, n, r in rows if r["cat"] == c],
                    key=lambda t: t[0])
        if not rr:
            continue
        _, s, n, r = rr[len(rr) // 2]
        v = {k: z[f"{s}|{n}|{k}"].astype(float) for k in NAMES}
        v = {k: x - np.median(x) for k, x in v.items()}
        X = [(z[f"{s}|{n}|lymin"].astype(float), r"$\log_{10}y_{\min}$," "\n" r"$y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$"),
             (0.5 * z[f"{s}|{n}|lnshat"].astype(float), r"$\ln\sqrt{\hat s}$," "\n" r"$\sqrt{\hat s}$ in GeV")]
        fig, axs = ps.figure(1, 3)
        axs = np.ravel(axs)
        e = np.linspace(min(x.min() for x in v.values()), max(x.max() for x in v.values()), 61)
        for k, x in v.items():
            axs[0].stairs(np.histogram(x, e)[0], e, color=col[k])
        axs[0].set_yscale("log"); axs[0].set_xlabel("target, shifted so its\noverall median is 0")
        axs[0].set_ylabel("events")
        for i, (xv, xl) in enumerate(X, 1):
            for k, x in v.items():
                _band(axs[i], xv, x, 12, color=col[k], **({"label": NAMES[k]} if i == 2 else {}))
            a, b = axs[i].get_ylim()
            axs[i].set_ylim(a, b + (1.6 if i == 2 else 0.05) * (b - a))
            axs[i].set_xlabel(xl); axs[i].set_ylabel("median per bin of the shifted target")
            axs[i].margins(x=0.06)
        ps.process_label(axs[0], label(r["pdgs"]))
        ps.legend(axs[2], "upper right", fontsize=7.5)
        ps.save(fig, os.path.join(HERE, "figs", "learned_power_" + c.replace(" ", "_").replace("-", "_")))
        plt.close(fig)
        print(c, s, n, "ratio fitted/fixed %.3f" % (r["hw"]["learned"] / r["hw"]["suprio"]), r["hw"])
    # summary per category
    for c in CATS:
        for held in (False, True):
            rr = [r for s, n, r in rows if r["cat"] == c and (s != "train") == held]
            if not rr:
                continue
            q = np.array([r["hw"]["learned"] / r["hw"]["suprio"] for r in rr])
            nar = sum(r["ratio_ci"][1] < 1 for r in rr); wid = sum(r["ratio_ci"][0] > 1 for r in rr)
            print(f"{c:15s} {'held out' if held else 'training':9s} n={len(rr):4d} median ratio {np.median(q):.3f} "
                  f"(q10 {np.quantile(q, .1):.3f}, q90 {np.quantile(q, .9):.3f}); fitted narrower {nar}, wider {wid}")

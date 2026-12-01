"""Figures of learned_power.py (D662): per process the fitted-power target's half-width against the fixed-power one,
and per category the target distributions of the process at that category's median ratio, in target_hists' layout."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
NAMES = {"plain": "no preprocessing", "emis": "eikonal and couplings\nremoved", "hybrid": "mass dimension removed",
         "dipole": "Maitre", "suprio": "$R$ as in eq. 3,\nfixed power", "learned": "$R$ as in eq. 3,\nfitted power",
         "learned_kept": "$R$ as in eq. 3, fitted power,\ngluon-less chains kept"}
OTHERS = ("emis", "hybrid", "dipole", "suprio", "learned", "learned_kept")   # against no preprocessing, in this order in every figure
LS = {"hybrid": {"linestyle": "--"}}   # as target_hists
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
    col = {"plain": ps.C.blue, "emis": ps.C.vermillion, "hybrid": ps.C.orange, "dipole": ps.C.sky, "suprio": ps.C.green,
           "learned": ps.C.purple, "learned_kept": ps.C.grey}
    ccol = dict(zip(CATS, (ps.C.blue, ps.C.orange, ps.C.green, ps.C.purple)))
    rows = [(s, n, r) for s, d in m["rows"].items() for n, r in d.items()]
    # 1a. learned_power_widths: one panel per category, one row per target, each process's half-width over its
    # half-width with no preprocessing; training processes (circles) just above the row, held-out (triangles) below
    rng = np.random.default_rng(0)
    TT = {"train": "training", "held": "held out"}
    LAB = {k: v.replace("\n", " ") for k, v in NAMES.items()}   # one-line labels, Joaquin's D663 names
    fig, axs = ps.figure(ncols=1, nrows=4, sharex=True)   # one column: the long target names fit as y tick labels
    for ax, c in zip(axs, CATS):
        for k, a in enumerate(OTHERS):
            y0 = len(OTHERS) - 1 - k
            for held, mk, dy in ((False, "o", 0.15), (True, "^", -0.15)):
                q = [r["hw"][a] / r["hw"]["plain"] for s, n, r in rows
                     if r["cat"] == c and (s != "train") == held and a in r["hw"]]   # no Maitre term: no dipole target
                if q:
                    ax.scatter(q, y0 + dy + rng.uniform(-0.06, 0.06, len(q)), s=5, marker=mk, color=col[a], alpha=0.45)
        ax.axvline(1.0, color="0.5", linestyle=":")
        ax.set_xscale("log")
        ax.set_yticks(range(len(OTHERS))); ax.set_yticklabels([LAB[a] for a in OTHERS[::-1]])
        ax.set_ylim(-0.6, len(OTHERS) + 0.9)   # an empty row on top holds the category label
        ps.process_label(ax, c)
    axs[-1].set_xlabel(r"$w/w_{\rm no\ prep.}$, $w=(q_{84}-q_{16})/2$")
    for held, mk in ((False, "o"), (True, "^")):
        axs[0].scatter([], [], marker=mk, color="k", s=6, label=TT["held" if held else "train"])
    axs[0].set_xlim(0.03, 30)   # the category labels sit right of the dotted line (ratio 1)
    ps.legend(axs[0], "lower left")   # massive line: below its rows, left of the line, is empty
    ps.save(fig, os.path.join(HERE, "figs", "learned_power_widths"))
    plt.close(fig)
    # 1b. learned_power_fitted_over_fixed: per category (one row each), each fitted-power target's half-width over the
    # fixed power's; within a row, from top: fitted power training, held out, then gluon-less chains kept training, held out
    fig, ax = ps.figure()
    allq = []
    for i, c in enumerate(CATS):
        for j, (a, held, mk) in enumerate([(a, h, m) for a in ("learned", "learned_kept")
                                           for h, m in ((False, "o"), (True, "^"))]):
            q = [r["hw"][a] / r["hw"]["suprio"] for s, n, r in rows
                 if r["cat"] == c and (s != "train") == held and a in r["hw"]]
            if q:
                allq += q
                ax.scatter(q, len(CATS) - 1 - i + 0.3 - 0.2 * j + rng.uniform(-0.04, 0.04, len(q)), s=6, marker=mk,
                           color=col[a], alpha=0.5)
    for a in ("learned", "learned_kept"):
        ax.scatter([], [], marker="s", color=col[a], s=12,
                   label={"learned": "fitted power", "learned_kept": "fitted power,\ngluon-less chains kept"}[a])
    for held, mk in ((False, "o"), (True, "^")):
        ax.scatter([], [], marker=mk, color="k", s=6, label=TT["held" if held else "train"])
    ax.axvline(1.0, color="0.5", linestyle=":", label=r"$w=w_R$")
    ax.set_xscale("log"); ax.set_xlabel(r"$w/w_R$, $w=(q_{84}-q_{16})/2$")
    ax.set_yticks(range(len(CATS))); ax.set_yticklabels(CATS[::-1])
    ax.set_xlim(min(allq) / 1.5, max(allq) * 1.5)   # the data with padding; the legend sits in the empty rows above
    ax.set_ylim(-0.6, len(CATS) + 0.8)   # room above the several-lines outliers for the legend
    ps.legend(ax, "upper right")
    ps.save(fig, os.path.join(HERE, "figs", "learned_power_fitted_over_fixed"))
    plt.close(fig)
    # 2. per category, the process at the category's median ratio of fitted over fixed power
    for c in CATS:
        # among the category's processes with a Maitre term (a final-state gluon emitter) when there are any, so every
        # target shows
        dip = any("dipole" in r["hw"] for s, n, r in rows if r["cat"] == c)
        rr = sorted([(r["hw"]["learned"] / r["hw"]["suprio"], s, n, r) for s, n, r in rows
                     if r["cat"] == c and ("dipole" in r["hw"] or not dip)],
                    key=lambda t: t[0])
        if not rr:
            continue
        _, s, n, r = rr[len(rr) // 2]
        # the fixed-power R only (Joaquin 2026-12-01: "drop the new R for now, send me the old R")
        v = {k: z[f"{s}|{n}|{k}"].astype(float) for k in NAMES if k not in ("learned", "learned_kept") and f"{s}|{n}|{k}" in z.files}
        v = {k: x - np.median(x) for k, x in v.items()}
        X = [(z[f"{s}|{n}|lymin"].astype(float), r"$\log_{10}y_{\min}$," "\n" r"$y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$"),
             (0.5 * z[f"{s}|{n}|lnshat"].astype(float), r"$\ln\sqrt{\hat s}$," "\n" r"$\sqrt{\hat s}$ in GeV")]
        fig, axs = ps.figure(ncols=1, nrows=3)   # never 3 across
        axs = np.ravel(axs)
        e = np.linspace(min(x.min() for x in v.values()), max(x.max() for x in v.values()), 61)
        for k, x in v.items():
            axs[0].stairs(np.histogram(x, e)[0], e, color=col[k], label=r"$R$ as in eq. 3" if k == "suprio" else LAB[k], **LS.get(k, {}))
        axs[0].set_yscale("log"); axs[0].set_xlabel(r"$T-\mathrm{med}\,T$, $T=\ln(|\mathcal{M}|^2/F)$")
        axs[0].set_ylabel("events")
        for i, (xv, xl) in enumerate(X, 1):
            for k, x in v.items():
                _band(axs[i], xv, x, 12, color=col[k], **LS.get(k, {}))
            a, b = axs[i].get_ylim()
            axs[i].set_ylim(a, b + 0.05 * (b - a))
            axs[i].set_xlabel(xl); axs[i].set_ylabel(r"$\mathrm{med}_{\rm bin}(T-\mathrm{med}\,T)$")
            axs[i].margins(x=0.06)
        ps.process_label(axs[0], label(r["pdgs"]))
        lo, hi = axs[0].get_ylim(); axs[0].set_ylim(lo, hi * 10 ** 1.5)   # decades above the histograms for the five-entry legend
        ps.legend(axs[0], "upper left", fontsize=ps.LEGEND_MIN_PT)   # the histogram has the room; make_room grows its range
        ps.save(fig, os.path.join(HERE, "figs", "learned_power_" + c.replace(" ", "_").replace("-", "_")))
        plt.close(fig)
        print(c, s, n, "ratio fitted/fixed %.3f" % (r["hw"]["learned"] / r["hw"]["suprio"]), r["hw"], "w95", r.get("w95"))
    # summary per category
    for c in CATS:
        for held in (False, True):
            rr = [r for s, n, r in rows if r["cat"] == c and (s != "train") == held]
            if not rr:
                continue
            q = np.array([r["hw"]["learned"] / r["hw"]["suprio"] for r in rr])
            nar = sum(r["ratio_ci"][1] < 1 for r in rr); wid = sum(r["ratio_ci"][0] > 1 for r in rr)
            k = np.array([r["hw"]["learned_kept"] / r["hw"]["suprio"] for r in rr if "learned_kept" in r["hw"]])
            kn = sum(r["ratio_kept_ci"][1] < 1 for r in rr if "ratio_kept_ci" in r)
            kw = sum(r["ratio_kept_ci"][0] > 1 for r in rr if "ratio_kept_ci" in r)
            print(f"    the power alone (fitted, gluon-less chains kept, over fixed): median {np.median(k):.3f} "
                  f"(q10 {np.quantile(k, .1):.3f}, q90 {np.quantile(k, .9):.3f}) n={len(k)}; narrower {kn}, wider {kw}")
            print(f"{c:15s} {'held out' if held else 'training':9s} n={len(rr):4d} median ratio {np.median(q):.3f} "
                  f"(q10 {np.quantile(q, .1):.3f}, q90 {np.quantile(q, .9):.3f}); fitted narrower {nar}, wider {wid}")
            print("    half-width over no preprocessing, median (q10, q90): " + "; ".join(
                f"{k} {np.median(x):.3f} ({np.quantile(x, .1):.2f}, {np.quantile(x, .9):.2f}) n={len(x)}"
                for k in OTHERS for x in [np.array([r["hw"][k] / r["hw"]["plain"] for r in rr if k in r["hw"]])] if len(x)))
            if all("w95" in r for r in rr):
                t = np.array([r["w95"]["learned"] / r["w95"]["suprio"] for r in rr])
                print(f"    fitted over fixed: 95% half-width median {np.median(t):.3f}; std median "
                      f"{np.median([r['std']['learned'] / r['std']['suprio'] for r in rr]):.3f}")

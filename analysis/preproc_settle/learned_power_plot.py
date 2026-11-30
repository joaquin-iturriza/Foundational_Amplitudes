"""Figures of learned_power.py (D662): per process the fitted-power target's half-width against the fixed-power one,
and per category the target distributions of the process at that category's median ratio, in target_hists' layout."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
NAMES = {"plain": "no preprocessing", "emis": "eikonal and couplings\nremoved", "hybrid": "mass dimension removed",
         "dipole": "Maitre", "suprio": "$R$ as in eq. 3,\nfixed power", "learned": "$R$ as in eq. 3,\nfitted power"}
OTHERS = ("emis", "hybrid", "dipole", "suprio", "learned")   # against no preprocessing, in this order in every figure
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
    col = {"plain": ps.C.blue, "emis": ps.C.orange, "hybrid": ps.C.purple, "dipole": ps.C.sky, "suprio": ps.C.green,
           "learned": ps.C.vermillion}
    ccol = dict(zip(CATS, (ps.C.blue, ps.C.orange, ps.C.green, ps.C.purple)))
    rows = [(s, n, r) for s, d in m["rows"].items() for n, r in d.items()]
    # 1. per category (rows) each process's half-width over the one with no preprocessing (left) and fitted over fixed
    # power (right); training processes on the row, held-out ones just under it
    fig, axs = ps.figure(ncols=2)
    rng = np.random.default_rng(0)
    panels = ((axs[0], tuple((k, "plain", col[k], NAMES[k]) for k in OTHERS),
               "half-width over the half-width\nwith no preprocessing"),
              (axs[1], (("learned", "suprio", "k", None),), "half-width with fitted power\nover fixed power"))
    for ax, pairs, xl in panels:
        for i, c in enumerate(CATS):
            for held, mk, dy in ((False, "o", 0.04), (True, "^", -0.04)):
                rr = [r for s, n, r in rows if r["cat"] == c and (s != "train") == held]
                for k, (num, den, cc, lab) in enumerate(pairs):
                    q = [r["hw"][num] / r["hw"][den] for r in rr if num in r["hw"]]   # no Maitre term: no dipole target
                    if q:
                        y = (len(CATS) - 1 - i + dy - 0.17 * (k - (len(pairs) - 1) / 2) + rng.uniform(-0.03, 0.03, len(q))
                             if len(pairs) > 1 else len(CATS) - 1 - i + 3 * dy + rng.uniform(-0.04, 0.04, len(q)))
                        ax.scatter(q, y, s=6, marker=mk, color=cc, alpha=0.5,
                                   label=lab if (i, held) == (0, False) and lab else None)
        ax.axvline(1.0, color="0.5", linestyle=":", label="equal width" if ax is axs[1] else NAMES["plain"])
        ax.set_xscale("log"); ax.set_xlabel(xl)
        ax.set_yticks(range(len(CATS))); ax.set_yticklabels(CATS[::-1])
        ax.set_ylim(-0.6, len(CATS) - 0.4 + (3.2 if len(pairs) > 1 else 1.2))   # room above the top row for the legend
    for held, mk in ((False, "o"), (True, "^")):
        axs[1].scatter([], [], marker=mk, color="k", s=6, label="held-out processes" if held else "training processes")
    ps.legend(axs[0], "upper left"); ps.legend(axs[1], "upper left")
    ps.save(fig, os.path.join(HERE, "figs", "learned_power_widths"))
    plt.close(fig)
    # 2. per category, the process at the category's median ratio
    for c in CATS:
        rr = sorted([(r["hw"]["learned"] / r["hw"]["suprio"], s, n, r) for s, n, r in rows if r["cat"] == c],
                    key=lambda t: t[0])
        if not rr:
            continue
        _, s, n, r = rr[len(rr) // 2]
        v = {k: z[f"{s}|{n}|{k}"].astype(float) for k in NAMES if f"{s}|{n}|{k}" in z.files}
        v = {k: x - np.median(x) for k, x in v.items()}
        X = [(z[f"{s}|{n}|lymin"].astype(float), r"$\log_{10}y_{\min}$," "\n" r"$y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$"),
             (0.5 * z[f"{s}|{n}|lnshat"].astype(float), r"$\ln\sqrt{\hat s}$," "\n" r"$\sqrt{\hat s}$ in GeV")]
        fig, axs = ps.figure(ncols=1, nrows=3)   # never 3 across
        axs = np.ravel(axs)
        e = np.linspace(min(x.min() for x in v.values()), max(x.max() for x in v.values()), 61)
        for k, x in v.items():
            axs[0].stairs(np.histogram(x, e)[0], e, color=col[k], **LS.get(k, {}))
        axs[0].set_yscale("log"); axs[0].set_xlabel("target, shifted so its\noverall median is 0")
        axs[0].set_ylabel("events")
        for i, (xv, xl) in enumerate(X, 1):
            for k, x in v.items():
                _band(axs[i], xv, x, 12, color=col[k], **LS.get(k, {}), **({"label": NAMES[k]} if i == 2 else {}))
            a, b = axs[i].get_ylim()
            axs[i].set_ylim(a, b + (3.4 if i == 2 else 0.05) * (b - a))   # six legend entries above the curves
            axs[i].set_xlabel(xl); axs[i].set_ylabel("median per bin of the shifted target")
            axs[i].margins(x=0.06)
        ps.process_label(axs[0], label(r["pdgs"]))
        ps.legend(axs[2], "upper right")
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
            print(f"{c:15s} {'held out' if held else 'training':9s} n={len(rr):4d} median ratio {np.median(q):.3f} "
                  f"(q10 {np.quantile(q, .1):.3f}, q90 {np.quantile(q, .9):.3f}); fitted narrower {nar}, wider {wid}")
            print("    half-width over no preprocessing, median (q10, q90): " + "; ".join(
                f"{k} {np.median(x):.3f} ({np.quantile(x, .1):.2f}, {np.quantile(x, .9):.2f}) n={len(x)}"
                for k in OTHERS for x in [np.array([r["hw"][k] / r["hw"]["plain"] for r in rr if k in r["hw"]])] if len(x)))
            if all("w95" in r for r in rr):
                t = np.array([r["w95"]["learned"] / r["w95"]["suprio"] for r in rr])
                print(f"    fitted over fixed: 95% half-width median {np.median(t):.3f}; std median "
                      f"{np.median([r['std']['learned'] / r['std']['suprio'] for r in rr]):.3f}")

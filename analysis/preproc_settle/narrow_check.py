"""Is a narrower target easier to learn? (Joaquin 2026-11-30: "Is the assumption that the narrower the distribution
the easier it should learn?"), from existing data only.

Per test dataset and target: x = the target's half-width, (q84 - q16)/2 of the target minus its median on the
dataset's test events (data/target_hists_summary.json, target_hists.py); y = the median |ln(|M|^2_pred/|M|^2_true)|
of the network trained from scratch on that target, in its training distribution:
    e+e- -> u u~ g, u u~ g g   KIT 1e5 bulk core (data/read.json, 'training region')
    q q~ -> Z + 1..3 g         the joint n<=3 parent of each target, per n, raw (data/zng_joint_benchmark.json)
    q q~ -> Z + 4 g            from scratch at D_train 1e4 (read.json, 'legs, from scratch (control)')
    e+e- -> t t~ one loop      from scratch at D_train 1e4 (read.json, 'loops, from scratch (control)')
Target -> arm: plain ln|M|^2 -> A0, emission scales -> A1, Suprio's target -> A2, dipole factor (ln|M|^2 minus the
dipole sum, what the asymptotic-factor network leaves to learn) -> A3, one loop over Born -> A5c. Within a dataset
the Spearman rank correlation of x and y says whether narrower went with easier there.
    python analysis/preproc_settle/narrow_check.py   # -> data/narrow_check.json, figs/narrow_check
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
ARM = {"plain": "A0", "emis": "A1", "suprio": "A2", "dipole": "A3", "vob": "A5c"}
NAME = {"plain": "no preprocessing", "emis": "eikonal and couplings removed", "suprio": "$R$ as in eq. 3",
        "dipole": "Maitre", "vob": "one loop over Born, $V/B$"}
DSN = {"ee_uug": r"$e^+e^-\to u\bar ug$", "ee_uugg": r"$e^+e^-\to u\bar ugg$", "zg": r"$q\bar q\to Zg$",
       "zgg": r"$q\bar q\to Zgg$", "zggg": r"$q\bar q\to Zggg$", "zgggg": r"$q\bar q\to Zgggg$",
       "ee_tt_loop": r"$e^+e^-\to t\bar t$, one loop"}


def J(f):
    return json.load(open(os.path.join(HERE, "data", f)))


def reads():
    """{dataset: {arm: median |ln ratio|}}"""
    out = {}
    for r in J("read.json")["reads"]:
        if r["read"] == "Z+4g D_ft 10000" and r["axis"] == "legs, from scratch (control)":
            out["zgggg"] = r["arms"]
        if r["read"] == "t tbar one-loop bulk core D_ft 10000" and r["axis"] == "loops, from scratch (control)":
            out["ee_tt_loop"] = r["arms"]
        if r["read"].endswith("bulk core") and r["axis"] == "training region":
            out[r["read"].split("_me2")[0]] = r["arms"]
    out = {k: {a: v[0] for a, v in arms.items()} for k, arms in out.items()}
    z = J("zng_joint_benchmark.json")["runs"]
    for n, k in ((1, "zg"), (2, "zgg"), (3, "zggg")):
        out[k] = {a: z[f"joint pre_zng3_{a}_n1000000|{n}"]["median_abs_ln"] for a in ARM.values()
                  if f"joint pre_zng3_{a}_n1000000|{n}" in z}
    return out


def _ticks(ax):
    """Readable log ticks on axes spanning less than a decade or two: 1, 2, 3, 5 per decade, no minor labels."""
    import matplotlib.ticker as mt
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(mt.LogLocator(subs=(1.0, 2.0, 5.0)))
        a.set_major_formatter(mt.FormatStrFormatter("%g"))
        a.set_minor_formatter(mt.NullFormatter())


def main():
    from scipy.stats import spearmanr
    hw = J("target_hists_summary.json")
    rd = reads()
    pts = {}
    for k in DSN:
        pts[k] = {t: (hw[k][t]["half_width_16_84"], rd[k][a]) for t, a in ARM.items()
                  if t in hw[k] and a in rd.get(k, {})}
    rho = {k: float(spearmanr(*zip(*p.values()))[0]) for k, p in pts.items() if len(p) >= 3}
    json.dump({"points": pts, "spearman": rho}, open(os.path.join(HERE, "data", "narrow_check.json"), "w"), indent=1)
    print("NARROW " + json.dumps({"points": pts, "spearman": rho}))
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style as ps
    MK = ["o", "s", "D", "^", "v", "P", "X"]
    pm = dict(zip(DSN, MK))   # marker = process, colour = target
    cl = {"plain": ps.C.blue, "emis": ps.C.orange, "suprio": ps.C.green, "dipole": ps.C.sky, "vob": ps.C.yellow}   # the colours of target_hists.col
    fig, axs = ps.figure(2, 4)
    axs = np.ravel(axs)
    for i, (k, p) in enumerate(pts.items()):
        ax = axs[i]
        for t, (x, y) in p.items():
            ax.plot(x, y, ls="none", marker=pm[k], ms=5, color=cl[t])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$w=(q_{84}-q_{16})/2$")
        ax.set_ylabel(r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ps.process_label(ax, DSN[k], loc="lower right")
        _ticks(ax)
        ps.make_room(ax)
    # last panel: every dataset relative to its plain target (the ratio beside the absolute panels)
    ax = axs[len(pts)]
    for k, p in pts.items():
        x0, y0 = p["plain"]
        for t, (x, y) in p.items():
            if t != "plain":
                ax.plot(x / x0, y / y0, ls="none", marker=pm[k], ms=5, color=cl[t])
    ax.axhline(1, color=ps.C.grey, lw=0.6); ax.axvline(1, color=ps.C.grey, lw=0.6)
    for k in pts:
        ax.plot(1, 1, ls="none", marker=pm[k], ms=5, color=cl["plain"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$w/w_{\rm no\ prep.}$, $w=(q_{84}-q_{16})/2$")
    ax.set_ylabel(r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|\,/\,(\ldots)_{\rm no\ prep.}$")
    ps.process_label(ax, "all seven", loc="lower right")
    h = [Line2D([], [], color=cl[t], ls="none", marker="o", label=NAME[t]) for t in cl]
    h2 = [Line2D([], [], color="0.3", ls="none", marker=pm[k], label=DSN[k]) for k in pts]
    _ticks(ax)
    ps.legend(axs[0], "upper left", handles=h)   # colour legend in the first panel, marker legend in the empty top of the last absolute panel
    ps.legend(axs[len(pts) - 1], "upper left", handles=h2)
    ps.make_room(axs[0]); ps.make_room(axs[len(pts) - 1]); ps.make_room(ax)
    for a_ in axs[:len(pts) + 1]:   # pad every limit in log space so no marker touches an edge
        for lim, setl in ((a_.get_xlim(), a_.set_xlim), (a_.get_ylim(), a_.set_ylim)):
            lo, hi = np.log10(lim); p = 0.07 * (hi - lo)
            setl(10 ** (lo - p), 10 ** (hi + p))
    ps.save(fig, os.path.join(HERE, "figs", "narrow_check"))
    plt.close(fig)


def all_panel():
    """narrow_check_all: the last panel of narrow_check alone, both legends outside the axes (Joaquin 2026-11-30)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style as ps
    pts = json.load(open(os.path.join(HERE, "data", "narrow_check.json")))["points"]
    cl = {"plain": ps.C.blue, "emis": ps.C.orange, "suprio": ps.C.green, "dipole": ps.C.sky, "vob": ps.C.yellow}
    pm = dict(zip(DSN, ["o", "s", "D", "^", "v", "P", "X"]))
    fig, ax = ps.figure(1, 1)
    for k, p in pts.items():
        x0, y0 = p["plain"]
        for t, (x, y) in p.items():
            ax.plot(x / x0, y / y0, ls="none", marker=pm[k], ms=5, color=cl[t])
    ax.axhline(1, color=ps.C.grey, lw=0.6); ax.axvline(1, color=ps.C.grey, lw=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$w/w_{\rm no\ prep.}$, $w=(q_{84}-q_{16})/2$")
    ax.set_ylabel(r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|\,/\,(\ldots)_{\rm no\ prep.}$")
    _ticks(ax)
    for lim, setl in ((ax.get_xlim(), ax.set_xlim), (ax.get_ylim(), ax.set_ylim)):
        lo, hi = np.log10(lim); p = 0.07 * (hi - lo)
        setl(10 ** (lo - p), 10 ** (hi + p))
    h = [Line2D([], [], color=cl[t], ls="none", marker="o", label=NAME[t].replace(" removed", "\nremoved")) for t in cl]
    h2 = [Line2D([], [], color="0.3", ls="none", marker=pm[k], label=DSN[k]) for k in pts]
    l1 = ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=6.5, borderaxespad=0)
    ax.add_artist(l1)
    ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(1.03, 0.6), fontsize=6.5, borderaxespad=0)
    ps.save(fig, os.path.join(HERE, "figs", "narrow_check_all"))
    plt.close(fig)


if __name__ == "__main__":
    main()
    all_panel()

"""Figures of loop_k_check.py (data/loop_k_check.json): per one-loop class, the half-width (q84 - q16)/2 of each target.
    loop_k     ln(V/B) against ln(V/(B K)): what a tree network on R leaves to learn on V/R, without and with K
    loop_stack ln(V/B) against ln(V/R) and ln(V/(B R)): R stacked on V/B
    python analysis/preproc_settle/loop_k_fig.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import plot_style as ps  # noqa: E402

d = json.load(open(os.path.join(HERE, "data", "loop_k_check.json")))
cl = {k: v for k, v in d.items() if isinstance(v, dict) and not k.startswith("_") and v["V/B"] > 1e-3}
HW = r"$(q_{84}-q_{16})/2$ of "


def scatter(base, ys, ylab, loc, lo):
    fig, ax = ps.figure(1)
    ax.set_xscale("log"); ax.set_yscale("log")
    hi = 5.0
    ax.plot([lo, hi], [lo, hi], color="0.5", linestyle=":", label="$y=x$")
    for key, lab, c in ys:
        cat = [k for k in cl if k != "ee_tt_loop"]
        ax.plot([cl[k]["V/B"] for k in cat], [cl[k][key] for k in cat], "o", color=c, label=(lab + ", " if len(ys) > 1 else "") + "catalogue")
        ax.plot([cl["ee_tt_loop"]["V/B"]], [cl["ee_tt_loop"][key]], "*", color=c, label=(lab + ", " if len(ys) > 1 else "") + r"$e^+e^-\to t\bar t$")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax._ps_equal_limits = True
    ax.set_xlabel(HW + r"$\ln|V/B|$"); ax.set_ylabel(ylab)
    ps.legend(ax, loc)
    ps.save(fig, os.path.join(HERE, "figs", base))


scatter("loop_k", [("V/(BK)", r"$\ln|V/(BK)|$", ps.C.vermillion)], HW + r"$\ln|V/(BK)|$", "upper left", 1e-3)
scatter("loop_stack", [("V/R", r"$\ln|V/R|$", ps.C.blue), ("V/(BR)", r"$\ln|V/(BR)|$", ps.C.vermillion)],
        HW + "the target", "lower right", 1e-2)

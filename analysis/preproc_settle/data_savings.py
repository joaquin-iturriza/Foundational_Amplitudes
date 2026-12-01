"""preproc_settle data savings (revision 11a): per target, the KIT bulk-core median |ln(|M|^2_pred/|M|^2_true)| against
the training size 1e4, 1e5, 1e6, every rung scored on bulk_test's first 1e5 events (kit_zoom collect --bulk-first 100000),
and the training size at which each target reaches plain ln|M|^2's 1e5 value (log-log interpolation along the ladder).
Check first: the 1e4 and 1e5 cells read on bulk_test's first and last 1e5 agree within the KIT bulk-core seed spread 1.23.
    python analysis/preproc_settle/data_savings.py   -> data/data_savings.json, figs/data_savings.png
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import plot_style as ps  # noqa: E402
from verdict_figs import ARMS  # noqa: E402

D = os.path.join(HERE, "data")
ARMS_RUN = ["A0", "A1", "A2", "A3", "A4"]   # the 1e6 rung's arms (Laplace L1/L3 dropped, D656)
NS = [10000, 100000, 1000000]
BAR = 1.23   # KIT bulk-core seed spread (kit_zoom_spread.json)
PROC = {"ee_uug_me2": r"$e^+e^-\to u\bar ug$", "ee_uugg_me2": r"$e^+e^-\to u\bar ugg$"}
STY = {"A0": (ps.C.blue, "o"), "A1": (ps.C.orange, "s"), "A2": (ps.C.green, "D"), "A3": (ps.C.sky, "^"),
       "A4": (ps.C.vermillion, "v")}   # target_hists' colours, one per target in every preprocessing figure


def core(d, p, key):
    r = d[p]["core"]["arms"].get(key)
    return r[0]["lnmed"] if r else None


def reach(ns, ys, target):
    """the training size where the piecewise log-log line through (ns, ys) first falls to target; None if never"""
    if ys[0] is not None and ys[0] <= target:
        return ns[0]
    for (n0, y0), (n1, y1) in zip(zip(ns, ys), zip(ns[1:], ys[1:])):
        if None in (y0, y1):
            continue
        if y1 <= target < y0:
            f = math.log(y0 / target) / math.log(y0 / y1)
            return float(math.exp(math.log(n0) + f * math.log(n1 / n0)))
    return None


def main():
    first = json.load(open(os.path.join(D, "kit_parents_zoom_cc_first1e5.json")))
    last = json.load(open(os.path.join(D, "kit_parents_zoom_cc_last1e5.json")))
    top = json.load(open(os.path.join(D, "kit_ladder1e6_zoom_cc_first1e5.json")))
    out = {"bar": BAR, "processes": {}}
    fig, axs = ps.figure(2, 1)
    for ax, p in zip(axs, PROC):
        assert first[p]["cuts"] == top[p]["cuts"], "core cut differs between the two collects"
        check = {}
        for a in ARMS_RUN:
            for n in NS[:2]:
                f, l = core(first, p, f"{a} n{n}"), core(last, p, f"{a} n{n}")
                if f and l:
                    check[f"{a} n{n}"] = {"first": f, "last": l, "ratio": max(f, l) / min(f, l), "within": max(f, l) / min(f, l) <= BAR}
        lad = {a: [core(first, p, f"{a} n{n}") for n in NS[:2]] + [core(top, p, f"{a} n{NS[2]}")] for a in ARMS_RUN}
        ref = lad["A0"][1]
        fails = any(not c["within"] for c in check.values())
        out["processes"][p] = {"check": check, "fails_check": fails, "ladder": lad, "A0_1e5": ref,
                               "reach_A0_1e5": {a: reach(NS, y, ref) for a, y in lad.items()}}
        for a, y in lad.items():
            c, m = STY[a]
            pts = [(n, v) for n, v in zip(NS, y) if v is not None]
            ax.plot(*zip(*pts), color=c, marker=m, label=ARMS[a], **({"mfc": "none"} if fails else {}))
        if fails:
            ax.plot([], [], color="0.3", marker="o", mfc="none", ls="", label="scores on two halves of\nthe test events disagree")
        ax.axhline(ref, color="0.5", ls=":", label=r"no preprocessing at $D_{\rm train}=10^5$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$")
        ax.set_ylabel(r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ps.process_label(ax, PROC[p], loc="upper right")
    lo = min(min(l.get_ydata()) for l in axs[0].lines)
    axs[0].set_ylim(lo / 60, None)   # under two decades of room under the lowest point for the legend, clear of curves and line
    ps.legend(axs[0], loc="lower left", fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(HERE, "figs", "data_savings"))
    json.dump(out, open(os.path.join(D, "data_savings.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    assert abs(reach([1, 10, 100], [4.0, 2.0, 1.0], 2.0) - 10) < 1e-9 and abs(reach([1, 10, 100], [4.0, 2.0, 1.0], 1.414) - 31.7) < 0.5
    main()

"""One figure per axis of the preprocessing test (training region and phase space from scratch, phase space fine-tuned,
more legs, higher loops): each read's median |ln(|M|^2_pred/|M|^2_true)| per target, from data/read.json (read.py).
An open marker is a run that fails the validation-curve test (listed apart, its wins not counted).
    python analysis/preproc_settle/verdict_figs.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import plot_style as ps  # noqa: E402

ARMS = {"A0": "plain $\\ln|\\mathcal{M}|^2$", "A1": "emission scales (adopted)", "A2": "Suprio's target",
        "A3": "dipole factor", "A4": "dipole factor + emission scales", "A5a": "emission scales + constants",
        "A5b": "emission scales + Breit-Wigner", "A5c": "one loop over Born", "A6": "every known factor removed",
        "L1": "emission scales, Laplace loss", "L3": "dipole factor, Laplace loss",
        "A7": "dipole factor + $\\hat s$ units"}
C = ps.C
_UNUSED = {"A0": (C.grey, "o"), "A1": (C.blue, "s"), "A2": (C.green, "D"), "A3": (C.vermillion, "^"),
         "A4": (C.orange, "v"), "A5a": (C.sky, "<"), "A5b": (C.purple, ">"), "A5c": (C.purple, "P"),
         "A6": ("#000000", "X"), "L1": (C.blue, "*"), "L3": (C.vermillion, "*")}
PROC = {"ee_uug_me2": r"$u\bar ug$", "ee_uugg_me2": r"$u\bar ugg$"}
STRATUM = {"coll_y": "collinear", "coll_gg_y": "$gg$ collinear", "coll_qg_y": "$qg$ collinear", "soft_x": "soft"}


ORDER = ["A0", "A1", "A5a", "A5b", "L1", "A2", "A3", "L3", "A4", "A6", "A7", "A5c"]   # one row order for every figure
# design: arms identical to another in a setting do not run there (KIT and t tbar: A5a, A5b = A1, A6 = A4; Z+ng: A5b = A1)
SAME = {"kit": {"A5a": "A1", "A5b": "A1", "A6": "A4", "A7": "A3"}, "tt": {"A5a": "A1", "A5b": "A1", "A6": "A4", "A7": "A3"},
        "zng": {"A5b": "A1"}}   # A7 = A3 where F is constant (KIT, t tbar: launch.py)
WHY = {"A2": "Suprio's antenna refuses tops, colourless and four-quark processes (no t tbar, no catalogue)",
       "A5c": "one loop over Born applies only to one-loop targets"}


def setting(read):
    return "kit" if read.startswith("ee_uug") else "tt" if read.startswith("t tbar") else "zng" if "Z+4g" in read else None


def row_name(axis, read):
    p, _, rest = read.partition(" ")
    if p in PROC:
        return PROC[p] + (" bulk core" if "bulk core" in rest else " deepest " + STRATUM[rest.split()[-1]])
    d = "$10^3$" if "D_ft 1000 " in read + " " else "$10^4$"
    tag = "zero-shot" if "zero-shot" in axis else "fine-tuned" if "fine-tuned" in axis else "from scratch"
    if read.startswith("t tbar"):
        return r"%s, $D_{\rm train}=$%s" % (tag, d)
    if "H5" in read:
        return "zero-shot" if tag == "zero-shot" else r"%s, $D_{\rm train}=$%s" % (tag, d)
    if "H2p5" in read:
        return r"catalogue $2\to5$"
    if "H2" in read:
        return r"catalogue $2\to4$"
    if "zero-shot" in read:
        return r"$Z+4g$, " + ("shape only" if "affine" in read else "raw")
    return r"%s, $D_{\rm train}=$%s" % (tag, d)


# one figure per question: (name, the reads it shows as axis|substring-of-read filters, process label or None)
FIGS = [("verdict_kit_scratch", ["training region", "phase space, from scratch"], None),
        ("verdict_kit_finetuned", ["phase space, fine-tuned (bulk core)", "phase space, fine-tuned"], None),
        ("verdict_legs_zeroshot", ["legs, zero-shot"], None),
        ("verdict_legs_zng", ["legs, fine-tuned", "legs, from scratch (control)"], r"$q\bar q\to Z+4g$"),
        ("verdict_loops_tt", ["loops, fine-tuned|t tbar", "loops, from scratch (control)|t tbar"],
         r"$e^+e^-\to t\bar t$"),
        ("verdict_loops_catalogue", ["loops, zero-shot", "loops, fine-tuned|H5", "loops, from scratch (control)|H5"],
         None)]


REPORT = {}


def main():
    import math
    reads = json.load(open(os.path.join(HERE, "data", "read.json")))["reads"]
    out = os.path.join(HERE, "figs")
    os.makedirs(out, exist_ok=True)
    ps.PLOT_W_IN, ps.PLOT_H_IN = 4.2, 4.6   # tall plot box: the legend sits in the empty rows above the data
    for name, axes, lab in FIGS:
        fig, ax = ps.figure()
        rows = [r for a in axes for r in reads if r["axis"] == a.split("|")[0] and a.partition("|")[2] in r["read"]]
        val = lambda r, a: (r["arms"].get(a) or [None])[0]   # noqa: E731
        arms = ORDER
        report = {"copied": {}, "empty": {}}
        arm_of = lambda r, a: (r["arms"].get(a) or SAME.get(setting(r["read"]), {}).get(a) and r["arms"].get(SAME[setting(r["read"])][a]))   # noqa: E731
        for i, r in enumerate(rows):
            col, m = ps.CYCLE[i % len(ps.CYCLE)], "osD^v<>"[i % 7]
            first = True
            for a in arms:
                v, ok = arm_of(r, a) or [None, None]
                if v is not None and not r["arms"].get(a):
                    report["copied"].setdefault(a, set()).add((SAME[setting(r["read"])][a], row_name(r["axis"], r["read"])))
                if v is not None:
                    ax.plot([v], [len(arms) - 1 - arms.index(a)], m, color=col, mfc=col if ok is not False else "none")
                    if first:   # legend handle always filled
                        ax.plot([], [], m, color=col, label=row_name(r["axis"], r["read"]))
                    first = False
        for a in arms:
            if not any((arm_of(r, a) or [None])[0] for r in rows):
                report["empty"][a] = "Suprio's target was not run on the fine-tuned KIT reads (it applies there)" if a == "A2" and any(setting(r["read"]) == "kit" for r in rows) else WHY.get(a, "not run in this setting")
        REPORT[name] = report
        if any((arm_of(r, a) or [None, None])[1] is False for r in rows for a in arms):
            ax.plot([], [], "o", color=ps.C.grey, mfc="none", label="open: fails curve test")
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([ARMS[a] for a in arms][::-1])
        ax.set_xscale("log")
        ax.set_xlabel(r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        if lab:
            ps.process_label(ax, lab, loc="upper right")
        nl = len(ax.get_legend_handles_labels()[1])
        ax.set_ylim(-0.6, len(arms) - 0.4 + len(arms) * (0.042 * nl + 0.01) / (1 - 0.042 * nl - 0.01))   # empty rows above the data hold the legend, clear of every marker
        ps.legend(ax, loc="upper left" if lab else "upper right")
        ps.save(fig, os.path.join(out, name))
    with open(os.path.join(out, "verdict_rows.txt"), "w") as f:
        f.write("Every figure has the same %d rows, top to bottom: %s\n" % (len(ORDER), ", ".join(ARMS[a] for a in ORDER)))
        for n, rep in REPORT.items():
            f.write("\n%s\n" % n)
            for a, why in rep["empty"].items():
                f.write("  empty: %s: %s\n" % (ARMS[a], why))
            for a, c in rep["copied"].items():
                f.write("  copy: %s = %s (same numbers) for: %s\n" % (ARMS[a], ARMS[next(iter(c))[0]], "; ".join(sorted(x[1] for x in c))))


if __name__ == "__main__":
    main()

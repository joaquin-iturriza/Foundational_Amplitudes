"""The verdict figures of the preprocessing test (training region and phase space from scratch, phase space fine-tuned,
more legs, higher loops), one panel per read: each read's median |ln(|M|^2_pred/|M|^2_true)| per target, from data/read.json (read.py).
An open marker is a run that fails the validation-curve test (listed apart, its wins not counted).
    python analysis/preproc_settle/verdict_figs.py
"""
import json, math, os, sys

from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import plot_style as ps  # noqa: E402

ARMS = {"A0": "no preprocessing", "A1": "eikonal and couplings removed", "A2": "$R$ as in eq. 3", "A3": "Maitre",
        "A4": "Maitre and eikonal", "A5a": "eikonal and symmetry factors removed", "A5b": "eikonal and propagators removed", "A5c": "$V/B$",
        "A6": "Maitre, eikonal, propagators removed", "A7": "Maitre and mass dimension removed"}   # colourless_read.NAME, one name per arm in every figure
PROC = {"ee_uug_me2": r"$u\bar ug$", "ee_uugg_me2": r"$u\bar ugg$"}
STRATUM = {"coll_y": "collinear", "coll_gg_y": "$gg$ collinear", "coll_qg_y": "$qg$ collinear", "soft_x": "soft"}


ORDER = ["A0", "A1", "A5a", "A5b", "A2", "A3", "A4", "A6", "A7", "A5c"]   # one row order for every figure; Laplace arms out (D656)
# design: arms identical to another in a setting do not run there (KIT and t tbar: A5a, A5b = A1, A6 = A4; Z+ng: A5b = A1)
SAME = {"kit": {"A5a": "A1", "A5b": "A1", "A6": "A4", "A7": "A3"}, "tt": {"A5a": "A1", "A5b": "A1", "A6": "A4", "A7": "A3"},
        "zng": {"A5b": "A1"}}   # A7 = A3 where F is constant (KIT, t tbar: launch.py)
WHY = {"A2": "Suprio's target not yet run in this setting (t tbar and its one loop: preproc_settle step 8)",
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


# one figure per question, one panel per read: (name, the reads as axis|substring-of-read filters); a grid holds 1 to 4 panels, never a hole, so KIT goes one figure per process and H5 zero-shot alone
U, UU = "|ee_uug_me2", "|ee_uugg_me2"
FIGS = [("verdict_kit_scratch_uug", ["training region" + U, "phase space, from scratch" + U]),
        ("verdict_kit_scratch_uugg", ["training region" + UU, "phase space, from scratch" + UU]),
        ("verdict_kit_finetuned_uug", ["phase space, fine-tuned (bulk core)" + U, "phase space, fine-tuned" + U]),
        ("verdict_kit_finetuned_uugg", ["phase space, fine-tuned (bulk core)" + UU, "phase space, fine-tuned" + UU]),
        ("verdict_legs_zeroshot", ["legs, zero-shot"]),
        ("verdict_legs_zng", ["legs, fine-tuned", "legs, from scratch (control)"]),
        ("verdict_loops_tt", ["loops, fine-tuned|t tbar", "loops, from scratch (control)|t tbar"]),
        ("verdict_loops_catalogue", ["loops, fine-tuned|H5", "loops, from scratch (control)|H5"]),
        ("verdict_loops_zeroshot", ["loops, zero-shot"])]
GRID = {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (1, 4)}   # panels -> (ncols, nrows)


def proc_label(read):
    p = read.split()[0]
    return (r"$e^+e^-\to " + PROC[p][1:] if p in PROC else r"$q\bar q\to Z+4g$" if read.startswith("Z+4g")
            else r"$e^+e^-\to t\bar t$" if read.startswith("t tbar") else None)   # catalogue reads span many processes


REPORT = {}


def main():
    reads = json.load(open(os.path.join(HERE, "data", "read.json")))["reads"]
    out = os.path.join(HERE, "figs")
    os.makedirs(out, exist_ok=True)
    arms = ORDER
    for name, axes in FIGS:
        rows = [r for a in axes for r in reads if r["axis"] == a.split("|")[0] and a.partition("|")[2] in r["read"]]
        assert rows and len(rows) in GRID, (name, len(rows))
        nc, nr = GRID[len(rows)]
        fig, axs = ps.figure(nc, nr)
        axs = list(getattr(axs, "flat", [axs]))
        report = {"copied": {}, "empty": {}, "panels": []}
        arm_of = lambda r, a: (r["arms"].get(a) or SAME.get(setting(r["read"]), {}).get(a) and r["arms"].get(SAME[setting(r["read"])][a]))   # noqa: E731
        any_open = False
        for ax, r in zip(axs, rows):
            report["panels"].append(row_name(r["axis"], r["read"]))
            for a in arms:
                v, ok = arm_of(r, a) or [None, None]
                if v is None:
                    continue
                if not r["arms"].get(a):
                    report["copied"].setdefault(a, set()).add((SAME[setting(r["read"])][a], row_name(r["axis"], r["read"])))
                any_open |= ok is False
                ax.plot([v], [len(arms) - 1 - arms.index(a)], "o", color=ps.C.blue, mfc=ps.C.blue if ok is not False else "none")
            ax.set_yticks(range(len(arms)))
            ax.set_yticklabels([ARMS[a] for a in arms][::-1])
            ax.set_ylim(-1.6, len(arms) + 0.9)   # an empty row on top holds the process label, one at the bottom the one-line legend
            ax.set_xscale("log")
            xs = [p.get_xdata()[0] for p in ax.lines]
            ax.set_xlim(10 ** math.floor(math.log10(0.8 * min(xs))), 10 ** math.ceil(math.log10(1.25 * max(xs))))   # whole decades: two labelled ticks at least
            ax.xaxis.set_minor_formatter(NullFormatter())   # minor labels on a short log range run into each other
            ax.set_xlabel(r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
            if proc_label(r["read"]):
                # a t tbar panel names its setting too: the four panels differ only by it
                # (the setting alone: with the process too the label runs into the left frame; the caption names the process)
                lab = row_name(r["axis"], r["read"]).replace("=$$", "=") if r["read"].startswith("t tbar") else proc_label(r["read"])
                ps.process_label(ax, lab, loc="upper right")
        for a in arms:
            if not any((arm_of(r, a) or [None])[0] for r in rows):
                report["empty"][a] = "Suprio's target was not run on the fine-tuned KIT reads (it applies there)" if a == "A2" and any(setting(r["read"]) == "kit" for r in rows) else WHY.get(a, "not run in this setting")
        REPORT[name] = report
        if any_open:   # the one legend entry, in the first panel: an open marker is a run failing the curve test
            axs[0].plot([], [], "o", color=ps.C.blue, label="validation curve passes")
            axs[0].plot([], [], "o", color=ps.C.blue, mfc="none", label="validation loss rises")
            ps.legend(axs[0], loc="lower left", ncol=2)   # the process label holds the top right
        ps.save(fig, os.path.join(out, name))
    with open(os.path.join(out, "verdict_rows.txt"), "w") as f:
        f.write("Every figure has the same %d rows, top to bottom: %s\n" % (len(ORDER), ", ".join(ARMS[a] for a in ORDER)))
        for n, rep in REPORT.items():
            f.write("\n%s\n  panels, left to right then top to bottom: %s\n" % (n, "; ".join(rep["panels"])))
            for a, why in rep["empty"].items():
                f.write("  empty: %s: %s\n" % (ARMS[a], why))
            for a, c in rep["copied"].items():
                f.write("  copy: %s = %s (same numbers) for: %s\n" % (ARMS[a], ARMS[next(iter(c))[0]], "; ".join(sorted(x[1] for x in c))))


if __name__ == "__main__":
    main()

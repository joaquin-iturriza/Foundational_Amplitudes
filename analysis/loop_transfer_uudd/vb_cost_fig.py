"""loop_transfer_uudd step 1 figure: the one-loop coefficient c of each pool, V = c (a/2pi) B with a = alpha_s for a QCD
loop and alpha for an electroweak one (the coupling factor the pools store stripped, at fixed couplings: no running), the
mass-scheme shift the old generator added taken out (it is nonzero only on u u~ -> Z Z), and MadLoop's cost per point.
Reads data/vb_cost.json (vb_cost.py). Per train pool (e+e- -> Z Z: the 500-event probe): the distribution of ln|c|
about its median; the median ln|c| in ten log bins of sqrt(s); seconds per MadLoop point on the train read (e+e- -> Z Z:
its 500-row read). The QCD and EW c are coefficients of different couplings: compare their shapes, not their levels.

    python3 analysis/loop_transfer_uudd/vb_cost_fig.py   -> figs/vb_cost.{png,pdf}
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import plot_style as ps  # noqa: E402

# (key, legend, colour): target first, then the cheap pools; the QCD virtuals solid, the electroweak ones dashed
POOLS = [("uubar_ddbar_nlo_25-1000GeV_train", r"$u\bar u\to d\bar d$, QCD loop", "k", "-"),
         ("ee_dd_nlo_25-1000GeV_train", r"$e^+e^-\to d\bar d$, QCD loop", ps.C.blue, "-"),
         ("ee_dd_ew_nlo_500-1000GeV_train", r"$e^+e^-\to d\bar d$, EW loop", ps.C.blue, "--"),
         ("uubar_ZZ_nlo_192-1000GeV_train", r"$u\bar u\to ZZ$, QCD loop", ps.C.vermillion, "-"),
         ("ee_ZZ_ew_nlo_probe", r"$e^+e^-\to ZZ$, EW loop", ps.C.vermillion, "--")]
COST = {"uubar_ddbar_nlo_25-1000GeV_train": "uubar_ddbar_nlo_25-1000GeV_train_amplitudes.npy",
        "ee_dd_nlo_25-1000GeV_train": "ee_dd_nlo_25-1000GeV_train_amplitudes.npy",
        "ee_dd_ew_nlo_500-1000GeV_train": "ee_dd_ew_nlo_500-1000GeV_train_amplitudes.npy",
        "uubar_ZZ_nlo_192-1000GeV_train": "uubar_ZZ_nlo_192-1000GeV_train_amplitudes.npy",
        "ee_ZZ_ew_nlo_probe": "ee_ZZ_ew_nlo_probe.npy"}


def main():
    d = json.load(open(os.path.join(HERE, "data", "vb_cost.json")))
    edges = np.array(d["edges"]); mid = 0.5 * (edges[1:] + edges[:-1])
    fig, axs = ps.figure(2, 2)
    a, b, c, cell = axs[0][0], axs[0][1], axs[1][0], axs[1][1]
    for i, (k, lab, col, ls) in enumerate(POOLS):
        s = d["shape"][k]
        h = np.array(s["hist"], float)
        a.step(mid, h / h.sum(), where="mid", color=col, ls=ls, label=lab)
        be = np.array(s["sqrts_edges"]); bm = np.sqrt(be[1:] * be[:-1])
        y = np.array([np.nan if v is None else v for v in s["sqrts_median_ln"]])
        b.plot(bm, y, color=col, ls=ls, marker="o")
        c.bar(i, d["sec_per_event"][COST[k]] * 1e3, color=col, hatch="//" if ls == "--" else None,
              edgecolor=col, fill=ls != "--")
    a.set_yscale("log")
    a.set_xlabel(r"$\ln|c|$ minus its median")
    a.set_ylabel("fraction of events")
    b.set_xscale("log")
    b.set_xlabel(r"$\sqrt{\hat s}$ [GeV]")
    b.set_ylabel(r"median $\ln|c|$, $V=c\,\frac{a}{2\pi}B$")
    c.set_yscale("log")
    c.set_xticks(range(len(POOLS)), [str(i + 1) for i in range(len(POOLS))])
    c.set_xlabel("process (legend order)")
    c.set_ylabel("ms per MadLoop point")
    ps.legend_cell(cell, a)
    ps.save(fig, os.path.join(HERE, "figs", "vb_cost"))
    # the numbers the caption and the claims quote, from the plotted data
    for k, lab, _, _ in POOLS:
        s = d["shape"][k]; y = [v for v in s["sqrts_median_ln"] if v is not None]
        print("%-34s ms/pt %.3f  median ln|c| (c = V/(B a/2pi), shift out) %.3f  range over sqrt(s) bins %.3f" % (
            k, d["sec_per_event"][COST[k]] * 1e3, s["median_ln"], max(y) - min(y)))


if __name__ == "__main__":
    main()

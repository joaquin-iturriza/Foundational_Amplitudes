"""extrap_explain, Joaquin 2026-11-28 "look at what it does with the kinematic distributions, is it just mimicking a
close example?": the kinematic distributions themselves, nothing derived, for three held-out processes of one network.
    python analysis/extrap_explain/mimic_kin.py   -> figs/mimic_kin_<process>; last line: the JSON of the numbers
The network: Daniel's catalogue with diagrams (DlessIn), trained on u u~ -> t t~ X, never on g g -> t t~ X. The held-out
events are the val pool's MadEvent pp events at 13 TeV (unweighted, so their histogram is the LO distribution dsigma/dx
of g g -> t t~ X). Three curves on those events, each normalised to the events' count: the truth (counts), the
prediction (each event weighted by |M|^2_pred / |M|^2_true), and the trained neighbour u u~ -> t t~ X's exact |M|^2 at
the same momenta (weight |M|^2_uu / |M|^2_gg): the distribution the held-out process would have if the network had
copied its neighbour. Per observable: the total-variation distance 0.5 sum|p - q| of the normalised histograms between
each two curves (which one the prediction follows).
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from copy_test import DATA, FIGS, COL, TEX  # noqa: E402

ARM = "DlessIn"
# copies (C_med 2.19 [2.00, 2.40]), the threshold case Joaquin named (0.83 [0.77, 0.88]), follows its own (0.66 [0.60, 0.71])
CASES = [("dc_gg_ttxz", "dc_uux_ttxz"), ("dc_gg_ttxh", "dc_uux_ttxh"), ("dc_gg_gttx", "dc_uux_gttx")]
XTEX = {23: "Z", 25: "H", 21: "g", 22: r"\gamma"}


def observables(m, pdg):
    """{name: (values, xlabel, log-binned)}: the final state's mass, the boson's (gluon's) pT and rapidity, m_tt~"""
    m = m.astype(np.float64)
    mass = lambda p: np.sqrt(np.clip(p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1), 0, None))
    fin = list(range(2, len(pdg)))
    x = next(i for i in fin if abs(pdg[i]) != 6)
    tt = [i for i in fin if abs(pdg[i]) == 6]
    px = m[:, x]
    X = XTEX[pdg[x]]
    pt = np.hypot(px[:, 1], px[:, 2])
    y = 0.5 * np.log((px[:, 0] + px[:, 3]) / (px[:, 0] - px[:, 3]))
    return {"m_all": (mass(m[:, fin].sum(1)), rf"$m_{{t\bar t{X}}}$ [GeV]", True),
            "m_tt": (mass(m[:, tt].sum(1)), r"$m_{t\bar t}$ [GeV]", True),
            "pt_X": (pt, rf"$p_T^{{{X}}}$ [GeV]", True),
            "y_X": (y, rf"$y_{{{X}}}$", False)}


def tv(a, b):
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def main():
    import matplotlib
    import plot_style as ps
    import mg5_pipeline_final as mg
    ps.use()
    z = np.load(os.path.join(DATA, "copy_reads.npz"))
    c = json.load(open(os.path.join(DATA, "copy_test.json")))["pairs"]
    out = {}
    for h, n in CASES:
        g = lambda kind, p, k: z[f"{ARM}|{kind}|{p}|{k}"]
        _, i, j = np.intersect1d(g("own", h, "pool_row"), g(f"at_{h}", n, "pool_row"), return_indices=True)
        lm = lambda kind, p, idx: (g(kind, p, "t") - g(kind, p, "logF"))[idx]     # t - logF = log|M|^2
        t, tN = lm("own", h, i), lm(f"at_{h}", n, j)
        q = (g("own", h, "q") - g("own", h, "logF"))[i]
        N = len(t)
        w_pred = np.exp(q - t); w_pred *= N / w_pred.sum()
        w_nb = np.exp(tN - t - (tN - t).max()); w_nb *= N / w_nb.sum()
        pdg = mg.PROCESSES[h]["pdg_ids"]
        fig, axs = ps.figure(2, 2)
        r = c[f"{ARM}|{n}_at_{h}"]
        out[h] = {"neighbour": n, "n_events": int(N), "C_med": r["C_med"], "C_med_95": r["C_med_95"], "tv": {}}
        for ax, (k, (x, lab, logb)) in zip(np.ravel(axs), observables(g("own", h, "mom")[i], pdg).items()):
            e = (np.geomspace(x.min(), x.max() * 1.0001, 21) if logb else np.linspace(x.min(), x.max() + 1e-9, 21))
            tc = np.histogram(x, e)[0].astype(float)
            hp, hn = np.histogram(x, e, weights=w_pred)[0], np.histogram(x, e, weights=w_nb)[0]
            models = [{"label": "network prediction", "edges": e, "pred": hp, "truth": tc, "style": {"color": COL[ARM]}},
                      {"label": f"true {TEX[n]} (trained),\nat the same momenta", "edges": e, "pred": hn, "truth": tc,
                       "style": {"color": "0.5", "ls": "--"}}]
            with np.errstate(divide="ignore", invalid="ignore"):   # every bin inside the ratio strip: none clipped
                top = np.nanmax(np.where(tc > 0, np.maximum(hp, hn) / tc, np.nan))
            rr = ps.true_pred_hist(ax, models, xlabel=lab, ratio_label=r"$N/N_{\rm true}$",
                                   ratio=(0, max(2.0, float(np.ceil(top * 2) / 2))))
            if top > 3:   # a tall strip: its 0 and 1 labels collide, so 1 and the top only
                hi = max(2.0, float(np.ceil(top * 2) / 2))
                rr.set_yticks([1, hi], ["1", f"{hi:g}"])
            for st in ax.patches:
                if st.get_label() == "truth":
                    st.set_label(f"true {TEX[h]} (not trained)")
            ax.set_yscale("linear"); ax.set_ylim(0, max(tc.max(), hp.max(), hn.max()) * 1.05)
            ax.set_ylabel(r"$N_{\rm bin}$")
            if logb:
                ax.set_xscale("log"); rr.set_xscale("log")
                steps = (10, 30, 100, 300, 1000, 3000) if e[-1] / e[0] > 30 else (200, 500, 1000, 2000, 5000)   # wide axes: fewer labels, no collision
                tk = [v for v in steps if e[0] <= v <= e[-1]]
                rr.set_xticks(tk, [f"{v:g}" for v in tk])   # plain GeV numbers: a decade-only axis showed one label
                rr.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if ax is not np.ravel(axs)[0]:   # the first panel's legend names the process (a label there collided with it)
                ps.process_label(ax, TEX[h])
            out[h]["tv"][k] = {"pred_true": tv(hp, tc), "pred_neighbour": tv(hp, hn), "true_neighbour": tv(tc, hn)}
        ps.legend(np.ravel(axs)[0], "upper left")
        ps.save(fig, os.path.join(FIGS, f"mimic_kin_{h}"))
    print(json.dumps(out))


if __name__ == "__main__":
    main()

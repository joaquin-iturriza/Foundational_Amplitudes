"""extrap_explain step 9: "is it just mimicking a close example?" (Joaquin 2026-11-28) in two figures he can read at a
glance, from the reads already made (data/copy_test.json, data/legs_test.json, data/copy_reads.npz, data/legs_reads.npz).
    python analysis/extrap_explain/mimic_figs.py   -> figs/mimic_scatter, figs/mimic_dists; last line: the JSON of the numbers
(1) mimic_scatter: one point per held-out process and network: x = the median shape error against the process's own
truth, y = the same against its trained neighbour's truth at the same (mapped) event, eps = med|d - med d|,
d = log(pred) - log(true) in the network's target space; below y = x the prediction is closer to the neighbour.
(2) mimic_dists: four held-out processes (a copier, one halfway, two not copying, by C_med = x / y and its interval),
the distribution of y - med y, y = log(F|M|^2) the network's target, for the held-out truth, the neighbour's truth at
the same events and the prediction, with N/N_true under each.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from copy_test import DATA, FIGS, ARM_NAMES, COL  # noqa: E402
from legs_test import DC, V4, V4_SET  # noqa: E402

_TEX = {1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e^-", -11: "e^+", 13: r"\mu^-", -13: r"\mu^+",
        15: r"\tau^-", -15: r"\tau^+", 12: r"\nu_e", 14: r"\nu_\mu", 16: r"\nu_\tau", 21: "g", 22: r"\gamma", 23: "Z",
        24: "W^+", -24: "W^-", 25: "H"}
# the four examples of figure 2: (network, held-out process, trained neighbour, kind); chosen by C_med (step 9's text)
EXAMPLES = [("DlessIn", "dc_gg_ttxz", "dc_uux_ttxz", "pair"),           # copies: C_med 2.19 [2.0, 2.4]
            ("DlessIn", "d4_bdx_tuxz_g", "dc_bdx_tuxz", "legs"),        # copies: C_med 1.45 [1.36, 1.56]
            ("DlessIn", "d4_uux_csxwm_g", "dc_uux_csxwm", "legs"),      # halfway: C_med 0.99 [0.92, 1.07]
            ("v4_trial1262", "v4_dg_bbxdh", "v4_dg_bbxd", "legs")]      # does not copy: C_med 0.07 [0.07, 0.08]
# the last two have the most distinct truth and neighbour distributions of their class (quantile distance over std),
# so the panel can show which one the prediction follows


def tex(p):
    import mg5_pipeline_final as mg
    base, _, var = p.partition("__")   # a recipe variant (catalog_v4_train.yaml): __mt<m> top mass, __as<x> alpha_s(m_Z)
    ids = mg.PROCESSES[p if p in mg.PROCESSES else base]["pdg_ids"]
    one = lambda i: _TEX[i] if i in _TEX else r"\bar " + _TEX[-i]    # negative quark / neutrino ids: antiparticles
    s = "$" + " ".join(map(one, ids[:2])) + r" \to " + " ".join(map(one, ids[2:])) + "$"
    if var.startswith("mt"):
        s += f" ($m_t={var[2:]}$ GeV)"
    elif var.startswith("as"):
        s += rf" ($\alpha_s(m_Z)=0.{var[2:]}$)"
    return s


def points():
    """{arm: [(x, y, kind)]}: kind 'pair' (other initial state trained), 'leg' (one particle fewer trained), 'leg5' (2->5)"""
    c = json.load(open(os.path.join(DATA, "copy_test.json")))
    lg = json.load(open(os.path.join(DATA, "legs_test.json")))
    pts = {a: [] for a in DC + V4}
    for k, r in c["pairs"].items():
        a = k.split("|")[0]
        pts[a].append((r["med_shape_own"], r["med_shape_nb"], "pair", k.split("|")[1]))
    for k, r in lg["probes"].items():
        a, p = k.split("|")
        if "refused" in r:   # none today; a refused probe is listed in legs_test.json, never drawn
            continue
        pts[a].append((r["med_shape_own"], r["med_shape_par"], "leg5" if p in V4_SET["H2p5"] else "leg", p))
    return pts


def reads(arm, h, n, kind):
    """(t, tN, q) in the arm's target space at the same events, matched by pool row"""
    if kind == "pair":
        z = np.load(os.path.join(DATA, "copy_reads.npz"))
        g = lambda kind_, p, k: z[f"{arm}|{kind_}|{p}|{k}"]
        own, nb = ("own", h), (f"at_{h}", n)
    else:
        z = np.load(os.path.join(DATA, "legs_reads.npz"))
        g = lambda kind_, p, k: z[f"{arm}|{kind_}|{k}"] if kind_ == h else z[f"{arm}|{kind_}|{p}|{k}"]
        own, nb = (h, h), (f"at_{h}", n)
    _, i, j = np.intersect1d(g(*own, "pool_row"), g(*nb, "pool_row"), return_indices=True)
    return g(*own, "t")[i], g(*nb, "t")[j], g(*own, "q")[i]


def main():
    import matplotlib
    import plot_style as ps
    ps.use()
    COL["v4_qn"] = ps.C.yellow
    out = {"scatter": {}, "examples": {}}
    pts = points()
    MK = {"pair": ("s", "trained: other initial state"), "leg": ("o", "trained: one particle fewer"),
          "leg5": ("v", r"trained: one particle fewer, $2\to5$")}
    fig, axs = ps.figure(2, 1)
    allv = [v for a in pts for x, y, *_ in pts[a] for v in (x, y)]
    # one decade below the lowest point: room for the legend under the diagonal, clear of the data
    lo, hi = 10.0 ** (np.floor(np.log10(min(allv))) - 1), 10.0 ** np.ceil(np.log10(max(allv)))
    for ax, arms in zip(axs, (DC, V4)):
        ax.plot([lo, hi], [lo, hi], color="0.5", ls="--", zorder=1, label="$y=x$")
        for a in arms:
            for kind, (m, _) in MK.items():
                xy = np.array([(x, y) for x, y, k, _ in pts[a] if k == kind]).reshape(-1, 2)
                if len(xy):
                    ax.plot(xy[:, 0], xy[:, 1], m, ls="none", mfc="none", color=COL[a], zorder=3)
            xy = np.array([(x, y) for x, y, *_ in pts[a]])
            out["scatter"][a] = {"n": int(len(xy)), "share_below": float(np.mean(xy[:, 1] < xy[:, 0])),
                                 "median_y_over_x": float(np.median(xy[:, 1] / xy[:, 0])),
                                 **{f"share_below_{k}": float(np.mean([y < x for x, y, kk, _ in pts[a] if kk == k]))
                                    for k in MK if any(kk == k for *_, kk, _ in pts[a])}}
        for a in arms:
            ax.plot([], [], "o", color=COL[a], label=ARM_NAMES[a])
        for kind, (m, lab) in MK.items():
            if any(k == kind for a in arms for *_, k, _ in pts[a]):
                ax.plot([], [], m, mfc="none", color="0.3", label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax._ps_equal_limits = True
        ax.set_xlabel(r"$\mathrm{med}\,|\delta-\mathrm{med}\,\delta|$, $\delta=\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")
        ax.set_ylabel(r"$\mathrm{med}\,|\delta_N-\mathrm{med}\,\delta_N|$, $\delta_N=\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{N})$")
        for xa in (ax.xaxis, ax.yaxis):
            xa.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ps.legend(ax, "lower right")   # below the diagonal: no network sits there in bulk
    ps.save(fig, os.path.join(FIGS, "mimic_scatter"))

    # 2: four examples, the target's distribution with its median removed
    c = json.load(open(os.path.join(DATA, "copy_test.json")))["pairs"]
    lg = json.load(open(os.path.join(DATA, "legs_test.json")))["probes"]
    fig, axs = ps.figure(2, 2)
    for ax, (arm, h, n, kind) in zip(np.ravel(axs), EXAMPLES):
        t, tN, q = reads(arm, h, n, kind)
        t, tN, q = (v - np.median(v) for v in (t, tN, q))
        e = np.linspace(min(t.min(), tN.min(), q.min()), max(t.max(), tN.max(), q.max()) * 1.0001 + 1e-9, 31)
        tc = np.histogram(t, e)[0].astype(float)
        models = [{"label": ARM_NAMES[arm], "edges": e, "pred": np.histogram(q, e)[0], "truth": tc,
                   "style": {"color": COL[arm]}},
                  {"label": "trained neighbour's truth", "edges": e, "pred": np.histogram(tN, e)[0], "truth": tc,
                   "style": {"color": "0.55", "ls": "--"}}]
        rr = ps.true_pred_hist(ax, models, xlabel=r"$y-\mathrm{med}\,y$, $y=\log(F|\mathcal{M}|^2)$",
                               ratio_label=r"$N/N_{\rm true}$")
        for st in ax.patches:
            if st.get_label() == "truth":
                st.set_label("held-out process's truth")
        ax.set_ylabel(r"$N_{\rm bin}$")
        ps.process_label(ax, tex(h))
        r = c[f"{arm}|{n}_at_{h}"] if kind == "pair" else lg[f"{arm}|{h}"]
        out["examples"][f"{arm}|{h}"] = {"neighbour": n, "C_med": r["C_med"], "C_med_95": r["C_med_95"],
                                         "x": r["med_shape_own"], "y": r.get("med_shape_nb", r.get("med_shape_par")),
                                         "n": int(len(t))}
    # one legend for the figure, in the first panel: both networks' colours
    ax0 = np.ravel(axs)[0]
    ax0.plot([], [], color=COL["v4_trial1262"], label=ARM_NAMES["v4_trial1262"])
    ps.legend(ax0, "upper left")
    ps.save(fig, os.path.join(FIGS, "mimic_dists"))
    print(json.dumps(out))


if __name__ == "__main__":
    main()

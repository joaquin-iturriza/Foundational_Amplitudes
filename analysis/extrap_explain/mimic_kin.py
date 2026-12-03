"""extrap_explain, Joaquin 2026-11-28 "look at what it does with the kinematic distributions, is it just mimicking a
close example?": the kinematic distributions themselves, nothing derived, for held-out processes of one network.
    python analysis/extrap_explain/mimic_kin.py   -> figs/mimic_kin_<process>; last line: the JSON of the numbers
The network: Daniel's catalogue with diagrams (DlessIn). The held-out events are each probe's first 2000 validation
events, MadEvent pp events at 13 TeV (unweighted, so their histogram is the LO distribution dsigma/dx). Three curves on
those events, each normalised to the events' count: the truth (counts), the prediction (each event weighted by
|M|^2_pred / |M|^2_true), and the trained neighbour's truth at the same (pairs) or Catani-Seymour-mapped (extra
particle) momenta, weight exp(t_N - t) in the network's target space t = log(F|M|^2) (the copy test's: a network that
copies outputs t_N): the distribution the held-out process would have if the network had copied its neighbour.
(1) pairs: g g -> t t~ X held out, u u~ -> t t~ X trained (copy_reads.npz); (2) Daniel's 40 2->4 probes, a trained
2->3 parent plus one g or photon (legs_reads.npz, momenta from legs_moms.py): all 40 are classified, the clearest
copiers and non-copiers drawn. Per observable: the total-variation distance 0.5 sum|p - q| of the normalised
histograms between each two curves; a probe leans to copying when its prediction is closer to the neighbour's curve
than to its own truth, averaged over the four observables.
"""
import glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from copy_test import DATA, FIGS, COL, TEX  # noqa: E402
from mimic_figs import _TEX, tex  # noqa: E402

ARM = "DlessIn"
# copies (C_med 2.19 [2.00, 2.40]), the threshold case Joaquin named (0.83 [0.77, 0.88]), photon (0.85 [0.78, 0.92]),
# follows its own (0.66 [0.60, 0.71]); the reverse t t~ H pair (u u~ held out, g g trained) on the swapped network
CASES = [(ARM, "dc_gg_ttxz", "dc_uux_ttxz"), (ARM, "dc_gg_ttxh", "dc_uux_ttxh"), (ARM, "dc_gg_ttxa", "dc_uux_ttxa"),
         (ARM, "dc_gg_gttx", "dc_uux_gttx"), ("DlessIn_swaptth", "dc_uux_ttxh", "dc_gg_ttxh")]
# every copier is drawn (2 of the 40), and as many of the clearest non-copiers beside them, for contrast
N_LEGS_DRAWN = 2
# a drawn curve needs ~10 effective events per bin (Poisson error <= 1/sqrt(10) ~ 0.3 per bin) over its 20 bins: 200 of
# the 2000 events; the copy counts take every probe whatever its effective count
MIN_ESS_FRAC = 0.1
# the fetched momenta are the read's events when the pool's log|M|^2 equals the read's truth up to float32 rounding of
# values ~10-50 (~1e-5); 1e-4 stays far below the network's own error on trained events (0.032, copy test)
ALIGN_TOL = 1e-4


def ptex(i):
    return _TEX[i] if i in _TEX else r"\bar " + _TEX[-i]


def observables(m, pdg, x):
    """{name: (values, xlabel, log-binned)}: the final state's mass, the rest's mass (without particle x), x's pT and
    rapidity; m (N, n, 4) with the beams first, x the index of the extra particle"""
    m = m.astype(np.float64)
    mass = lambda p: np.sqrt(np.clip(p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1), 0, None))
    fin = list(range(2, len(pdg)))
    rest = [i for i in fin if i != x]
    px = m[:, x]
    X = ptex(pdg[x])
    lab = lambda idx: "".join("{" + ptex(pdg[i]) + "}" for i in idx)   # braces: \\gamma g never fuses
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 0.5 * np.log((px[:, 0] + px[:, 3]) / (px[:, 0] - px[:, 3]))
    return {"m_all": (mass(m[:, fin].sum(1)), rf"$m_{{{lab(fin)}}}$ [GeV]", True),
            "m_rest": (mass(m[:, rest].sum(1)), rf"$m_{{{lab(rest)}}}$ [GeV]", True),
            "pt_X": (np.hypot(px[:, 1], px[:, 2]), rf"$p_T^{{{X}}}$ [GeV]", True),
            "y_X": (y, rf"rapidity $y_{{{X}}}$", False)}


def tv(a, b):
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def hists(mom, pdg, x, w_pred, w_nb):
    """per observable: edges, truth, prediction and neighbour histograms, and the three distances"""
    res = {}
    for k, (v, lab, logb) in observables(mom, pdg, x).items():
        e = np.geomspace(v.min(), v.max() * 1.0001, 21) if logb else np.linspace(v.min(), v.max() + 1e-9, 21)
        tc = np.histogram(v, e)[0].astype(float)
        hp, hn = np.histogram(v, e, weights=w_pred)[0], np.histogram(v, e, weights=w_nb)[0]
        res[k] = (e, tc, hp, hn, lab, logb, {"pred_true": tv(hp, tc), "pred_neighbour": tv(hp, hn),
                                             "true_neighbour": tv(tc, hn)})
    return res


def boot_lean(mom, pdg, x, w_pred, w_nb, n=200, seed=0):
    """95% interval of D = mean over the observables of TV(pred, own truth) - TV(pred, neighbour's curve), resampling the
    events (a few heavy neighbour weights make the neighbour's curve noisy: the interval carries it); also each
    observable's own interval of TV(pred, own truth) - TV(pred, neighbour's curve)"""
    ob = observables(mom, pdg, x)
    obs = [(v, np.geomspace(v.min(), v.max() * 1.0001, 21) if lb else np.linspace(v.min(), v.max() + 1e-9, 21))
           for v, _, lb in ob.values()]
    rng = np.random.default_rng(seed); D = []
    for _ in range(n):
        i = rng.integers(0, len(w_pred), len(w_pred))
        d = []
        for v, e in obs:
            tc = np.histogram(v[i], e)[0].astype(float)
            hp, hn = np.histogram(v[i], e, weights=w_pred[i])[0], np.histogram(v[i], e, weights=w_nb[i])[0]
            d.append(tv(hp, tc) - tv(hp, hn))
        D.append(d)
    D = np.array(D)
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    return q(D.mean(1)), {k: q(D[:, c]) for c, k in enumerate(ob)}


def weights(t, q, tN):
    """prediction and copied-neighbour weights on the held-out events, both normalised to the events' count"""
    N = len(t)
    w_pred = np.exp(q - t); w_pred *= N / w_pred.sum()
    d = tN - t
    w_nb = np.exp(d - d.max()); w_nb *= N / w_nb.sum()
    return w_pred, w_nb


def draw(ps, base, h_tex, nb_label, H, arm=ARM):
    import matplotlib
    fig, axs = ps.figure(2, 2)
    for ax, (k, (e, tc, hp, hn, lab, logb, _)) in zip(np.ravel(axs), H.items()):
        models = [{"label": "network prediction", "edges": e, "pred": hp, "truth": tc, "style": {"color": COL[arm]}},
                  {"label": nb_label, "edges": e, "pred": hn, "truth": tc, "style": {"color": "0.5", "ls": "--"}}]
        with np.errstate(divide="ignore", invalid="ignore"):   # every bin inside the ratio strip: none clipped
            top = np.nanmax(np.where(tc > 0, np.maximum(hp, hn) / tc, np.nan))
        hi = max(2.0, float(np.ceil(top * 2) / 2))
        rr = ps.true_pred_hist(ax, models, xlabel=lab, ratio_label=r"$N/N_{\rm true}$", ratio=(0, hi))
        if top > 3:   # a tall strip: its 0 and 1 labels collide, so 1 and the top only
            rr.set_yticks([1, hi], ["1", f"{hi:g}"])
        for st in ax.patches:
            if st.get_label() == "truth":
                st.set_label(f"true {h_tex} (not trained)")
        ax.set_yscale("linear"); ax.set_ylim(0, max(tc.max(), hp.max(), hn.max()) * 1.05)
        ax.set_ylabel(r"$N_{\rm bin}$")
        if logb:
            ax.set_xscale("log"); rr.set_xscale("log")
            for m in ((1, 2, 5), (1, 3), (1,)):   # the densest 1-2-5 / 1-3 / decade set with 2 to 5 labels in range
                tk = [c * 10.0 ** k for k in range(-1, 5) for c in m if e[0] <= c * 10.0 ** k <= e[-1]]
                if len(tk) <= 5:
                    break
            rr.set_xticks(tk, [f"{v:g}" for v in tk])
            rr.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if ax is not np.ravel(axs)[0]:   # the first panel's legend names the process (a label there collided with it)
            ps.process_label(ax, h_tex)
    ps.legend(np.ravel(axs)[0], "upper left")
    ps.save(fig, os.path.join(FIGS, base))


def summary(H, mom, pdg, x, w_pred, w_nb):
    d = {k: v[-1] for k, v in H.items()}
    own = float(np.mean([v["pred_true"] for v in d.values()]))
    nb = float(np.mean([v["pred_neighbour"] for v in d.values()]))
    sep = float(np.mean([v["true_neighbour"] for v in d.values()]))
    ci, per = boot_lean(mom, pdg, x, w_pred, w_nb)
    return {"tv": d, "mean_pred_true": own, "mean_pred_neighbour": nb, "mean_true_neighbour": sep, "D_95": ci,
            "D_95_per_observable": per,
            "ess_neighbour": float(w_nb.sum() ** 2 / (w_nb ** 2).sum()),
            "leans": "copy" if ci[0] > 0 else "own" if ci[1] < 0 else "undecided"}


def main():
    import plot_style as ps
    import mg5_pipeline_final as mg
    ps.use()
    out = {"pairs": {}, "legs": {}}
    z = np.load(os.path.join(DATA, "copy_reads.npz"))
    for arm, h, n in CASES:
        g = lambda kind, p, k: z[f"{arm}|{kind}|{p}|{k}"]
        _, i, j = np.intersect1d(g("own", h, "pool_row"), g(f"at_{h}", n, "pool_row"), return_indices=True)
        t, q, tN = g("own", h, "t")[i], g("own", h, "q")[i], g(f"at_{h}", n, "t")[j]
        pdg = mg.PROCESSES[h]["pdg_ids"]
        x = next(k for k in range(2, len(pdg)) if abs(pdg[k]) != 6)
        W = weights(t, q, tN); mom = g("own", h, "mom")[i]
        H = hists(mom, pdg, x, *W)
        draw(ps, f"mimic_kin_{h}", TEX[h], f"true {TEX[n]} (trained),\nat the same momenta", H, arm)
        out["pairs"][h] = {"arm": arm, "neighbour": n, "n_events": int(len(t)), **summary(H, mom, pdg, x, *W)}

    l = np.load(os.path.join(DATA, "legs_reads.npz"))
    M = {}
    for f in sorted(glob.glob(os.path.join(DATA, "legs_moms_*.npz"))):
        zz = np.load(f)
        M.update({k: zz[k] for k in zz.files})
    lg = json.load(open(os.path.join(DATA, "legs_test.json")))["probes"]
    drawn = {}
    for key in sorted(k for k in lg if k.startswith(f"{ARM}|")):
        p = key.split("|")[1]
        par = mg.PROCESSES[p]["parent"]
        if f"{p}|mom" not in M:
            out["legs"][p] = {"missing": "no momenta fetched"}
            continue
        g = lambda k: l[f"{ARM}|{p}|{k}"]
        ga = lambda k: l[f"{ARM}|at_{p}|{par}|{k}"]
        _, i, j = np.intersect1d(g("pool_row"), ga("pool_row"), return_indices=True)
        rows = g("pool_row")[i]
        mom, lm = M[f"{p}|mom"][rows], M[f"{p}|logM2"][rows]
        t, q, tN = g("t")[i], g("q")[i], ga("t")[j]
        # the fetched rows must be the read's events: the pool's log|M|^2 against the read's, up to the target factor
        align = float(np.std((t - g("logF")[i]) - lm)) if g("logF").size else float(np.std(t - lm))
        assert align < ALIGN_TOL, f"{p}: fetched momenta are not the read's events (std {align:.2g})"
        pdg = mg.PROCESSES[p]["pdg_ids"]
        x = len(pdg) - 1    # the extra particle is the last final (the probe is its parent plus it)
        W = weights(t, q, tN)
        H = hists(mom, pdg, x, *W)
        out["legs"][p] = {"parent": par, "n_events": int(len(t)), "align_std": align,
                          "C_med": lg[key]["C_med"], "C_med_95": lg[key]["C_med_95"], **summary(H, mom, pdg, x, *W)}
        drawn[p] = (H, pdg, par)
    ok = {p: r for p, r in out["legs"].items() if "leans" in r}
    # how strongly each copies: mean distance to own truth over mean distance to the neighbour's curve (> 1 copies)
    order = sorted(ok, key=lambda p: ok[p]["mean_pred_true"] / ok[p]["mean_pred_neighbour"], reverse=True)
    show = [p for p in order if ok[p]["ess_neighbour"] >= MIN_ESS_FRAC * ok[p]["n_events"]]
    pick = [p for p in show if ok[p]["leans"] == "copy"][:N_LEGS_DRAWN] + \
           [p for p in show if ok[p]["leans"] == "own"][::-1][:N_LEGS_DRAWN][::-1]
    for p in pick:
        H, pdg, par = drawn[p]
        # weight exp(t_N - t): the network's output had it copied the parent's target t_N (whose log F differs from the
        # probe's, std 0.6-1.1), so a copied prediction, not the parent's true |M|^2 (the pairs share log F: theirs is)
        nb = f"copy of {tex(par)} (trained)"
        draw(ps, f"mimic_kin_{p}", tex(p), nb, H)
    out["legs_order"] = [(p, ok[p]["mean_pred_true"] / ok[p]["mean_pred_neighbour"]) for p in order]
    out["legs_counts"] = {k: sum(r["leans"] == k for r in ok.values()) for k in ("copy", "own", "undecided")}
    out["legs_counts"].update({"n": len(ok),
                               "missing": len(out["legs"]) - len(ok)})
    out["legs_drawn"] = pick
    print(json.dumps(out))


if __name__ == "__main__":
    main()

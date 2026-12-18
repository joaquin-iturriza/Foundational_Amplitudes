#!/usr/bin/env python3
"""extrap_explain step 2, storyline 4b (Joaquin's meeting notes 2026-11-27, backups/meeting_2026-11-27/
joaquin_meeting_notes.txt:28, "extrapolation for the same setups, including kinematic distributions, for instance
ttbar H and multi-H"; D632). Design 2026-12-14 (`python3 tools/plan.py show extrap_explain`).

Arms: qn_embedding's six encodings at the large-width catalog_v4 cell (analysis/qn_embedding/ablation_read.py RUNS,
seed 42), read zero shot by catcase_read (test split, 1e4 events per probe). Probes: the probes of ablation_read's
zero-shot groups whose final state holds a t t~ pair and one H (t t~ H family) or two or more H (multi-H family).
Measure (D636): per probe m = median |ln(|M|^2_pred/|M|^2_true)|; per family and comparison D = median over probes of
log10(m_a/m_b) with its paired bootstrap 95% (ablation_read.compare) at the family's band (the largest measured
seed-pair spread of its probes' groups); per region the same on each probe's own sqrt(s_hat) thirds (lowest third:
the threshold). Distributions for g g -> t t~ H, d d~ -> t t~ H and 3 multi-H probes (ablation_read.pick_probes):
Delta histogram, |M|^2-weighted sqrt(s_hat) and heavy-system mass (m_tt, or m of all H).

    python analysis/extrap_explain/storyline4b.py read [--ablation PATH] [--as ARM=RUN ...] [--out NAME]
        probe lists from qn_embedding's groups (default analysis/qn_embedding/out/ablation_selfcheck.json); per-probe m,
        regions and histograms from each arm's read folder in a CC CPU job (the first call submits, the same call again reads it)
        -> data/<NAME>.json, figs/<NAME>_*
    python analysis/extrap_explain/storyline4b.py draw [--out NAME]
    python analysis/extrap_explain/storyline4b.py selftest
"""
import argparse, glob, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "qn_embedding"), os.path.join(ROOT, "analysis", "catalog_case")]
import ablation_read as A  # noqa: E402

FAMILIES = {"tth": r"$t\bar tH{+}X$", "multih": r"$HH{+}X$"}   # {+}: no binary spacing, shorter tick labels
THIRDS = [r"$<q_{1/3}$", r"$q_{1/3}$ to $q_{2/3}$", r"$>q_{2/3}$"]   # q: the probe's sqrt(s_hat) tertiles, named in the caption
NEV = r"$N_{\rm ev}$"   # unweighted MadEvent events per bin (dsigma); the prediction: sum of |M|^2_pred/|M|^2_true
NAMED = ["v4_gg_httx", "v4_ddx_httx"]   # the notes' threshold example (l.64): g g against q q~ -> t t~ H
SIDES = (A.QN_SIDE, A.PID_SIDE)
# the design's six encodings (2026-12-14); ablation_read.RUNS has since gained qn_embedding's one-entry-out arms
ARMS6 = ("qn", "no_BL", "no_BL_spin", "pid", "species", "species_mass")
# the distributions are dsigma: each drawn probe's MadEvent unweighted events (one event, one unit of dsigma; truth
# weight 1, prediction weight |M|^2_pred/|M|^2_true). The catalog_v4 _smix pools store no per-event proposal density
# (mixture of flat-in-ln|M|^2 acceptance, forward rotation, splitter/RAMBO, log-uniform sqrt(s_hat)), so their events
# give no dsigma: those probes are drawn from their MadEvent test pool, read zero-shot by the same six parents
# (recipes/s4b_dsigma, $SCRATCH/zz_s4b_dsigma_<run>); Daniel's dc_ pools are MadEvent already.
DSIGMA = {"v4_gg_httx": "pp13_gg_httx", "v4_ddx_httx": "pp13v4_ddx_httx", "v4_ddx_hhwpwm": "pp13_ddx_hhwpwm",
          "v4_epem_hhvevex": "ee4_epem_hhvevex"}
LOGX = ("shat", "msys", "pt_h", "pt_t", "pt_hh")   # drawn on a log x axis, binned log-spaced


def family(name):
    """'tth', 'multih' or None from a catalog name <cat>_<initial>_<final>: only the Higgs token holds an 'h'."""
    fs = name.split("_", 2)[-1]
    nh = fs.count("h")
    return "multih" if nh >= 2 else "tth" if nh == 1 and "ttx" in fs else None


def family_of_pdg(finals):
    nh = int((finals == 25).sum())
    return "multih" if nh >= 2 else "tth" if nh == 1 and 6 in finals and -6 in finals else None


def family_probes(pp):
    """ablation_read per_probe {group: {arm: {probe: [m, mse]}}} -> ({family: {arm: {probe: [m, mse]}}},
    {probe: group}); the training split is not held out and is skipped."""
    fam, grp = {f: {} for f in FAMILIES}, {}
    for k, g in pp.items():
        if k.startswith("train"):
            continue
        for a, v in g.items():
            for p, x in v.items():
                f = family(p)
                if f:
                    fam[f].setdefault(a, {})[p] = x
                    grp[p] = k
    return fam, grp


def pick_by_m(m):
    """the probes at the 16/50/84% quantiles of the QN control's m {probe: [m, mse]}: easy, typical, hard"""
    o = sorted(m, key=lambda p: m[p][0])
    return list(dict.fromkeys(o[min(int(q * len(o)), len(o) - 1)] for q in (0.16, 0.5, 0.84)))


def analyse_family(g, w, rng):   # dup-ok: ablation_read.analyse takes its band per group key and applies its own decisions; a family has its own band
    """Per comparison D, its 95% and verdict (ablation_read.compare), best of each side against the other."""
    r = {"band": w, "n": {a: len(v) for a, v in g.items()},
         "median_m": {a: float(np.median([m for m, _ in v.values()])) for a, v in g.items() if v}}
    for a, b in A.COMPARE:
        if a in g and b in g:
            r[f"{a}/{b}"] = A.compare(g, a, b, w, rng)
            r[f"{a}/{b}_mse"] = A.compare(g, a, b, w, rng, col=1)   # beside only (D614)
    if all(any(a in g for a in s) for s in SIDES):
        common = sorted(set.intersection(*(set(g[a]) for s in SIDES for a in s if a in g)))
        best = [min((a for a in s if a in g), key=lambda a: np.median([np.log10(g[a][p][0]) for p in common]))
                for s in SIDES]
        r["best"] = {"qn": best[0], "pid": best[1]}
        r["pid_best/qn_best"] = A.compare(g, best[1], best[0], w, rng)
    return r


def analyse(fam, grp, thirds=None, rng=None):
    rng = rng or np.random.default_rng(42)
    B = A.bands()
    res = {}
    for f, g in fam.items():
        if not g:
            continue
        w = max(B[grp[p]] for v in g.values() for p in v)   # design 2026-12-14, seeds field
        res[f] = analyse_family(g, w, rng)
        for j in range(3 if thirds else 0):   # descriptive: no measured spread of a third's error, so no verdict
            res[f][f"third{j}"] = {"median_m": {a: float(np.median([thirds[p][a][j][0] for p in v if p in thirds]))
                                                for a, v in g.items()}}
    return res


# the distributions drawn per family besides sqrt(s_hat) (the third cold read 2026-12-14 asked for the transverse
# momentum and rapidity of the Higgs and the top, and of the Higgs pair); "msys": m_tt or the mass of all H
OBS = {"tth": ("msys", "pt_h", "y_h", "pt_t", "y_t"), "multih": ("msys", "pt_hh", "y_hh")}
XLAB = {"pt_h": r"$p_{T,H}$ [GeV]", "y_h": r"$y_H$", "pt_t": r"$p_{T,t}$ [GeV]", "y_t": r"$y_t$",
        "pt_hh": r"$p_{T,HH}$ [GeV]", "y_hh": r"$y_{HH}$"}


def _m_pt_y(S, P):
    """mass, transverse momentum and rapidity of four-momenta S (N, 4: E, px, py, pz), the rapidity in the partonic
    centre-of-mass frame (minus that of the incoming pair P; zero for catalog_v4's c.o.m. pools, a 13 TeV MadEvent
    pool's events carry the pair's boost)"""
    y = lambda v: 0.5 * np.log((v[:, 0] + v[:, 3]) / (v[:, 0] - v[:, 3]))
    return (np.sqrt(np.maximum(S[:, 0] ** 2 - (S[:, 1:] ** 2).sum(1), 0)), np.hypot(S[:, 1], S[:, 2]), y(S) - y(P))


def observables(mom, fin, fam):
    """{name: per-event value} of OBS[fam] from momenta (N, n, 4) with particles 0, 1 incoming and final PDG ids `fin`:
    t t~ H: m_tt, pT and y of the H and of the top (PDG 6); multi-H: m, pT and y of the system of all H."""
    P = mom[:, 0] + mom[:, 1]
    fs = mom[:, 2:]
    h = fin == 25
    if fam == "tth":
        mtt = _m_pt_y(fs[:, np.isin(fin, (6, -6))].sum(1), P)[0]
        _, pth, yh = _m_pt_y(fs[:, h].sum(1), P)
        _, ptt, yt = _m_pt_y(fs[:, list(fin).index(6)], P)
        return {"msys": mtt, "pt_h": pth, "y_h": yh, "pt_t": ptt, "y_t": yt}
    mhh, pthh, yhh = _m_pt_y(fs[:, h].sum(1), P)
    return {"msys": mhh, "pt_hh": pthh, "y_hh": yhh}


# ---------------------------------------------------------------- site side
def arg_json(v):
    """a remote argument: JSON, or base64 of JSON as --print-cmd writes it (FA-ccin2p3-6ac46451: a shell that stripped
    the quoted JSON's quotes split it into words, argparse refused them, exit 2)"""
    import base64
    return json.loads(v if v.lstrip().startswith(("{", "[")) else base64.b64decode(v).decode())


def remote(runs_json, probes_json):
    """On CC: per probe and arm [m, mse] in each sqrt(s_hat) third, the drawn probes' histograms; prints S4B <json>."""
    import siteconf
    from catcase_dist import probe_hists
    from analysis.common.readers import split_pool
    runs, want = arg_json(runs_json), arg_json(probes_json)
    dirs = {a: os.path.join(siteconf.SCRATCH, "zz_catcase_read_runs_" + r) for a, r in runs.items()}
    whole, thirds, hists, edges = {}, {}, [], {}
    for p in want["all"]:
        ev = {}
        for a, d in dirs.items():
            f = [x for x in glob.glob(os.path.join(d, "**", p + ".npz"), recursive=True) if ".prev_" not in x]
            assert len(f) == 1, f"{p}: {len(f)} reads in {d}"
            with np.load(f[0]) as z:
                ev[a] = (z["t"].astype(float), z["q"].astype(float), str(z["pool"]), np.asarray(z["pool_row"]))
        a0 = next(iter(ev))
        pool, prow = ev[a0][2], ev[a0][3]
        assert pool and len(prow) == len(ev[a0][0]), f"{p}: the read records no pool rows"
        assert all(e[2] == pool and np.array_equal(e[3], prow) for e in ev.values()), f"{p}: arms scored other rows"
        src = np.load(pool, mmap_mode="r")
        rows = np.asarray(src[np.sort(prow)])[np.argsort(np.argsort(prow))]
        mom, pdg, amp = split_pool(rows, (rows.shape[1] - 1) // 5)
        fin = pdg[0, 2:]
        assert family_of_pdg(fin) == family(p), f"{p}: name says {family(p)}, PDG ids {fin.tolist()}"
        P = mom[:, 0] + mom[:, 1]
        shat = np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0))
        q13 = np.quantile(shat, [1 / 3, 2 / 3])
        j = np.digitize(shat, q13)
        edges[p] = q13.tolist()
        whole[p] = {a: [float(np.median(np.abs(q - t))), float(np.mean((q - t) ** 2))] for a, (t, q, _, _) in ev.items()}
        thirds[p] = {a: [[float(np.median(np.abs((q - t)[j == k]))), float(np.mean(((q - t)[j == k]) ** 2))]
                         for k in range(3)] for a, (t, q, _, _) in ev.items()}
        if p in want["draw"]:
            rec = probe_hists(p, dirs, list(dirs))   # Delta on the scored test pool (the accuracy read)
            rec.pop("shat", None)   # replaced by the dsigma distributions below
            if p in DSIGMA:
                ev2 = {}
                for a, r in runs.items():
                    f = glob.glob(os.path.join(siteconf.SCRATCH, "zz_s4b_dsigma_" + r, "**", DSIGMA[p] + ".npz"), recursive=True)
                    assert len(f) == 1, f"{DSIGMA[p]}: {len(f)} reads for {a}"
                    with np.load(f[0]) as z:
                        ev2[a] = (z["t"].astype(float), z["q"].astype(float), str(z["pool"]), np.asarray(z["pool_row"]))
                a0 = next(iter(ev2))
                assert all(e[2] == ev2[a0][2] and np.array_equal(e[3], ev2[a0][3]) for e in ev2.values()), p
                src2 = np.load(ev2[a0][2], mmap_mode="r")
                pr = ev2[a0][3]
                rows2 = np.asarray(src2[np.sort(pr)])[np.argsort(np.argsort(pr))]
                mom2, pdg2, _ = split_pool(rows2, (rows2.shape[1] - 1) // 5)
                assert family_of_pdg(pdg2[0, 2:]) == family(p), DSIGMA[p]
                evd, momd, find = ev2, mom2, pdg2[0, 2:]
                rec["dsigma_pool"] = ev2[a0][2]
            else:   # Daniel's MadEvent pool: the scored events are dsigma already
                evd, momd, find = ev, mom, fin
                rec["dsigma_pool"] = pool
            P2 = momd[:, 0] + momd[:, 1]
            sh2 = np.sqrt(np.maximum(P2[:, 0] ** 2 - (P2[:, 1:] ** 2).sum(1), 0))
            ee = DSIGMA.get(p, "").startswith("ee4_")
            # an ee4_ pool mixes collider energies (365, 500, 1000, 3000 GeV) and no source picks one: one record per
            # energy (repo-reviewer 2026-12-15), each its own figures; elsewhere one record, sqrt(s_hat) a distribution
            Es = np.unique(np.round(sh2)) if ee else [None]
            assert len(Es) <= 8, f"{p}: {len(Es)} collider energies, not a mix of fixed beams"
            for E in Es:
                sel = np.round(sh2) == E if ee else np.ones(len(sh2), bool)
                obs = observables(momd[sel], find, family(p))
                if not ee:   # one collider energy: sqrt(s_hat) is a line
                    obs = {"shat": sh2[sel], **obs}
                re = dict(rec, n_dsigma=int(sel.sum()), family=family(p), **({"sqrts": float(E)} if ee else {}))
                for k, x in obs.items():
                    # masses and p_T: log-spaced bins (falling dsigma spectra: 40 linear bins left the tail bins empty and
                    # the pair merge cut m_HH of d dbar -> W+ W- H H to 5 bins, 2026-12-14); rapidities linear
                    # from the 0.5% quantile: the first bin reaches down to the smallest value (no event dropped), so a
                    # sparse low-p_T tail does not force the pair merge over the whole range (p_T,t of g g -> t tbar H: 6 bins)
                    e = (np.geomspace(max(np.quantile(x, 0.005), 1e-3 * x.max()), x.max(), 41) if k in LOGX
                         else np.linspace(x.min(), x.max(), 41))
                    e[0] = min(e[0], x.min())
                    re[k] = [{"arm": a, "edges": e.tolist(), "truth": np.histogram(x, e)[0].tolist(),
                              "pred": np.histogram(x, e, weights=np.exp(q - t)[sel])[0].tolist()}
                             for a, (t, q, _, _) in evd.items()]
                hists.append(re)
    print("S4B " + json.dumps({"runs": runs, "whole": whole, "thirds": thirds, "third_edges": edges, "hists": hists}))


# ---------------------------------------------------------------- local side
def merged(recs):
    """A distribution's records with adjacent bins summed in pairs until no bin inside the filled range holds no true
    event (a sparse tail, e.g. a 13 TeV MadEvent pool); every arm shares the truth's edges, and a sum is exact."""
    recs = [dict(d) for d in recs]
    while True:
        t = np.asarray(recs[0]["truth"], float)
        nz = np.flatnonzero(t)
        if not len(nz) or (t[nz[0]:nz[-1] + 1] > 0).all() or len(t) < 4:
            return recs
        for d in recs:
            e, odd = list(d["edges"]), len(d["truth"]) % 2
            for k in [x for x in ("pred", "truth", "pred_w2") if x in d]:   # pred_w2: step 10 (c)'s squared weights
                v = np.asarray(d[k], float)
                v = np.append(v[:-2], v[-2] + v[-1]) if odd else v   # an odd count: the last two bins first
                d[k] = (v[0::2] + v[1::2]).tolist()
            e = e[:-2] + e[-1:] if odd else e
            d["edges"] = e[0::2]


def dists(r):
    """the drawn distributions of one probe's record: sqrt(s_hat) (none at one e+e- energy), then its family's OBS"""
    return [k for k in ("shat",) + OBS[r["family"]] if k in r]


def hists(o):
    return [{**r, **{k: merged(r[k]) for k in dists(r)}} for r in o["hists"]]


def draw(o, name):
    from tools.plot import draw as pdraw
    from interp_read import YL
    from catcase_dist import tex
    figs = os.path.join(HERE, "figs")
    os.makedirs(figs, exist_ok=True)
    fam = o["families"]
    arms = [a for a in A.ARMS if all(a in fam[f] for f in fam)]
    st = {a: dict(A.ARMS[a]) for a in arms}
    if "no_BL" in st:   # the two blues (all QN, without B, L) overlap: one dashed (cold read 4, 2026-12-14)
        st["no_BL"]["line"] = "--"
    if "species_mass" in st:   # vermillion and purple read alike where the two PDG-id linear arms overlap (cold read 2026-12-15)
        st["species_mass"]["color"] = "grey"
    common = {f: sorted(set.intersection(*(set(fam[f][a]) for a in arms))) for f in fam}
    order = sorted(fam, key=lambda f: np.median([fam[f]["qn"][p][0] for p in common[f]]))   # best to worst
    recs = [{"arm": a, "group": i, "y": fam[f][a][p][0]} for i, f in enumerate(order) for a in arms for p in common[f]]
    for tag, grp in ARM_SPLIT.items():   # at most three arms per panel (Joaquin 2026-12-14: "the plots are unreadable")
        pdraw({"kind": "box", "out": f"{figs}/{name}_box{tag}", "records": [r for r in recs if r["arm"] in grp],
               "arms": {a: st[a] for a in grp}, "groups": [FAMILIES[f] for f in order],
               "xscale": "log", "xlabel": YL, "legend": "upper right", "row_in": 0.9})
    th, groups, recs = o["thirds"], [], []
    for f in order:
        for j, lab in enumerate(THIRDS):
            groups.append(f"{FAMILIES[f]}, {lab}")
            recs += [{"arm": a, "group": len(groups) - 1, "y": th[p][a][j][0]} for a in arms for p in common[f] if p in th]
    for tag, grp in ARM_SPLIT.items():
        pdraw({"kind": "box", "out": f"{figs}/{name}_thirds{tag}", "records": [r for r in recs if r["arm"] in grp],
               "arms": {a: st[a] for a in grp}, "groups": groups,
               "xscale": "log", "xlabel": YL, "legend": "upper right", "row_in": 0.45})
    tp = {"kind": "truepred", "arms": st, "ylabel": NEV, "ratio_label": r"$N_{\rm pred}/N_{\rm true}$",
          "log_ratio": True, "pow_ticks": True, "fit_top": True, "fit_pad": 0.03,
          "legend": "upper right", "legend_locs": ["upper right", "upper left", "lower left", "lower right"], "ratio_h": 0.5,
          "h_mult": 1.6}   # the upper box 1.6x tall at the standard legend font (cold read 2026-12-15: on the standard box the
    # legend took ~60% of it and opened flat spectra 7-14 decades past the data; tests/test_plot_style_hist.py
    # test_flat_spectrum_legend_room); otherwise the standard plot box and legend font (Joaquin 2026-12-14: a 2.8x tall box with
    # a 7.5 pt legend was unreadable); with at most three arms and the truth the legend fits   # falling spectra: the legend over the tail needs the least headroom; a taller box and
    # a small pad shrink the legend's share of the y range (fifth cold read 2026-12-14: up to 3 empty decades above the
    # data; two legend columns do not fit the box at the smallest legend font)
    delta_E = {}
    for r in hists(o):
        # each figure's log ratio range from its own bins, out to powers of ten (third cold read 2026-12-14: one
        # range over a probe's six distributions squeezed its p_T and y panels)
        base = f"{figs}/{name}_%s_{r['probe']}" + (f"_{r['sqrts']:.0f}GeV" if "sqrts" in r else "")
        fin = sorted(r["pdg"][2:], key=lambda i: abs(i) == 25)   # t tbar before H: one spelling with the family labels
        proc = tex(r["pdg"][:2] + fin)
        nh = fin.count(25)
        for tag, grp in (ARM_SPLIT.items() if r.get("sqrts") in (None, delta_E.setdefault(r["probe"], r.get("sqrts")))
                         else ()):   # the delta (the scored test pool, not the dsigma events): once per probe
            pdraw({"kind": "delta", "out": (f"{figs}/{name}_delta_{r['probe']}") + tag, "records": [d for d in r["delta"] if d["arm"] in grp],
                   "arms": {a: st[a] for a in grp}, "process": proc, "legend": "upper left"})
        for k in dists(r):
            xl = {"shat": r"$\sqrt{\hat s}$ [GeV]",
                  "msys": r"$m_{t\bar t}$ [GeV]" if r["family"] == "tth" else "$m_{" + "H" * nh + "}$ [GeV]"}.get(k) or XLAB[k]
            for tag, grp in ARM_SPLIT.items():   # at most three arms per panel (Joaquin 2026-12-14: "the plots are unreadable")
                rk = [d for d in r[k] if d["arm"] in grp]
                lt = proc   # the process only: the collider energy goes in the caption (figure-style rule; repo-reviewer 2026-12-15)
                pdraw({**tp, "arms": {a: st[a] for a in grp}, **ratio_axis(rk), **({"xscale": "log"} if k in LOGX else {}),
                       "out": (base % k) + tag, "records": rk, "legend_title": lt, "xlabel": xl})
    overlay(o, st, figs, name)


def ratio_axis(recs):
    """a linear ratio axis fitted to the data when the bins' N_pred/N_true span under a decade (max/min < 10), else a
    log one (cold read 4, 2026-12-14: a 0.3-15 log axis squashed the multi-H panels' 10-40% deviations; cold read 5: a
    log 0.6-15 axis for s s~ -> Z H H's ratios of 1-3.3)"""
    q = np.concatenate([np.asarray(d["pred"], float)[np.asarray(d["truth"]) > 0] / np.asarray(d["truth"], float)[np.asarray(d["truth"]) > 0]
                        for d in recs])
    wide = (q <= 0).any() or q.max() / q.min() >= 10
    return {} if wide else {"log_ratio": False, "pow_ticks": False}


KEY_ARMS = ("qn", "no_BL_spin", "pid")   # the key arms: all QN, the t tbar H best (without B, L, spin), the PDG-id control
# the distribution figures in two: the key arms, then the other three (each panel at most three arms and the truth)
ARM_SPLIT = {"_key": KEY_ARMS, "_more": ("no_BL", "species", "species_mass")}


DENS_LABEL = r"$\frac{1}{N_{\rm true}^{\rm tot}}\,\frac{dN_{\rm ev}}{d\ln x}$"


def shape_density(d):
    """a histogram on a log x axis as a shape: each bin over the true total and its width in ln x, so two processes
    binned differently (cold read 3, 2026-12-18: g g's merged 20 bins against d dbar's 40 drew a false x2) compare"""
    e = np.asarray(d["edges"], float)
    w = np.diff(np.log(e)) * float(sum(d["truth"]))
    return {"edges": d["edges"], "truth": list(np.asarray(d["truth"], float) / w), "pred": list(np.asarray(d["pred"], float) / w)}


def overlay(o, st, figs, name):
    """g g -> t tbar H against d dbar -> t tbar H in one figure per observable (cold read 4, 2026-12-14): sqrt(s_hat)
    and p_T,H, each process's truth and predictions as shape densities (shape_density; the ratio unchanged),
    colour and line style by arm as in the per-process figures, the process by line width (thick g g, thin d dbar: fifth
    cold read 2026-12-14, dashed meant an arm in the per-process figures and a process here), N_pred/N_true under it"""
    from tools.plot import draw as pdraw
    H = {r["probe"]: r for r in hists(o)}
    if not all(p in H for p in NAMED):
        return
    lab = {"v4_gg_httx": r"$gg$", "v4_ddx_httx": r"$d\bar d$"}
    for (obs, xl), a in ((o_, a_) for o_ in (("shat", r"$\sqrt{\hat s}$ [GeV]"), ("pt_h", XLAB["pt_h"])) for a_ in KEY_ARMS):
        arms, recs = {}, []   # one arm per figure: its g g and d dbar lines and the two truths (Joaquin 2026-12-14: unreadable)
        for p, lw in zip(NAMED, (2.4, 0.9)):
            k = f"{a}_{p}"
            arms[k] = {**st[a], "lw": lw, "label": f"{st[a]['label']}, {lab[p]}", "truth_label": f"truth, {lab[p]}"}
            d = next(x for x in H[p][obs] if x["arm"] == a)
            recs.append(dict(shape_density(d), arm=k))
        sp = {"kind": "truepred", "arms": arms, "ylabel": DENS_LABEL,
              "ratio_label": r"$N_{\rm pred}/N_{\rm true}$", "log_ratio": True, "pow_ticks": True, "fit_top": True,
              "fit_pad": 0.03, "legend": "upper right", "legend_locs": ["upper right", "upper left", "lower left", "lower right"],
              "xlabel": xl, "ratio_h": 0.5}
        # one ratio axis for the three figures of an observable (cold read 2026-12-18: p_T,H asinh beside two log ones)
        same = [x for p in NAMED for x in H[p][obs] if x["arm"] in KEY_ARMS]
        pdraw({**sp, **ratio_axis(same), "xscale": "log", "out": f"{figs}/{name}_overlay_tth_{obs}_{a}", "records": recs})

def ratio_summary(o):
    """Per drawn distribution and arm, as the ratio panel shows it (the bins drawn, with true events): the median of
    the per-bin Sigma_pred/Sigma_true in the lowest, middle and highest third of the bins, its smallest and largest
    value and the bin centres where they sit, and the ratio of the totals; prints S4B_RATIO <json>."""
    out = {}
    for r in hists(o):
        for k in dists(r):
            for d in r[k]:
                p, t, e = (np.asarray(d[x], float) for x in ("pred", "truth", "edges"))
                c, ok = (e[:-1] + e[1:]) / 2, t > 0
                q, c = p[ok] / t[ok], c[ok]
                n = len(q)
                out.setdefault(f"{k}_{r['probe']}" + (f"_{r['sqrts']:.0f}GeV" if "sqrts" in r else ""), {})[d["arm"]] = {
                    "thirds_median": [round(float(np.median(q[s])), 3) for s in
                                      (slice(0, n // 3), slice(n // 3, 2 * n // 3), slice(2 * n // 3, None))],
                    "min": [round(float(q.min()), 4), round(float(c[q.argmin()]))],
                    "max": [round(float(q.max()), 2), round(float(c[q.argmax()]))],
                    "total": round(float(p.sum() / t.sum()), 3), "x_range": [round(e[0]), round(e[-1])],
                    "n_bins": [n // 3, 2 * n // 3 - n // 3, n - 2 * n // 3]}   # the bins per third, as split above
    print("S4B_RATIO " + json.dumps(out))
    return out


def report(res):
    for f, r in res.items():
        print(f"{f}: band {r['band']:.3f}, median m " + ", ".join(f"{a} {v:.3f}" for a, v in r["median_m"].items()))
        for k in ("third0", "third1", "third2"):
            if k in r:
                print(f"  {k} median m " + ", ".join(f"{x} {v:.3f}" for x, v in r[k]["median_m"].items()))
        for tag, part in [("all", r)]:
            for c in [c for c in part if "/" in c and not c.endswith("_mse")]:
                x = part[c]
                if x.get("n"):
                    print(f"  {tag:6s} {c:24s} n={x['n']:3d} D={x['D']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]"
                          f": {x['verdict']}")
    print("S4B_SUMMARY " + json.dumps({f: {"median_m": r["median_m"], "band": r["band"],
                                           **{c: r[c].get("verdict") for c in r if "/" in c and not c.endswith("_mse")}}
                                       for f, r in res.items()}))


def selftest():
    assert family("v4_gg_httx") == "tth" and family("dc_gg_ttxh") == "tth" and family("v4_gg_hhttx") == "multih"
    assert family("dc_uux_zhh") == "multih" and family("v4_epem_hhvevex") == "multih"
    assert family("v4_ug_dhtapvt") is None and family("v4_uux_ttx") is None and family("v4_dg_htamuvtx") is None
    assert family_of_pdg(np.array([6, -6, 25])) == "tth" and family_of_pdg(np.array([23, 25, 25])) == "multih"
    rng = np.random.default_rng(0)
    base = {p: float(np.exp(rng.normal(-1, 0.5))) for p in
            [f"v4_x{i}_httx" for i in range(12)] + [f"v4_x{i}_hhz" for i in range(12)]}
    pp = {"H3": {}, "legs": {}, "train_pp": {"qn": {"v4_uu_httx": [1, 1]}}}
    for a in A.ARMS:
        for p, m in base.items():
            f = 2.0 if (a == "species" and family(p) == "multih") else 1.0
            pp["H3" if family(p) == "tth" else "legs"].setdefault(a, {})[p] = [m * f, m * m]
    fam, grp = family_probes(pp)
    assert "v4_uu_httx" not in fam["tth"]["qn"]   # the training split is not held out
    th = {p: {a: [fam[family(p)][a][p]] * 3 for a in A.ARMS} for p in base}
    res = analyse(fam, grp, th, rng)
    assert res["tth"]["no_BL/qn"]["D"] == 0 and res["tth"]["no_BL/qn"]["verdict"] == "LEVEL"
    assert res["multih"]["species/pid"]["verdict"] == "WORSE" and res["tth"]["species/pid"]["verdict"] == "LEVEL"
    assert res["multih"]["third0"]["median_m"]["species"] > res["multih"]["third0"]["median_m"]["pid"]
    assert pick_by_m({"a": [3, 0], "b": [1, 0], "c": [2, 0]}) == ["b", "c", "a"]
    assert res["tth"]["band"] == A.bands()["H3"] and res["multih"]["band"] == A.bands()["legs"]
    m = merged([{"arm": "a", "edges": [0, 1, 2, 3, 4, 5], "truth": [1, 0, 2, 3, 0], "pred": [2, 1, 2, 3, 0]}])[0]
    assert m["edges"] == [0, 2, 5] and m["truth"] == [1, 5] and m["pred"] == [3, 5]   # range and totals kept
    assert merged([{"arm": "a", "edges": [0, 1, 2], "truth": [1, 2], "pred": [1, 2]}])[0]["truth"] == [1, 2]
    # observables: a t t~ H event in its c.o.m. frame, boosted along z by y = 0.5: pT unchanged, y relative to the pair
    E, b = 500.0, np.tanh(0.5)
    mom = np.zeros((1, 5, 4))
    mom[0, 0], mom[0, 1] = [E, 0, 0, E], [E, 0, 0, -E]
    mom[0, 2], mom[0, 3] = [300, 100, 0, 50], [300, -60, 0, -20]   # t, t~
    mom[0, 4] = [400, -40, 0, -30]                                 # H
    g = 1 / np.sqrt(1 - b * b)
    boost = lambda v: np.stack([g * (v[..., 0] + b * v[..., 3]), v[..., 1], v[..., 2], g * (v[..., 3] + b * v[..., 0])], -1)
    fin = np.array([6, -6, 25])
    o0, o1 = observables(mom, fin, "tth"), observables(boost(mom), fin, "tth")
    assert all(np.allclose(o0[k], o1[k]) for k in o0), (o0, o1)
    assert np.isclose(o0["pt_t"][0], 100) and np.isclose(o0["pt_h"][0], 40)
    assert np.isclose(o0["y_h"][0], 0.5 * np.log(370 / 430)) and np.isclose(o0["msys"][0], np.sqrt(600 ** 2 - 40 ** 2 - 30 ** 2))
    oh = observables(mom, np.array([25, 25, 23]), "multih")
    assert set(oh) == {"msys", "pt_hh", "y_hh"} and np.isclose(oh["pt_hh"][0], 40)
    # readability (Joaquin 2026-12-14: "the plots are unreadable"): at most three arms per figure, none twice
    assert all(len(g) <= 3 for g in ARM_SPLIT.values()) and len(set(sum(ARM_SPLIT.values(), ()))) == 6
    # step 10 (c): the own-pool read against preds_test.npz, aligned on pool_row (2026-12-18)
    pr, t = np.array([5, 2, 9, 1]), np.array([10., 11, 12, 13])
    own, ii = {"pool_row": pr, "t": t.astype(np.float32), "q": (t + 0.1).astype(np.float32)}, np.array([3, 0, 2, 1])
    z = {"pool_row": pr[ii], "raw_truth": np.exp(t[ii]), "raw_pred": np.exp(t[ii] + 0.1)}
    assert per_event_check(own, z)[0] and not per_event_check(own, dict(z, raw_pred=np.exp(t[ii] + 0.11)))[0]
    assert per_event_check(own, dict(z, raw_pred=z["raw_pred"] / 7, raw_truth=z["raw_truth"] / 7))[0]   # a common factor F
    assert not per_event_check(own, dict(z, pool_row=pr[ii] + 1))[0]
    assert not per_event_check(own, dict(z, raw_pred=z["raw_pred"] / 7, raw_truth=z["raw_truth"] / 7), same_scale=True)[0]
    assert np.histogram(edge_snap([1.0, 0.5 - 1e-15, 2 + 1e-14], [0.5, 2.0]), [0.5, 2.0])[0].tolist() == [3]
    sd = shape_density({"edges": [1, np.e, np.e ** 3], "truth": [2, 2], "pred": [1, 4]})
    assert np.allclose(sd["truth"], [0.5, 0.25]) and np.allclose(np.array(sd["pred"]) / sd["truth"], [0.5, 2])
    print("selftest ok")


# step 10 (storyline 4b, fine-tuned half): each s4bft_ sweep's best trial (lowest val_loss of its 8, sweeps_local's
# driver state) read on the site that ran it: m = median |ln(|M|^2_pred / |M|^2_true)| on its test pool (D636), MSE of
# ln|M|^2 beside it, from the trial's final model after its sigma stage (D276: sigma_stage/preds_test.npz)
FT_CELLS = os.path.join(HERE, "data", "s4bft_cells.json")


def ft_cells(local=os.path.join(ROOT, "sweeps_local")):
    """data/s4bft_cells.json: {sweep: {site, rid, hp_idx, val_loss, run_dir, n_observed}} of every s4bft_ sweep"""
    import glob
    out = {}
    for d in sorted(glob.glob(os.path.join(local, "s4bft_*"))):
        tr = [t for t in json.load(open(os.path.join(d, "driver_state.json")))["trials"].values() if t["status"] == "observed"]
        b = min(tr, key=lambda t: t["objective_value"])
        res = json.load(open(os.path.join(d, "results", f"hp{b['hp_idx']:04d}_t{b['t_steps']}.json")))
        out[os.path.basename(d)] = {"site": b["site"], "rid": b["rid"], "hp_idx": b["hp_idx"], "val_loss": b["objective_value"],
                                    "run_dir": res["run_dir"], "n_observed": len(tr)}
    json.dump(out, open(FT_CELLS, "w"), indent=0, sort_keys=True)
    return out


def rows_sha(pr, ordered=True):
    import hashlib
    pr = np.asarray(pr)
    return hashlib.sha1((pr if ordered else np.sort(pr)).tobytes()).hexdigest()


def ft_remote(site):
    """on `site`: m, MSE and the test pool rows (as scored and as a set) of each of its cells' best trial, with that
    trial's best checkpoint step and T from its result json (prints one S4BFT line); on ccin2p3 also step 2's zero-shot
    test rows of every target as a set (key "step2_rows", from the all-QN parent's read)"""
    import siteconf
    cells = {k: v for k, v in json.load(open(FT_CELLS)).items() if v["site"] == site}
    out = {}
    for k, c in cells.items():
        rj = sorted(glob.glob(os.path.join(siteconf.PROJECT_DIR, "sweeps", k, "results", f"hp{c['hp_idx']:04d}_t*.json")))
        rs = [json.load(open(f)) for f in rj]
        rs = [r for r in rs if "best_step" in r]
        bs = {"best_step": rs[-1]["best_step"], "result_run_dir_is_cell": rs[-1].get("run_dir") in (None, c["run_dir"]), "last_val_step": (rs[-1].get("val_steps") or [None])[-1],
              "n_result_json": len(rs)} if rs else {"best_step": None, "n_result_json": len(rj)}
        f = next((os.path.join(c["run_dir"], s, "preds_test.npz") for s in ("sigma_stage", "")
                  if os.path.exists(os.path.join(c["run_dir"], s, "preds_test.npz"))), None)
        if f is None:
            out[k] = {"error": "no preds_test.npz"}
            continue
        z = np.load(f)
        t, q = np.asarray(z["raw_truth"], float).ravel(), np.asarray(z["raw_pred"], float).ravel()
        ok = (t > 0) & (q > 0)
        r = np.log(q[ok] / t[ok])
        has = "pool_row" in z.files
        out[k] = {"m": float(np.median(np.abs(r))), "mse": float(np.mean(r ** 2)), "n": int(ok.sum()),
                  "n_nonpositive": int((~ok).sum()), "file": f, **bs,
                  "pool_row_sha": rows_sha(z["pool_row"]) if has else None,
                  "pool_row_set_sha": rows_sha(z["pool_row"], False) if has else None}
    if site == "ccin2p3":
        d = os.path.join(siteconf.SCRATCH, "zz_catcase_read_runs_" + A.RUNS["qn"])
        tg = sorted({re.match(r"s4bft_.+?_((?:v4|dc)_.+)_d\d_t\d+$", k).group(1) for k in json.load(open(FT_CELLS))})
        s2 = {}
        for p in tg:
            f = [x for x in glob.glob(os.path.join(d, "**", p + ".npz"), recursive=True) if ".prev_" not in x]
            s2[p] = rows_sha(np.load(f[0])["pool_row"], False) if len(f) == 1 else f"{len(f)} reads"
        out["step2_rows"] = s2
    print("S4BFT " + json.dumps(out))


DRAWN = ("v4_gg_httx", "v4_ddx_httx", "dc_ssx_zhh", "v4_ddx_hhwpwm", "v4_epem_hhvevex")
FT_DSIGMA = "zz_s4bft_dsigma"   # $SCRATCH/<this>/<sweep>/<probe>.npz: job_zero_shot_parent.sh, ZS_SAVE_PER_PARENT=1


def ft_dsigma_jobs():
    """step 10 (c): per (site, drawn target) the best trials' final models (sigma_stage) and the recipes they are read on:
    the target's own test pool (its 1e4 events, the m of data/s4bft_m_*.json again: the read's self-check) and, when its
    test pool is not MadEvent, step 2's dsigma pool (recipes/s4b_dsigma)"""
    out = {}
    for k, c in sorted(json.load(open(FT_CELLS)).items()):
        t = re.match(r"s4bft_.+?_((?:v4|dc)_.+)_d\d_t\d+$", k).group(1)
        if t in DRAWN:
            j = out.setdefault(f"{c['site']}/{t}", {"site": c["site"], "parents": [], "recipes":
                               [f"recipes/catalog_v4_datasaving_{t}.yaml"] + ([f"recipes/s4b_dsigma/{DSIGMA[t]}.yaml"] if t in DSIGMA else [])})
            j["parents"].append(os.path.join(c["run_dir"], "sigma_stage"))
            # the read m reproduces: the test split, its 1e4 events (zero_shot_parent's defaults are val, 2000)
            j["env"] = {"ZS_ARGS": "--split test --eval-subsample 10000", "ZS_SAVE": FT_DSIGMA, "ZS_SAVE_PER_PARENT": "1"}
    # the control (design-reviewer 2026-12-18): step 2's all-QN parent read by this path on its 4 dsigma pools
    out["ccin2p3/control"] = {"site": "ccin2p3", "parents": [f"runs/{A.RUNS['qn']}/sigma_stage"],
                              "recipes": [f"recipes/s4b_dsigma/{n}.yaml" for n in DSIGMA.values()],
                              "env": dict(out["ccin2p3/v4_gg_httx"]["env"])}
    return out


def read_momenta(zd):
    """a zero_shot_parent read zd (pool, pool_row) -> its events' momenta (N, n, 4), PDG ids (N, n) and sqrt(s_hat) of
    the incoming pair, in the read's event order"""
    from analysis.common.readers import split_pool
    src = np.load(str(zd["pool"]), mmap_mode="r")
    pr = np.asarray(zd["pool_row"])
    rows = np.asarray(src[np.sort(pr)])[np.argsort(np.argsort(pr))]
    mom, pdg, _ = split_pool(rows, (rows.shape[1] - 1) // 5)
    P = mom[:, 0] + mom[:, 1]
    return mom, pdg, np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0))


def load_cell_reads(d, t):
    """the step 10 (c) reads of drawn target t in directory d: {name: npz dict} for its own test pool and its dsigma
    pool; refuses (ValueError) a read not of the test split, with unequal t and q, empty, or an own pool not of the
    10000 events the cell's m was made on"""
    z = {n: dict(np.load(os.path.join(d, n + ".npz"))) for n in {t, DSIGMA.get(t, t)}}
    bad = [f"{n}: split {str(v['split'])}, {len(v['t'])} events, {len(v['q'])} predictions" for n, v in z.items()
           if str(v["split"]) != "test" or len(v["q"]) != len(v["t"]) or not len(v["t"])]
    if bad or len(z[t]["t"]) != 10000:
        raise ValueError("; ".join(bad) or f"own pool {len(z[t]['t'])} events, not 10000")
    return z


def _dsigma_hists(t, zd, rec, window=None):
    """dsigma histograms of read zd (t, q, pool, pool_row) of drawn target t on step 2's edges (rec: {(probe, sqrts):
    step 2 record}): per observable pred (sum of |M|^2_pred/|M|^2_true), pred_w2 (sum of its squares, the weighted
    count's variance), truth and whether it equals step 2's; with window (lo, hi) the share of events above hi"""
    mom, pdg, sh = read_momenta(zd)
    fin = pdg[0, 2:]
    if family_of_pdg(fin) != family(t):
        raise ValueError(f"PDG ids {fin.tolist()} are not of family {family(t)}")
    w = np.exp(np.asarray(zd["q"], float) - np.asarray(zd["t"], float))
    ee = DSIGMA.get(t, "").startswith("ee4_")
    hs = []
    for E in (np.unique(np.round(sh)) if ee else [None]):
        sel = np.round(sh) == E if ee else np.ones(len(sh), bool)
        s2 = rec.get((t, float(E) if ee else None))
        if s2 is None:   # an energy step 2 did not draw: listed, the other energies still read
            hs.append({"sqrts": float(E) if ee else None, "error": "no step 2 record"})
            continue
        obs = observables(mom[sel], fin, family(t))
        if not ee:
            obs = {"shat": sh[sel], **obs}
        h = {"sqrts": float(E) if ee else None, "n_dsigma": int(sel.sum()), "same_n_as_step2": int(sel.sum()) == s2["n_dsigma"]}
        if window:
            h["share_above_window"] = float(np.mean(sh[sel] > window[1]))
        for x, v in obs.items():
            e = np.asarray(s2[x][0]["edges"])
            v = edge_snap(v, e)
            tr = np.histogram(v, e)[0]
            h[x] = {"pred": np.histogram(v, e, weights=w[sel])[0].tolist(),
                    "pred_w2": np.histogram(v, e, weights=w[sel] ** 2)[0].tolist(), "truth": tr.tolist(),
                    "same_truth_as_step2": bool(np.array_equal(tr, s2[x][0]["truth"]))}
        hs.append(h)
    return hs


def edge_snap(v, e, rtol=1e-9):
    """step 2's outer edges are its extreme events (x.min(), x.max()): this read's value of the same event can differ
    in the last bits (the first read, 2026-12-18: d dbar -> t tbar H's largest y_H, y_t fell outside on 23 of 24
    cells), so a value within rtol of an outer edge is put on it"""
    v = np.asarray(v, float).copy()
    for b in (e[0], e[-1]):
        v[np.abs(v - b) <= rtol * max(abs(b), 1.0)] = b
    return v


def per_event_check(own, z, tol=1e-3, same_scale=False):
    """own: a zero_shot_parent read (t, q in ln|M|^2, pool_row); z: the cell's preds_test.npz (raw_truth, raw_pred in
    |M|^2, pool_row). The same test rows as a set, and per event |(q - t) - (ln raw_pred - ln raw_truth)| <= tol after
    aligning on pool_row (float32 at ln|M|^2 ~ 40 resolves ~4e-6); with same_scale (both sides from this read path, the
    control) also |t - ln raw_truth| <= tol, so a common per-event offset (other pool, other rows) fails.
    -> (ok, {max_d_ratio, offset_range, n})"""
    pa, pb = np.asarray(own["pool_row"]), np.asarray(z["pool_row"]).ravel()
    if len(pa) != len(pb) or not np.array_equal(np.sort(pa), np.sort(pb)):
        return False, {"error": "other test rows than preds_test.npz"}
    ia, ib = np.argsort(pa), np.argsort(pb)
    # the read's t, q carry the per-event physics factor ln F that preds_test.npz's raw values do not (the first read,
    # 2026-12-18: q - ln raw_pred = t - ln raw_truth to 1e-7, 20-47 per event): the ratio q - t is compared, and the
    # offset t - ln raw_truth is listed
    lq, lt = np.log(np.asarray(z["raw_pred"], float).ravel()[ib]), np.log(np.asarray(z["raw_truth"], float).ravel()[ib])
    q, t = np.asarray(own["q"], float)[ia], np.asarray(own["t"], float)[ia]
    dd = np.abs((q - t) - (lq - lt))
    r = {"max_d_ratio": float(np.nanmax(dd)), "offset_range": [float(np.min(t - lt)), float(np.max(t - lt))], "n": int(len(pa))}
    ok = r["max_d_ratio"] <= tol and (not same_scale or max(abs(x) for x in r["offset_range"]) <= tol)
    return bool(ok), r


def ft_dsigma_remote(site):
    """on `site`: per drawn cell, its read of the target's own test pool checked event by event against the cell's own
    preds_test.npz (per_event_check) and its dsigma histograms on step 2's edges (_dsigma_hists); a cell that fails a
    check carries "error" (the local reader stops on it, nothing is dropped); on ccin2p3 also the control: the all-QN
    parent read again by this path on step 2's 4 dsigma pools, event by event against step 2's own reads; prints one
    S4BFT_DSIGMA line"""
    import siteconf, yaml
    o = json.load(open(os.path.join(HERE, "data", "storyline4b.json")))
    rec = {(r["probe"], r.get("sqrts")): r for r in o["hists"]}
    cells = {k: v for k, v in json.load(open(FT_CELLS)).items() if v["site"] == site}
    out = {}
    for k in sorted(cells):
        t = re.match(r"s4bft_.+?_((?:v4|dc)_.+)_d\d_t\d+$", k).group(1)
        if t not in DRAWN:
            continue
        d = os.path.join(siteconf.SCRATCH, FT_DSIGMA, k)
        try:
            z = load_cell_reads(d, t)
            own = z[t]
            ok, chk = per_event_check(own, np.load(os.path.join(cells[k]["run_dir"], "sigma_stage", "preds_test.npz")))
            win = yaml.safe_load(open(os.path.join(ROOT, f"recipes/catalog_v4_datasaving_{t}.yaml")))["processes"][0]["sqrts"]
            r = {"m_own": float(np.median(np.abs(own["q"] - own["t"]))), "n_own": int(len(own["t"])), "check": chk,
                 "window": [float(x) for x in win] if t in DSIGMA else None,
                 # dc_ssx_zhh: its recipe's sqrts is the collider energy and its dsigma pool is its own test pool
                 "hists": _dsigma_hists(t, z[DSIGMA.get(t, t)], rec, win if t in DSIGMA else None)}
            if not ok:
                r["error"] = f"per-event check failed: {chk}"
        except (OSError, KeyError, ValueError) as e:   # listed by name, never dropped
            r = {"error": f"{type(e).__name__}: {e}"}
        out[k] = r
    if site == "ccin2p3":   # the control: this read path against step 2's reads of the same parent on the same pools
        ctl = {}
        for t, n in DSIGMA.items():
            try:
                a_ = dict(np.load(os.path.join(siteconf.SCRATCH, FT_DSIGMA, A.RUNS["qn"], n + ".npz")))
                f = [x for x in glob.glob(os.path.join(siteconf.SCRATCH, "zz_s4b_dsigma_" + A.RUNS["qn"], "**", n + ".npz"),
                                          recursive=True) if ".prev_" not in x]
                if len(f) != 1:
                    raise IndexError(f"{len(f)} step 2 reads of {n}")
                b_ = dict(np.load(f[0]))
                # step 2 read the same sigma_stage (its log, FA-ccin2p3-fb3a0415: parent .../catcase_v4_qn_large_s42/sigma_stage)
                ok, chk = per_event_check(a_, {"pool_row": b_["pool_row"], "raw_pred": np.exp(np.asarray(b_["q"], float)),
                                               "raw_truth": np.exp(np.asarray(b_["t"], float))}, same_scale=True)
                ctl[n] = dict(chk, ok=ok)
            except (OSError, KeyError, IndexError) as e:
                ctl[n] = {"error": f"{type(e).__name__}: {e}"}
        out["control"] = ctl
    print("S4BFT_DSIGMA " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "draw", "selftest", "remote", "ft_cells", "ft_remote", "ft_dsigma_jobs",
                                    "ft_dsigma_remote"])
    ap.add_argument("--ablation", default=os.path.join(ROOT, "analysis/qn_embedding/out/ablation_selfcheck.json"),
                    help="qn_embedding's read of the controls: the groups' probe lists (and the QN m that picks the drawn probes)")
    ap.add_argument("--as", dest="alias", action="append", default=[], metavar="ARM=RUN")
    ap.add_argument("--out", default="storyline4b")
    ap.add_argument("--runs")
    ap.add_argument("--probes")
    ap.add_argument("--print-cmd", action="store_true", help="read: print the remote command and stop")
    ap.add_argument("--site", help="ft_remote: the site whose cells are read")
    ap.add_argument("--from-out", help="read: take the remote result from this saved job output")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "remote":
        return remote(a.runs, a.probes)
    if a.cmd == "ft_cells":
        return print(len(ft_cells()), "cells ->", FT_CELLS)
    if a.cmd == "ft_remote":
        return ft_remote(a.site)
    if a.cmd == "ft_dsigma_jobs":
        return print(json.dumps(ft_dsigma_jobs(), indent=1))
    if a.cmd == "ft_dsigma_remote":
        return ft_dsigma_remote(a.site)
    path = os.path.join(HERE, "data", a.out + ".json")
    if a.cmd == "read":
        from analysis.common.readers import site_python
        ab = json.load(open(a.ablation))
        fam0, grp = family_probes(ab["per_probe"])
        runs = dict({k: A.RUNS[k] for k in ARMS6}, **dict(kv.split("=", 1) for kv in a.alias))
        allp = sorted(p for f in fam0 for p in fam0[f]["qn"])
        drawp = [p for p in NAMED if p in allp] + pick_by_m(fam0["multih"]["qn"])
        src = ("import sys; sys.path.insert(0, 'analysis/extrap_explain'); import storyline4b as S; "
               "S.remote(sys.argv[1], sys.argv[2])")
        args = ["'" + json.dumps(runs) + "'", "'" + json.dumps({"all": allp, "draw": drawp}) + "'"]
        if a.print_cmd:   # the remote command, to submit as a registered CPU job (site run --job --item)
            import base64   # base64: no quote or space for a shell to strip or split
            b = [base64.b64encode(json.dumps(x).encode()).decode() for x in (runs, {"all": allp, "draw": drawp})]
            return print("python analysis/extrap_explain/storyline4b.py remote --runs " + b[0] + " --probes " + b[1])
        if a.from_out:   # that job's saved output (site logs / ccj_results)
            o = json.loads(next(l for l in open(a.from_out) if l.startswith("S4B ")).split(" ", 1)[1])
        else:
            o = site_python(src, args, "S4B", timeout=600, job_timeout=3600)
        fam = {f: {r: {p: o["whole"][p][r] for p in fam0[f]["qn"]} for r in runs} for f in fam0}
        o.update(ablation=os.path.relpath(a.ablation, ROOT), families=fam, groups=grp, draw=drawp,
                 result=analyse(fam, grp, o["thirds"]))
        json.dump(o, open(path, "w"), indent=0)
        print("->", path)
    o = json.load(open(path))
    report(o["result"])
    ratio_summary(o)
    draw(o, a.out)


if __name__ == "__main__":
    main()

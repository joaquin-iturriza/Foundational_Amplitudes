"""Do the per-process mean and spread of the target become predictable once the physics factors are removed (Joaquin
2026-11-30: "do the mean and the standard deviation of the resulting distributions become more predictable? ... Could
we make work a per process preprocessing after taking out R ... perhaps a simple global preprocessing becomes possible
after the adimentionalization?"). Builds on D81's statistics predictor on Daniel's catalog
(analysis/catalog_daniel/stats_net.py, its fit_predict and scores), here on catalog_v4 and per target.

Per catalog_v4 training tree (recipes/catalog_v4_base_train.yaml, learned_power.procs("train")), on its validation pool
(<= N_READ events), the targets of target_hists.py (D663 names):
    plain    no preprocessing                 ln|M|^2
    emis     eikonal and couplings removed     ln|M|^2 + sum_k ln q_k^2 - q ln(4 pi alpha_s)
    hybrid   mass dimension removed            ln|M|^2 + (N-4) ln s_hat - q ln(4 pi alpha_s)
    suprio   R as in eq. 3                     hybrid - ln(N_c^(1+n_g) R)   (R = 1 without colour)
    dipole   Maitre                            ln|M|^2 - ln sum_t D_t (unit coefficients; events without a term keep ln|M|^2)
and per target mu_p (mean), sigma_p (std), the 16-84% half-width. Generation settings of the pool ("run card"): our
v4 sampler writes no MadEvent banner, so they are read from what sets them: the sqrt(s_hat) window of the pool's file
name (log-uniform draw) and mg5_pipeline_final.V4_CUTS of its beam (pT, |cos theta| or eta, Delta R, pair mass).
    site run --job --item preproc_settle ccin2p3 FA -- python analysis/preproc_settle/target_stats.py collect --part i/k
        (one CPU each; the same call again prints the TSTAT lines)
    python analysis/preproc_settle/target_stats.py read <the parts' outputs>     -> data/target_stats.json
    .venv-driver/bin/python analysis/preproc_settle/target_stats.py fig          -> figs/target_stats_{global,predict}
"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
N_READ = 10000
TARGETS = ("plain", "emis", "hybrid", "suprio", "dipole")
NAMES = {"plain": "no preprocessing", "emis": "eikonal and couplings removed", "hybrid": "mass dimension removed",
         "suprio": "$R$ as in eq. 3", "dipole": "Maitre"}
OUT = os.path.join(HERE, "data", "target_stats.json")


RUNCARD = ("ebeam1", "ptj", "ptb", "pta", "ptl", "etaj", "etab", "etaa", "etal", "drjj", "drbb", "draa", "drll", "mmjj",
           "mmbb", "mmll", "dynamical_scale_choice")


def banner_card(f, name):
    """The MadEvent run card's generation settings of a default-sampled (hd_) pool, from the banner kept next to its
    pool directory (mg5_pipeline_final, lhe_pp), parsed as short_run_bias does; None for our own v4 sampler's pools"""
    import glob
    from analysis.catalog_v4.short_run_bias import _section
    b = sorted(glob.glob(os.path.join(os.path.dirname(f), f"*{name}*banner*")) +
               glob.glob(os.path.join(os.path.dirname(os.path.dirname(f)), f"*{name}*banner*")))
    if not b:
        return None
    out = {}
    for l in _section(open(b[0], errors="replace").read(), "MGRunCard").splitlines():
        m = re.match(r"\s*([-+0-9.eEdD]+)\s*=\s*(\w+)", l.split("!")[0])
        if m and m.group(2) in RUNCARD:
            out[m.group(2)] = float(m.group(1).replace("d", "e").replace("D", "e"))
    return out


def one(s, p):
    import mg5_pipeline_final as mg
    from analysis.common.readers import find_pool
    from analysis.preproc_settle.learned_power import load, merged_antenna, other_arms
    name = p["name"]
    r = load(p, N_READ, alphas=True)   # None: no pool, or a signed / non-finite one
    if r is None:
        return {"set": s, "name": name, "skip": "no pool or signed"}
    P, pdg, lm, al = r
    N = P.shape[1]
    q = P[:, 0] + P[:, 1]
    ls = np.log(np.abs(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)))
    S = lm + (N - 4) * ls - merged_antenna(name, P, pdg)   # Suprio's target before the couplings; other_arms takes them off
    T = other_arms(name, P, pdg, lm, ls, al, {"suprio": S, "learned": S, "learned_kept": S})   # learned_power's definitions
    T = {"plain": lm, "emis": T["emis"], "hybrid": T["hybrid"], "suprio": T["suprio"], "dipole": T.get("dipole", lm)}
    pc = mg.PROCESSES.get(name) or mg.PROCESSES.get(name.split("__")[0]) or p
    o = [int(v) for v in mg.order_vector(pc)]
    f = find_pool(name, p.get("sqrts"), any_window=True)
    w = re.search(r"_(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)GeV", os.path.basename(f))
    hw = lambda v: float(np.subtract(*np.quantile(v, [0.84, 0.16])) / 2)   # noqa: E731
    return {"set": s, "name": name, "pool": os.path.basename(f), "n": len(lm), "N": N, "pdgs": pdg, "orders": o,
            "window": [float(w.group(1)), float(w.group(2))] if w else None,
            "beam": "ee" if abs(pdg[0]) in (11, 13) else "hadronic", "card": banner_card(f, name),
            "dipole_terms": "dipole" in T and T["dipole"] is not lm,
            "stats": {k: {"mu": float(v.mean()), "sd": float(v.std()), "hw": hw(v)} for k, v in T.items()}}


SETS = ("train", "H1", "H2", "H2p5", "H3", "H6", "H7c", "H7E", "hd")   # learned_power's sets plus the default-sampled held-out trees


def collect(part):
    import yaml
    from analysis.preproc_settle.learned_power import procs
    hd = [p for p in yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_heldout_default_test.yaml")))["processes"]
          if "_nlo" not in p["name"] and "_loop" not in p["name"]]
    i, k = map(int, part.split("/"))
    for s, p in [(s, p) for s in SETS for p in (hd if s == "hd" else procs(s))][i::k]:
        try:
            r = one(s, p)
        except Exception as e:   # a process that breaks is listed, never dropped silently
            r = {"set": s, "name": p["name"], "skip": repr(e)[:300]}
        print("TSTAT " + json.dumps(r), flush=True)


def read(paths):
    rows = {}
    for f in paths:
        for l in open(f):
            if l.startswith("TSTAT "):
                r = json.loads(l[6:]); rows[r["set"] + "|" + r["name"]] = r
    json.dump(rows, open(OUT, "w"))
    print("->", OUT, len(rows), "processes,", sum("skip" in r for r in rows.values()), "skipped")


KINDS = {21: "g", 22: "a", 23: "Z", 24: "W", 25: "H", 6: "t", 5: "b", 11: "l", 13: "l", 15: "l", 12: "v", 14: "v", 16: "v"}
KINDS.update({q: "q" for q in (1, 2, 3, 4)}); KINDS[5000000] = "b"   # catalog_v4's massless b species
KL = ["g", "q", "b", "t", "a", "Z", "W", "H", "l", "v"]


def feats(r, runcard):
    """D81's physics features (N, coupling powers, the count of each kind of particle incoming and outgoing) from the
    pool's PDG ids; with runcard, the generation settings: ln of the sqrt(s_hat) window's edges (a default-sampled
    pool: its beams' sqrt(s) for both), the cuts (pT, eta_max, Delta R, pair mass: V4_CUTS of the beam for our sampler,
    the banner's ptj, etaj, drjj, mmjj for MadEvent) and which generator sampled it."""
    import mg5_pipeline_final as mg
    ini, fin = r["pdgs"][:2], r["pdgs"][2:]
    f = [r["N"], r["orders"][2], r["orders"][3]]
    f += [sum(KINDS.get(abs(p)) == k for p in ini) for k in KL] + [sum(KINDS.get(abs(p)) == k for p in fin) for k in KL]
    if runcard:
        c = r["card"]
        if c:
            e = np.log(2 * c.get("ebeam1", np.nan))
            f += [e, e, c.get("ptj", 0.0), c.get("etaj", -1.0), c.get("drjj", 0.0), c.get("mmjj", 0.0), 1.0]
        else:
            v = mg.V4_CUTS[r["beam"]]
            f += list(np.log(r["window"])) + [v["pt_min"], float(np.arctanh(v["cos_max"])), v["dr_min"], v["m_min"], 0.0]
    return np.array(f, float)


def usable(r):
    return "skip" not in r and (r.get("window") or r.get("card"))


def fig():
    import matplotlib.pyplot as plt
    from sklearn.model_selection import GroupKFold
    import plot_style as ps
    from analysis.catalog_daniel.stats_net import fit_predict, scores
    from analysis.catalog_v4.mixture_ab import class_of
    allr = list(json.load(open(OUT)).values())
    rows = [r for r in allr if usable(r) and r["set"] == "train"]
    ho = [r for r in allr if usable(r) and r["set"] != "train"]
    allr_u = rows + ho
    cls = class_of()
    groups = np.array([cls(r["name"].split("__")[0]) for r in allr_u])   # a process and its __E20 / mass twin in one fold
    col = {"plain": ps.C.blue, "emis": ps.C.vermillion, "hybrid": ps.C.orange, "suprio": ps.C.green, "dipole": ps.C.sky}
    summ = {"n_processes": len(rows), "n_heldout": len(ho), "n_classes": len(set(groups)), "targets": {},
            "dropped": [(r["set"], r["name"], r.get("skip", "no window or banner")) for r in allr if not usable(r)]}
    print("rows: %d training, %d held out, %d dropped" % (len(rows), len(ho), len(summ["dropped"])))
    # (a) one global standardization: spread of mu_p across processes against the typical sigma_p
    fig_, ax = ps.figure(1, 1)
    for t in TARGETS:
        mu = np.array([r["stats"][t]["mu"] for r in rows]); sd = np.array([r["stats"][t]["sd"] for r in rows])
        gm = np.average(mu, weights=[r["n"] for r in rows])   # the pooled mean of a global standardization
        s = {"sd_of_mu": float(mu.std()), "median_sd": float(np.median(sd)),
             "offset_over_sigma_median": float(np.median(np.abs(mu - gm) / sd)),   # |mu_p - pooled mean| / sigma_p
             "offset_over_sigma_q90": float(np.quantile(np.abs(mu - gm) / sd, 0.9)),
             "sd_of_ln_sigma": float(np.log(sd).std())}
        summ["targets"][t] = s
        ax.scatter(s["median_sd"], s["sd_of_mu"], color=col[t], s=40, label=NAMES[t], zorder=3)
    lim = max(max(v["sd_of_mu"], v["median_sd"]) for v in summ["targets"].values()) * 1.15
    ax.plot([0, lim], [0, lim], color=ps.C.grey, ls="--", lw=1, label="equal")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(r"median over processes of $\sigma_p$"); ax.set_ylabel(r"standard deviation over processes of $\mu_p$")
    ps.legend(ax, "upper left", fontsize=7.5)
    ps.save(fig_, os.path.join(HERE, "figs", "target_stats_global")); plt.close(fig_)
    # (b) D81's predictor refitted per target, cross-fitted by relabelling class, with and without the run card
    fig_, axs = ps.figure(1, 2); axs = np.ravel(axs)
    for j, rc in enumerate((False, True)):
        ur = rows + ho   # cross-fitted over every set, so the energy axis and the MadEvent pools vary the run card
        X = np.array([feats(r, rc) for r in ur]); sets = np.array([r["set"] for r in ur])
        for t in TARGETS:
            y = np.array([[r["stats"][t]["mu"], np.log(r["stats"][t]["sd"])] for r in ur])
            for m in ("shared", "affine_N", "phys_lin", "phys_gbr"):
                if rc and m in ("shared", "affine_N"):
                    continue   # no features: the run card changes nothing
                cf = np.zeros_like(y)
                for a, b in GroupKFold(n_splits=5).split(X, y, groups):
                    cf[b] = fit_predict(m, X[a], y[a], X[b])
                lv, sp = scores(cf, y)
                sel = {"": np.ones(len(ur), bool), "_heldout": np.isin(sets, ["H7E", "hd"]),
                       **{"_set_" + k: sets == k for k in sorted(set(sets))}}   # _heldout: the rows whose generation differs
                for tag, (lvl, spr) in ((k, (lv[v], sp[v])) for k, v in sel.items() if v.any()):
                    summ["targets"][t][f"{m}{'_runcard' if rc else ''}{tag}"] = {
                        "level_median": float(np.median(lvl)), "level_q90": float(np.quantile(lvl, 0.9)),
                        "spread_median": float(np.median(spr)), "spread_q10": float(np.quantile(spr, 0.1)),
                        "spread_q90": float(np.quantile(spr, 0.9))}
    x = np.arange(len(TARGETS))
    for i, (key, yl) in enumerate((("level_median", r"median level error $(\hat\mu_p-\mu_p)^2/\sigma_p^2$"),
                                   ("spread", r"spread ratio $\hat\sigma_p/\sigma_p$, median and 10-90%"))):
        for d, (m, lab, c, mk) in enumerate((("shared", "one shared", ps.C.grey, "s"),
                                             ("affine_N", r"linear in $N$", ps.C.purple, "D"),
                                             ("phys_gbr", "ridge + trees", ps.C.vermillion, "o"),
                                             ("phys_gbr_runcard", "ridge + trees, run card", ps.C.blue, "^"))):
            xs = x + (d - 1.5) * 0.15
            if i == 0:
                axs[i].scatter(xs, [summ["targets"][t][m]["level_median"] for t in TARGETS], color=c, marker=mk,
                               label=lab, zorder=3)
                axs[i].scatter(xs, [summ["targets"][t][m + "_heldout"]["level_median"] for t in TARGETS],
                               facecolors="none", edgecolors=c, marker=mk, zorder=3)   # open: the energy axis and the MadEvent pools
            else:
                v = [summ["targets"][t][m] for t in TARGETS]
                med = np.array([s["spread_median"] for s in v])
                axs[i].errorbar(xs, med, yerr=[med - [s["spread_q10"] for s in v], [s["spread_q90"] for s in v] - med],
                                color=c, marker=mk, ls="none", capsize=2)
        axs[i].set_yscale("log"); axs[i].set_ylabel(yl)
        axs[i].set_xticks(x); axs[i].set_xticklabels(["no\npre-\nprocessing", "eikonal\nand\ncouplings\nremoved",
                                    "mass\ndimension\nremoved", "$R$ as in\neq. 3", "Maitre"], fontsize=7)   # TARGETS order
    axs[1].axhline(1, color=ps.C.grey, lw=1, ls=":")
    axs[0].scatter([], [], facecolors="none", edgecolors=ps.C.grey, marker="o", label="open: 20 TeV and MadEvent pools")
    ps.legend(axs[0], "upper right", fontsize=7.5)
    ps.save(fig_, os.path.join(HERE, "figs", "target_stats_predict")); plt.close(fig_)
    json.dump(summ, open(os.path.join(HERE, "data", "target_stats_summary.json"), "w"), indent=1)
    print("TSTATS " + json.dumps(summ))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect":
        collect(sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "0/1")
    elif c == "read":
        read(sys.argv[2:])
    else:
        fig()

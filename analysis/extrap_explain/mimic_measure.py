#!/usr/bin/env python3
"""extrap_explain step 3, Joaquin 2026-12-07 17:22: "pick a measure of how close the kinematic distributions are to each
other, to find from the pretraining datasets the closest process to a given held out process and see if indeed the
zero shot distribution copies it? Find the closest true_target vs true_pretraining match, and the closest pred_target vs
true_pretraining match".

Network: our catalogue's pretraining (recipes/catalog_v4_train.yaml), quantum numbers and PDG ids, seed 42, zero-shot on
the six held-out groups of analysis/catalog_case/interp_read.py (data/interp_read.json per_probe: the same probes as the
PID-vs-QN figures), each probe's test pool as tools/zero_shot_parent.py read it (<probe>.npz: t, q, logF, pool, pool_row).
Candidates: every pretraining process (alpha_s variants, recipe entries with `base`, are the same process and are left
out), its validation pool, same number of final particles and same order (tree or one loop) as the probe.

Measure: the energy distance (Szekely-Rizzo; U-statistic) between two samples of events, each event a point
    z = (sum m_f / sqrt(s), ln y_min, ln t_min, ln|M|^2 - median),
y_min = min over final pairs of 2 p_i.p_j / s, t_min = min over beam-final pairs of 2 p_a.p_i / s (s = (p_a + p_b)^2):
the three dimensionless variables of the regions where amplitudes differ (threshold, collinear/soft, forward), and the
amplitude itself, with its level removed (only the shape over phase space is kinematic). Each coordinate is divided by
its standard deviation over all candidates' events of the class (multiplicity, order). The pools are not dsigma samples
(the catalogue's mixture sampler, density not stored), so the distribution compared is that of (kinematics, |M|^2 shape)
over each pool's events: truth z uses t, prediction z uses q at the same events. Zero when the two are equal, no binning.
Per probe: the closest candidate to the truth (P_true) and to each arm's prediction (P_pred); E(pred, truth); E(pred,
P_true); the noise floor E between two disjoint subsamples of the probe's truth.

    python analysis/extrap_explain/mimic_measure.py compute --group G --reads v4_qn=DIR --reads v4_pid=DIR  (site, CPU)
        -> $SCRATCH/mimic_measure_<G>.json
    python analysis/extrap_explain/mimic_measure.py draw    (local) data/mimic_measure_<G>.json -> figs/mimic_measure_<G>
        (a tools/plot.py metric spec per group)
    python analysis/extrap_explain/mimic_measure.py selftest
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

N_EV = 1000          # events per sample: cdist of 1000 x 1000 in 4 dims ~10 ms; ~370 probes x 3 x ~300 candidates
SEED = 0
ARMS = {"v4_qn": ("quantum numbers", "blue", "o"), "v4_pid": ("PDG ids", "orange", "s")}
GROUP_LABEL = {"interp": "Daniel's relabels", "dan_new": "Daniel's new processes", "legs": "more legs",
               "loop": "one loop", "hard": "hard regions", "newcomb": "new combinations"}


def feats(mom, logm):
    """(N, 4) event coordinates: sum m_f / sqrt(s), ln y_min, ln t_min, ln|M|^2 - median; mom (N, n, 4) beams first"""
    m = mom.astype(np.float64)
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    s = dot(m[:, 0] + m[:, 1], m[:, 0] + m[:, 1])
    n = m.shape[1]
    mf = np.sqrt(np.clip(dot(m[:, 2:], m[:, 2:]), 0, None)).sum(1)
    ff = [2 * dot(m[:, i], m[:, j]) / s for i in range(2, n) for j in range(i + 1, n)]
    bf = [2 * dot(m[:, a], m[:, i]) / s for a in (0, 1) for i in range(2, n)]
    lnc = lambda v: np.log(np.clip(np.min(v, 0), 1e-12, None))
    return np.stack([mf / np.sqrt(s), lnc(ff), lnc(bf), logm - np.median(logm)], 1)


def self_term(a):
    from scipy.spatial.distance import pdist
    return 2 * pdist(a).sum() / (len(a) * (len(a) - 1))


def edist(x, y, sxx=None, syy=None):
    """U-statistic energy distance 2 E|X-Y| - E|X-X'| - E|Y-Y'| (self terms over i != j)"""
    from scipy.spatial.distance import cdist
    sxx = self_term(x) if sxx is None else sxx
    syy = self_term(y) if syy is None else syy
    return float(2 * cdist(x, y).mean() - sxx - syy)


def load_rows(path, rows=None, n=N_EV, rng=None):
    a = np.load(path, mmap_mode="r")
    if rows is None:
        rows = np.sort(rng.choice(len(a), min(n, len(a)), replace=False))
    r = np.asarray(a[np.asarray(rows)])
    npart = (r.shape[1] - 1) // 5
    return r[:, :4 * npart].reshape(-1, npart, 4), r[:, -1], npart


def candidates(recipe):
    import yaml
    return [(p["name"], tuple(p["sqrts"])) for p in yaml.safe_load(open(recipe))["processes"] if "base" not in p]


def is_loop(name):
    return name.endswith("_nlo")


def ckey(k):
    return f"{k[0]}_{'loop' if k[1] else 'tree'}"


def compute(a):
    from analysis.common.readers import find_pool
    rng = np.random.default_rng(SEED)
    probes = sorted(json.load(open(os.path.join(ROOT, "analysis/catalog_case/data/interp_read.json")))
                    ["per_probe"][a.group]["v4_qn"])
    reads = dict(r.split("=", 1) for r in a.reads)
    # every probe's npz per arm (the read folders hold one subfolder per probe set; .prev_* are superseded reads)
    npz = {arm: {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(d, "*", "*.npz")) if ".prev" not in f}
           for arm, d in reads.items()}
    cand, dropped, missing = {}, {}, []
    for name, sq in candidates(os.path.join(ROOT, "recipes/catalog_v4_train.yaml")):
        p = find_pool(name, sq, role="val")
        if p is None:
            missing.append(name)
            continue
        mom, amp, npart = load_rows(p, rng=rng)
        ok = amp > 0                       # ln|M|^2 needs |M|^2 > 0 (one-loop pools carry a few <= 0 events)
        if (~ok).any():
            dropped[name] = int((~ok).sum())
        cand.setdefault((npart, is_loop(name)), []).append((name, feats(mom[ok], np.log(amp[ok]))))
    out = {"group": a.group, "n_ev": N_EV, "reads": reads, "missing_candidate_pools": missing,
           "candidate_events_dropped_nonpositive": dropped, "classes": {}, "probes": {}}
    scale, selfc = {}, {}
    for k, lst in cand.items():
        scale[k] = np.concatenate([z for _, z in lst]).std(0)
        selfc[k] = [self_term(z / scale[k]) for _, z in lst]
        out["classes"][ckey(k)] = {"n_candidates": len(lst), "scale": scale[k].tolist()}
    out["candidate_names"] = {ckey(k): [n for n, _ in v] for k, v in cand.items()}
    for pr in probes:
        if any(pr not in npz[arm] for arm in reads):
            out["probes"][pr] = {"error": "no read for an arm"}
            continue
        z0 = np.load(npz[next(iter(reads))][pr])
        pool, prow = str(z0["pool"]), np.asarray(z0["pool_row"])
        sel = rng.permutation(len(prow))[:2 * N_EV]
        A, B = np.sort(sel[:N_EV]), np.sort(sel[N_EV:])           # two disjoint subsamples: the noise floor
        mom, amp, npart = load_rows(pool, rows=prow[A])
        momB, _, _ = load_rows(pool, rows=prow[B])
        k = (npart, is_loop(pr))
        if k not in cand:
            out["probes"][pr] = {"error": f"no candidate of class {ckey(k)}"}
            continue
        sc, names = scale[k], out["candidate_names"][ckey(k)]
        logF = np.asarray(z0["logF"]) if len(z0["logF"]) else np.zeros(len(prow))
        t = np.asarray(z0["t"], np.float64) - logF
        rec = {"class": ckey(k), "n_events": len(prow), "pool": pool,
               # the read's truth against the pool's |M|^2 at pool_row (float32 rounding of values ~10-50: ~1e-5)
               "align_max": float(np.max(np.abs(t[A] - np.log(np.abs(amp)))))}
        zt, ztB = feats(mom, t[A]) / sc, feats(momB, t[B]) / sc
        st = self_term(zt)
        rec["noise"] = edist(zt, ztB, st)
        rec["true"] = [edist(zt, zc / sc, st, selfc[k][i]) for i, (_, zc) in enumerate(cand[k])]
        it = int(np.argmin(rec["true"]))
        rec["P_true"] = names[it]
        if "__" in pr and pr.split("__")[0] in names:   # a hard-region probe: its own process at a new energy or cut
            rec["base_rank"] = int(np.argsort(np.argsort(rec["true"]))[names.index(pr.split("__")[0])])
        for arm in reads:
            za = np.load(npz[arm][pr])
            assert np.array_equal(np.asarray(za["pool_row"]), prow), f"{pr}: arms read different events"
            q = np.asarray(za["q"], np.float64) - logF
            zq = feats(mom, q[A]) / sc
            sq_ = self_term(zq)
            d = [edist(zq, zc / sc, sq_, selfc[k][i]) for i, (_, zc) in enumerate(cand[k])]
            ip = int(np.argmin(d))
            rec[arm] = {"cand": d, "P_pred": names[ip], "E_pred_truth": edist(zq, zt, sq_, st),
                        "E_pred_Ptrue": d[it], "E_pred_Ppred": d[ip], "med_abs_err": float(np.median(np.abs(q - t)))}
        out["probes"][pr] = rec
        print(f"{pr}: P_true {rec['P_true']} " + " ".join(f"{arm} {rec[arm]['P_pred']}" for arm in reads), flush=True)
    dst = os.path.join(os.environ.get("SCRATCH", "."), f"mimic_measure_{a.group}.json")
    json.dump(out, open(dst, "w"))
    print("MIMIC_MEASURE_DONE", dst)


def spec(d, g):
    """tools/plot.py metric spec: per probe E(pred, P_pred) against E(pred, true), filled when P_pred = P_true"""
    P = {k: v for k, v in d["probes"].items() if "error" not in v}
    arms, recs, allv = {}, [], []
    for arm, (lab, c, mk) in ARMS.items():
        for same, tag in ((True, "="), (False, r"\neq")):
            key = f"{arm}_{'same' if same else 'other'}"
            arms[key] = {"label": f"{lab}, $P_{{\\rm pred}} {tag} P_{{\\rm true}}$", "color": c, "marker": mk,
                         "line": "", "open": not same}
            for v in P.values():
                if (v[arm]["P_pred"] == v["P_true"]) == same:
                    recs.append({"arm": key, "x": v[arm]["E_pred_truth"], "y": v[arm]["E_pred_Ppred"]})
                    allv += [recs[-1]["x"], recs[-1]["y"]]
    v = np.array(allv)
    lo, hi = float(v[v > 0].min() / 1.5), float(v.max() * 1.5)
    arms["diag"] = {"label": "$y = x$", "color": "grey", "marker": None, "line": "--"}
    recs += [{"arm": "diag", "x": lo, "y": lo}, {"arm": "diag", "x": hi, "y": hi}]
    return {"kind": "metric", "out": f"analysis/extrap_explain/figs/mimic_measure_{g}", "records": recs, "arms": arms,
            "xscale": "log", "yscale": "log", "xlim": [lo, hi], "ylim": [lo, hi],
            "xlabel": r"$E(\mathrm{pred}, \mathrm{true})$", "ylabel": r"$E(\mathrm{pred}, P_{\rm pred})$",
            "legend": "upper left"}


def summary(d):
    """per arm: probes, P_pred = P_true, below y = x (E(pred, P_pred) < E(pred, true)), below beyond the noise,
    Spearman of E(pred, true) with med|q - t|; hard-region base ranks"""
    from scipy.stats import spearmanr
    P = [v for v in d["probes"].values() if "error" not in v]
    out = {"n": len(P), "errors": {k: v["error"] for k, v in d["probes"].items() if "error" in v},
           "align_max": max(v["align_max"] for v in P), "noise_median": float(np.median([v["noise"] for v in P])),
           "base_ranks": [v["base_rank"] for v in P if "base_rank" in v]}
    for arm in ARMS:
        e, ep = np.array([v[arm]["E_pred_truth"] for v in P]), np.array([v[arm]["E_pred_Ppred"] for v in P])
        nz = np.array([v["noise"] for v in P])
        out[arm] = {"same": sum(v[arm]["P_pred"] == v["P_true"] for v in P), "below": int((ep < e).sum()),
                    "below_beyond_noise": int((e - ep > nz).sum()),
                    "spearman_E_err": float(spearmanr(e, [v[arm]["med_abs_err"] for v in P])[0])}
    return out


def draw(a):
    for g in GROUP_LABEL:
        f = os.path.join(HERE, "data", f"mimic_measure_{g}.json")
        if not os.path.exists(f):
            continue
        print(g, json.dumps(summary(json.load(open(f)))))
        sp = os.path.join(HERE, "figs", f"mimic_measure_{g}.spec.json")
        json.dump(spec(json.load(open(f)), g), open(sp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)


def selftest():
    rng = np.random.default_rng(1)
    x, y, z = rng.normal(size=(800, 4)), rng.normal(size=(800, 4)), rng.normal(0.5, 1, size=(800, 4))
    assert abs(edist(x, y)) < 0.05 and edist(x, z) > 0.2, (edist(x, y), edist(x, z))
    # a massless 2->2 event at s = 4, final pair back to back at 90 degrees: y_min = 1, t_min = 1/2, threshold 0
    p = np.array([[[1, 0, 0, 1], [1, 0, 0, -1], [1, 1, 0, 0], [1, -1, 0, 0]]], float)
    f = feats(np.repeat(p, 3, 0), np.array([0.0, 1.0, 2.0]))
    assert np.allclose(f[0, :3], [0, 0, np.log(0.5)]) and np.allclose(f[:, 3], [-1, 0, 1]), f
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("compute", "draw", "selftest"))
    ap.add_argument("--group", choices=list(GROUP_LABEL))
    ap.add_argument("--reads", action="append", default=[])
    a = ap.parse_args()
    {"compute": compute, "draw": draw, "selftest": lambda a: selftest()}[a.mode](a)

#!/usr/bin/env python3
"""extrap_explain step 3, Joaquin 2026-12-07 17:22: "pick a measure of how close the kinematic distributions are to each
other, to find from the pretraining datasets the closest process to a given held out process and see if indeed the
zero shot distribution copies it? Find the closest true_target vs true_pretraining match, and the closest pred_target vs
true_pretraining match".

Network: our catalogue's pretraining (recipes/catalog_v4_train.yaml), quantum numbers and PDG ids, seed 42, zero-shot on
the six held-out groups of analysis/catalog_case/interp_read.py (data/interp_read.json per_probe: the same probes as the
PID-vs-QN figures), each probe's test pool as tools/zero_shot_parent.py read it (<probe>.npz: t, q, logF, pool, pool_row).
Candidates: every pretraining process (recipe entries with `base`, alpha_s and heavy-quark variants of a process, are
left out), its validation pool, same number of final particles and same order (tree or one loop) as the probe.

Measure (design review 2026-12-07: a distance between event samples is decided by each pool's sampler, which the
network cannot move, so the amplitude is compared at matched kinematics). On a common phase-space measure two kinematic
distributions differ only through |M|^2, dsigma_A/dsigma_B = |M_A|^2/|M_B|^2. So for each probe, at its own events x_i:
    D(A, B) = median_i |g_i - median(g)|,  g_i = f_A(x_i) - f_B(x_i),
the repo's shape error (level removed) between two amplitude shapes f = ln(|M|^2 s^(n-2)) (dimensionless, n final
particles), each the mean over the k = 16 nearest events of its sample in x = (sum m_f/sqrt(s), ln y_min, ln t_min)
(y_min = min final-pair 2 p_i.p_j/s, t_min = min beam-final 2 p_a.p_i/s: threshold, collinear/soft, forward; each over
its std across the class's candidate events). A = the probe's truth (t) or prediction (q), fitted on 4000 of its events
disjoint from the 1000 evaluation events; B = a pretraining process fitted on 4000 of its validation events. P_true =
argmin_P D(true, P), P_pred = argmin_P D(pred, P); D(pred, true) is the network's own shape error after the same
projection. Noise floor: D between the truth fitted on two disjoint 4000-event halves. Coverage: the median distance from
the evaluation events to their nearest candidate event (x units). Positive control ('copy'): a pseudo-prediction equal
to the second-closest candidate's shape at the probe's events must find that candidate and fall below y = x.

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

N_EVAL, N_FIT, K = 1000, 4000, 16
SEED = 0
ARMS = {"v4_qn": ("quantum numbers", "blue", "o"), "v4_pid": ("PDG ids", "orange", "s")}
GROUP_LABEL = {"interp": "Daniel's relabels", "dan_new": "Daniel's new processes", "legs": "more legs",
               "loop": "one loop", "hard": "hard regions", "newcomb": "new combinations"}


def kin(mom):
    """(N, 3): sum m_f / sqrt(s), ln y_min, ln t_min; and s; mom (N, n, 4) beams first"""
    m = mom.astype(np.float64)
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    s = dot(m[:, 0] + m[:, 1], m[:, 0] + m[:, 1])
    n = m.shape[1]
    mf = np.sqrt(np.clip(dot(m[:, 2:], m[:, 2:]), 0, None)).sum(1)
    ff = [2 * dot(m[:, i], m[:, j]) / s for i in range(2, n) for j in range(i + 1, n)]
    bf = [2 * dot(m[:, a], m[:, i]) / s for a in (0, 1) for i in range(2, n)]
    lnc = lambda v: np.log(np.clip(np.min(v, 0), 1e-12, None))
    return np.stack([mf / np.sqrt(s), lnc(ff), lnc(bf)], 1), s


def dimless(logm, s, npart):
    return logm + (npart - 4) * np.log(s)          # ln(|M|^2 s^(n-2)), n = npart - 2 final particles


class Fit:
    """kNN mean of f over a sample's events in scaled x"""
    def __init__(self, x, f):
        from scipy.spatial import cKDTree
        self.tree, self.f = cKDTree(x), np.asarray(f)

    def __call__(self, x):
        d, i = self.tree.query(x, k=K)
        return self.f[i].mean(1), d[:, 0]


def D(fa, fb):
    g = fa - fb
    return float(np.median(np.abs(g - np.median(g))))


def load_rows(path, rows=None, n=N_FIT, rng=None):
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


def ranked(d, names):
    o = np.argsort(d)
    return names[o[0]], float(d[o[0]]), names[o[1]], float(d[o[1]])


def compute(a):
    from analysis.common.readers import find_pool
    rng = np.random.default_rng(SEED)
    probes = sorted(json.load(open(os.path.join(ROOT, "analysis/catalog_case/data/interp_read.json")))
                    ["per_probe"][a.group]["v4_qn"])
    if a.probes:
        probes = [p for p in probes if p in a.probes]
    reads = dict(r.split("=", 1) for r in a.reads)
    # every probe's npz per arm (the read folders hold one subfolder per probe set; .prev_* are superseded reads)
    npz = {arm: {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(d, "*", "*.npz")) if ".prev" not in f}
           for arm, d in reads.items()}
    raw, dropped, missing = {}, {}, []
    for name, sq in candidates(os.path.join(ROOT, "recipes/catalog_v4_train.yaml")):
        p = find_pool(name, sq, role="val")
        if p is None:
            missing.append(name)
            continue
        mom, amp, npart = load_rows(p, n=2 * N_FIT, rng=rng)
        ok = amp > 0                       # ln|M|^2 needs |M|^2 > 0 (one-loop pools carry a few <= 0 events)
        if (~ok).any():
            dropped[name] = int((~ok).sum())
        x, s = kin(mom[ok])
        f = dimless(np.log(amp[ok]), s, npart)
        # two disjoint halves of the candidate's events: A is the measure, B its replicate (the ranking's resolution)
        raw.setdefault((npart, is_loop(name)), []).append((name, x[::2], f[::2], x[1::2], f[1::2]))
    out = {"group": a.group, "n_eval": N_EVAL, "n_fit": N_FIT, "k": K, "reads": reads,
           "missing_candidate_pools": missing, "candidate_events_dropped_nonpositive": dropped, "classes": {},
           "probes": {}}
    scale, cand = {}, {}
    for k, lst in raw.items():
        scale[k] = np.concatenate([x for _, x, _, _, _ in lst]).std(0)
        cand[k] = [(n, Fit(x / scale[k], f), Fit(xb / scale[k], fb)) for n, x, f, xb, fb in lst]
        out["classes"][ckey(k)] = {"n_candidates": len(lst), "scale": scale[k].tolist()}
    del raw
    out["candidate_names"] = {ckey(k): [n for n, *_ in v] for k, v in cand.items()}
    for pr in probes:
        if any(pr not in npz[arm] for arm in reads):
            out["probes"][pr] = {"error": "no read for an arm"}
            continue
        z0 = np.load(npz[next(iter(reads))][pr])
        pool, prow = str(z0["pool"]), np.asarray(z0["pool_row"])
        if not os.path.exists(pool):    # a read made on another site: the same pool file in this site's DATA_DIR
            pool = os.path.join(os.environ["DATA_DIR"], os.path.basename(pool))
        perm = rng.permutation(len(prow))
        E = np.sort(perm[:N_EVAL])
        rest = perm[N_EVAL:]
        R1, R2 = np.sort(rest[:min(N_FIT, len(rest) // 2)]), np.sort(rest[len(rest) // 2:][:N_FIT])
        mom, amp, npart = load_rows(pool, rows=prow)
        k = (npart, is_loop(pr))
        if k not in cand:
            out["probes"][pr] = {"error": f"no candidate of class {ckey(k)}"}
            continue
        names = out["candidate_names"][ckey(k)]
        x, s = kin(mom)
        x = x / scale[k]
        logF = np.asarray(z0["logF"], np.float64) if len(z0["logF"]) else np.zeros(len(prow))
        t = np.asarray(z0["t"], np.float64) - logF
        R = np.sort(np.concatenate([R1, R2]))[:N_FIT] if len(rest) < 2 * N_FIT else R1
        rec = {"class": ckey(k), "n_events": len(prow), "pool": pool,
               # the read's truth against the pool's |M|^2 at pool_row (float32 rounding of values ~10-50: ~1e-5)
               "align_max": float(np.max(np.abs(t - np.log(np.abs(amp)))))}
        ft = dimless(t, s, npart)
        tE, _ = Fit(x[R], ft[R])(x[E])
        t1, _ = Fit(x[R1], ft[R1])(x[E])
        t2, _ = Fit(x[R2], ft[R2])(x[E])
        rec["noise"] = D(t1, t2)
        rec["k"] = K
        cE = [c(x[E]) for _, c, _ in cand[k]]                   # each candidate's shape and nearest distance at E
        dt = np.array([D(tE, f) for f, _ in cE])
        rec["true"] = dt.tolist()
        # replicate: truth on R2 against each candidate's B half, every fit disjoint from the measure's (R1 = R here
        # when the probe has >= 8000 fit events); resolution = median |D - D_replicate| over the 10 closest
        dtb = np.array([D(t2, c(x[E])[0]) for _, _, c in cand[k]])
        top = np.argsort(dt)[:10]
        rec["true_replicate"] = dtb.tolist()
        rec["P_true_replicate"] = names[int(np.argmin(dtb))]
        rec["resolution"] = float(np.median(np.abs(dt[top] - dtb[top])))
        rec["P_true"], rec["D_true_Ptrue"], rec["P_true_2nd"], rec["D_true_2nd"] = ranked(dt, names)
        it = names.index(rec["P_true"])
        rec["cover_Ptrue"] = float(np.median(cE[it][1]))
        if "__" in pr and pr.split("__")[0] in names:   # a hard-region probe: its own process at a new energy or cut
            rec["base_rank"] = int(np.argsort(np.argsort(dt))[names.index(pr.split("__")[0])])
        # positive control: a 'prediction' that is the second-closest candidate's shape at the probe's events
        i2 = names.index(rec["P_true_2nd"])
        cp, _ = Fit(x[R], cand[k][i2][1](x[R])[0])(x[E])
        dc = np.array([D(cp, f) for f, _ in cE])
        rec["copy"] = {"P_pred": ranked(dc, names)[0], "D_pred_truth": D(cp, tE), "D_pred_Ppred": float(dc.min())}
        for arm in reads:
            za = np.load(npz[arm][pr])
            assert np.array_equal(np.asarray(za["pool_row"]), prow), f"{pr}: arms read different events"
            q = np.asarray(za["q"], np.float64) - logF
            qE, _ = Fit(x[R], dimless(q, s, npart)[R])(x[E])
            dq = np.array([D(qE, f) for f, _ in cE])
            P, d1, P2, d2 = ranked(dq, names)
            rec[arm] = {"cand": dq.tolist(), "P_pred": P, "D_pred_Ppred": d1, "P_pred_2nd": P2, "D_pred_2nd": d2,
                        "D_pred_truth": D(qE, tE), "D_pred_Ptrue": float(dq[it]),
                        # the truth's distance to the prediction's closest: same probe fit (R) and candidate fit as
                        # D(pred, P_pred), so their difference carries no fit noise of its own (copy: y < x)
                        "D_true_Ppred": float(dt[names.index(P)]),
                        "cover_Ppred": float(np.median(cE[names.index(P)][1])),
                        "med_abs_err": float(np.median(np.abs(q - t)))}
        out["probes"][pr] = rec
        print(f"{pr}: P_true {rec['P_true']} copy->{rec['copy']['P_pred']} " +
              " ".join(f"{arm} {rec[arm]['P_pred']}" for arm in reads), flush=True)
    dst = a.out or os.path.join(os.environ.get("SCRATCH", "."), f"mimic_measure_{a.group}.json")
    json.dump(out, open(dst, "w"))
    print("MIMIC_MEASURE_DONE", dst)


def spec(d, g):
    """tools/plot.py metric spec: per probe D(pred, P_pred) against D(pred, true), filled when P_pred = P_true"""
    P = {k: v for k, v in d["probes"].items() if "error" not in v}
    arms, recs, allv = {}, [], []
    for arm, (lab, c, mk) in ARMS.items():
        for same, tag in ((True, "="), (False, r"\neq")):
            key = f"{arm}_{'same' if same else 'other'}"
            arms[key] = {"label": f"{lab}, $P_{{\\rm pred}} {tag} P_{{\\rm true}}$", "color": c, "marker": mk,
                         "line": "", "open": not same}
            for v in P.values():
                if (v[arm]["P_pred"] == v["P_true"]) == same:
                    recs.append({"arm": key, "x": v[arm]["D_pred_truth"], "y": v[arm]["D_pred_Ppred"]})
                    allv += [recs[-1]["x"], recs[-1]["y"]]
    v = np.array(allv)
    lo, hi = float(v[v > 0].min() / 1.5), float(v.max() * 1.5)
    arms["diag"] = {"label": "$y = x$", "color": "grey", "marker": None, "line": "--"}
    recs += [{"arm": "diag", "x": lo, "y": lo}, {"arm": "diag", "x": hi, "y": hi}]
    return {"kind": "metric", "out": f"analysis/extrap_explain/figs/mimic_measure_{g}", "records": recs, "arms": arms,
            "xscale": "log", "yscale": "log", "xlim": [lo, hi], "ylim": [lo, hi],
            "xlabel": r"$D(\mathrm{pred}, \mathrm{true})$", "ylabel": r"$D(\mathrm{pred}, P_{\rm pred})$",
            "legend": "upper left"}


def summary(d):
    """per arm: probes, P_pred = P_true, below y = x (D(pred, P_pred) < D(pred, true)), below beyond the noise,
    Spearman of D(pred, true) with med|q - t|; hard-region base ranks"""
    from scipy.stats import spearmanr
    P = [v for v in d["probes"].values() if "error" not in v]
    out = {"n": len(P), "errors": {k: v["error"] for k, v in d["probes"].items() if "error" in v},
           "align_max": max(v["align_max"] for v in P), "noise_median": float(np.median([v["noise"] for v in P])),
           "copy_control_found": sum(v["copy"]["P_pred"] == v["P_true_2nd"] for v in P),
           "copy_control_below": sum(v["copy"]["D_pred_Ppred"] < v["copy"]["D_pred_truth"] for v in P),
           "base_ranks": [v["base_rank"] for v in P if "base_rank" in v],
           "replicate_same_P_true": sum(v["P_true_replicate"] == v["P_true"] for v in P),
           "resolution_median": float(np.median([v["resolution"] for v in P]))}
    for arm in ARMS:
        e, ep = np.array([v[arm]["D_pred_truth"] for v in P]), np.array([v[arm]["D_pred_Ppred"] for v in P])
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
    # a massless 2->2 event at s = 4, final pair back to back at 90 degrees: y_min = 1, t_min = 1/2, threshold 0
    p = np.array([[[1, 0, 0, 1], [1, 0, 0, -1], [1, 1, 0, 0], [1, -1, 0, 0]]], float)
    x, s = kin(p)
    assert np.allclose(x[0], [0, 0, np.log(0.5)]) and np.isclose(s[0], 4), x
    # D: a level offset costs nothing, a shape difference does; kNN fits recover a smooth shape
    u = rng.uniform(size=(4000, 3))
    fa, fb = np.sin(3 * u[:, 0]), np.sin(3 * u[:, 0]) + 0.5 * u[:, 1]
    assert D(fa, fa + 2.0) == 0 and D(fa, fb) > 0.05
    e = rng.uniform(size=(500, 3))
    ga, _ = Fit(u, fa)(e)
    gb, _ = Fit(u, fb)(e)
    assert D(ga, np.sin(3 * e[:, 0])) < 0.05 and D(ga, gb) > 0.05
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("compute", "draw", "selftest"))
    ap.add_argument("--group", choices=list(GROUP_LABEL))
    ap.add_argument("--reads", action="append", default=[])
    ap.add_argument("--probes", nargs="*", default=None, help="only these probes of the group (a timing run)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=K, help="nearest events per kNN fit")
    a = ap.parse_args()
    K = a.k
    {"compute": compute, "draw": draw, "selftest": lambda a: selftest()}[a.mode](a)

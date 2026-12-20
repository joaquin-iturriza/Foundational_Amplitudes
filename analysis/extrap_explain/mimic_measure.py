#!/usr/bin/env python3
"""extrap_explain step 3, Joaquin 2026-12-07 17:22: "pick a measure of how close the kinematic distributions are to each
other, to find from the pretraining datasets the closest process to a given held out process and see if indeed the
zero shot distribution copies it? Find the closest true_target vs true_pretraining match, and the closest pred_target vs
true_pretraining match".

Network: our catalogue's pretraining (recipes/catalog_v4_train.yaml), quantum numbers and PDG ids, seed 42, zero-shot on
the six held-out groups of analysis/catalog_case/interp_read.py (data/interp_read.json per_probe: the same probes as the
PID-vs-QN figures), each probe's test pool as tools/zero_shot_parent.py read it (<probe>.npz: t, q, logF, pool, pool_row).
Candidates: every pretraining process (a recipe entry with `base` is left out only when its base is trained: the
alpha_s variants; the heavy-quark mass variants are kept, step 11c), its validation pool, of any number of final particles and any order (Joaquin 2026-12-08; before: the
probe's own multiplicity and order only).

Measure (design review 2026-12-07: a distance between event samples is decided by each pool's sampler, which the
network cannot move, so the amplitude shape is compared as a function of the kinematics). On a common phase-space
measure two kinematic distributions differ only through |M|^2, dsigma_A/dsigma_B = |M_A|^2/|M_B|^2. f = ln(|M|^2 s^(n-2))
(dimensionless, n final particles) is profiled along each observable x_j of x = (sum m_f/sqrt(s), ln y_min, ln t_min)
(y_min = min final-pair 2 p_i.p_j/s, t_min = min beam-final 2 p_a.p_i/s: threshold, collinear/soft, forward): its mean
m_jb and squared standard error e_jb in NBIN = 20 equal-population bins of all candidates' events. Then
    D2(A, B) = mean_j sum_b w_jb (d_jb - sum_b' w_jb' d_jb')^2,  d_jb = m^A_jb - m^B_jb,
over the bins A fills with >= NMIN = 10 events and the probe's evaluation events reach (B must fill every one of
them, else D2 = inf: every finite D2 of a probe uses the same bins, so a candidate covering less of the probe's
range cannot score lower by being compared over fewer bins), w the probe's 1000 evaluation events per bin (normalised): the
variance of the level-removed profile difference. Not debiased: subtracting the profiles' squared errors e_jb
(52bcd9320) let noisy, sparsely filled candidates win with D2 down to -2.2 on the hard probes; undebiased, a
candidate's own noise only raises its D2, so a closest match is never made of noise. e_jb is kept in the
profiles; the noise floor (D2 of the truth on R1 against R2) says what D2 two samples of one shape reach. A = the probe's truth (t) or prediction (q) on its fit events R1 (half
of the events left after the evaluation events; prediction against truth: the profile of q - t against zero), B = a
pretraining process on one half (A, even rows) of its whole validation pool (step 6). P_true = argmin_P D2(true, P), P_pred =
argmin_P D2(pred, P). Replicate: the truth on R2 (disjoint from R1) against each candidate's other half; resolution =
median |D2 - D2_replicate| over the truth's 10 closest; noise = D2 between the truth on R1 and on R2. Coverage: the
share of the probe's events in bins both profiles fill. Copying: D2(pred, P_pred) < D2(true, P_pred) (below y = x).
Positive control ('copy'): the second-closest candidate's other half of events as a pseudo-prediction must find it.

    python analysis/extrap_explain/mimic_measure.py compute --group G --reads v4_qn=DIR --reads v4_pid=DIR  (site, CPU)
        -> $SCRATCH/mimic_measure_<G>.json
    python analysis/extrap_explain/mimic_measure.py fetch   (local; a CC CPU job, call again) -> data/mimic_measure_<G>.json
    python analysis/extrap_explain/mimic_measure.py draw    (local) data/mimic_measure_<G>.json -> figs/mimic_measure_<G>
        (a tools/plot.py metric spec per group)
    python analysis/extrap_explain/mimic_measure.py examples  (local; a CC CPU job, call again) -> data/mimic_examples.json,
        figs/mimic_example_<probe> (truth, prediction and the prediction's closest pretraining process along one observable)
    python analysis/extrap_explain/mimic_measure.py selftest
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

N_EVAL, NBIN, NMIN = 1000, 20, 10
SEED = 0
ARMS = {"v4_qn": ("quantum numbers", "blue", "o"), "v4_pid": ("PDG ids", "orange", "s")}
GROUP_LABEL = {"interp": "flavour swaps", "dan_new": "new final states", "legs": "more legs",
               "loop": "one loop", "hard": "hard regions", "newcomb": "new combinations",
               "s4b": "t tbar H and multi-H (step 11)"}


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


class Profile:
    """per observable j and bin b of edges[j]: event count n, mean m and squared standard error se2 of f
    (the distribution of the amplitude shape along each observable; step 4: kNN means of 16-64 events did not
    reproduce their ranking, a bin averages hundreds)"""
    def __init__(self, x, f, edges):
        f = np.asarray(f, np.float64)
        nb = len(edges[0]) + 1
        n, m, se2 = [], [], []
        for j, e in enumerate(edges):
            b = np.searchsorted(e, x[:, j])
            c = np.bincount(b, minlength=nb).astype(float)
            s1, s2 = np.bincount(b, f, minlength=nb), np.bincount(b, f * f, minlength=nb)
            mu = s1 / np.maximum(c, 1)
            n.append(c), m.append(mu), se2.append(np.maximum(s2 / np.maximum(c, 1) - mu ** 2, 0) / np.maximum(c - 1, 1))
        self.n, self.m, self.se2 = np.array(n), np.array(m), np.array(se2)


def D2(A, B, w, nmin=NMIN, per_obs=False, mask=None):
    """squared shape distance: per observable, over the bins A fills (>= nmin events) where w > 0, weighted by w
    (the probe's events per bin), the variance of the mean difference after its level is removed; averaged over the
    observables. B must fill every such bin, else inf (review of c839d5908: renormalising over the shared bins only
    let a candidate with narrower support score lower, down to 0 with one shared bin). B None: against zero (A a
    difference profile). per_obs: the per-observable terms instead of their mean. mask: only these bins"""
    inf = [float("inf")] * len(w) if per_obs else float("inf")
    Bm, Bn = (0, A.n) if B is None else (B.m, B.n)
    use = (A.n >= nmin) & (w > 0) & (True if mask is None else mask)
    if (Bn[use] < nmin).any():
        return inf                         # B does not cover the probe's range: no match
    out = []
    for j in range(len(w)):
        ww = w[j] * use[j]
        if ww.sum() == 0:
            return inf                     # no bin of this observable filled: not comparable
        ww = ww / ww.sum()
        d = (A.m[j] - (Bm[j] if B is not None else 0))
        d = d - (ww * d).sum()
        out.append(float((ww * d * d).sum()))
    return out if per_obs else float(np.mean(out))


def cover(A, B, w, nmin=NMIN):
    """share of the probe's events in bins both profiles fill, averaged over the observables"""
    ok = (A.n >= nmin) & (B.n >= nmin)
    return float(np.mean((w * ok).sum(1) / w.sum(1)))


def load_rows(path, rows=None):
    """the pool's rows (all of them when rows is None): momenta (N, n, 4), |M|^2, n"""
    a = np.load(path, mmap_mode="r")
    r = np.asarray(a if rows is None else a[np.asarray(rows)])
    npart = (r.shape[1] - 1) // 5
    return r[:, :4 * npart].reshape(-1, npart, 4), r[:, -1], npart


def candidates(recipe):
    import yaml
    # a variant (`base`) is the same process as a trained base (the alpha_s ones) only when its base is trained; the
    # heavy-quark mass variants (every top process: m_t = 50/300/600 GeV) have no trained base and are candidates
    # (step 11c design review 2026-12-19: 109 trained processes had been left out)
    ps = yaml.safe_load(open(recipe))["processes"]
    names = {p["name"] for p in ps}
    return [(p["name"], tuple(p["sqrts"])) for p in ps if p.get("base") not in names]


def is_loop(name):
    return name.endswith("_nlo")


def ckey(k):
    return k if isinstance(k, str) else f"{k[0]}_{'loop' if k[1] else 'tree'}"


def ranked(d, names):
    o = np.argsort(d)
    return names[o[0]], float(d[o[0]]), names[o[1]], float(d[o[1]])


def group_probes(group):
    if group == "s4b":   # step 11: storyline 4b's 38 held-out targets (19 t tbar H+X, 19 HH+X)
        fam = json.load(open(os.path.join(ROOT, "analysis/extrap_explain/data/storyline4b.json")))["families"]
        return sorted({p for f in fam.values() for p in f["qn"]})
    return sorted(json.load(open(os.path.join(ROOT, "analysis/catalog_case/data/interp_read.json")))
                  ["per_probe"].get(group, {}).get("v4_qn", []))


def read_npz(reads):
    """{arm: {probe: npz path}} of each read folder (one subfolder per probe set; .prev_* are superseded reads)"""
    return {arm: {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(d, "*", "*.npz")) if ".prev" not in f}
            for arm, d in reads.items()}


def group_splits(group, npz):
    """each probe's event permutation as compute draws it (929f7af7f): one rng (SEED) over the group's probes in
    order, one permutation per probe every arm has read; its first N_EVAL events E, the rest split R1 | R2"""
    rng = np.random.default_rng(SEED)
    return {pr: rng.permutation(len(np.load(npz[next(iter(npz))][pr])["pool_row"]))
            for pr in group_probes(group) if all(pr in v for v in npz.values())}


def stageb_ntrain():
    """{probe: its grown (mimicB) events}, B2's recipe n_train: every one of them must be read"""
    import yaml
    return {e["name"]: int(e["n_train"]) for e in
            yaml.safe_load(open(os.path.join(ROOT, "recipes", "mimic_stageb_probes.yaml")))["processes"]}


def compute(a):
    from analysis.common.readers import find_pool
    probes = group_probes(a.group)
    reads = dict(r.split("=", 1) for r in a.reads)
    npz = read_npz(reads)
    perms = group_splits(a.group, npz)     # drawn over the whole group, so a --probes subset keeps each probe's split
    if a.probes:
        probes = [p for p in probes if p in a.probes]
    raw, dropped, missing, cclass = {}, {}, [], {}
    # step 8 stage B (B3): each probe's factor and the stage-B reads of its grown (store_tag mimicB) events; each
    # candidate's grown events kept apart, so the bins and every factor <= 1 probe stay exactly stage A's compute
    fac = json.load(open(a.grow_factors)) if getattr(a, "grow_factors", None) else {}
    gnpz = read_npz(dict(r.split("=", 1) for r in a.grow_reads)) if fac else {}
    grown_n = stageb_ntrain() if fac else {}
    assert not fac or a.reweight, "stage B reads the reweighted measure only"
    grown = {}
    for name, sq in candidates(os.path.join(ROOT, "recipes/catalog_v4_train.yaml")):
        p = find_pool(name, sq, role="val")
        if p is None:
            missing.append(name)
            continue
        mom, amp, npart = load_rows(p)    # step 6: every validation event (2 x 4000 did not resolve the ranking)
        ok = amp > 0                       # ln|M|^2 needs |M|^2 > 0 (one-loop pools carry a few <= 0 events)
        if (~ok).any():
            dropped[name] = int((~ok).sum())
        x, s = kin(mom[ok])
        f = dimless(np.log(amp[ok]), s, npart)
        # two disjoint halves of the candidate's events: A is the measure, B its replicate (the ranking's resolution)
        # Joaquin 2026-12-08 ("why would no process having 7 particles prevent those processes from having a close
        # match?"): the three observables exist at any multiplicity, so every probe is ranked against every
        # pretraining process, all multiplicities and orders in one class (was: its own multiplicity and order only)
        raw.setdefault("all", []).append((name, x[::2], f[::2], x[1::2], f[1::2]))
        cclass[name] = ckey((npart, is_loop(name)))
        g = find_pool(name, sq, role="train", tag=STAGEB_TAG) if fac else None
        if g:   # stage B's new events of this candidate, halved like its stored ones
            gm, ga, gn = load_rows(g)
            gx, gs = kin(gm[ga > 0])
            gf = dimless(np.log(ga[ga > 0]), gs, gn)
            grown[name] = (gx[::2], gf[::2], gx[1::2], gf[1::2])
    out = {"group": a.group, "n_eval": N_EVAL, "nbin": NBIN, "nmin": NMIN, "reads": reads,
           "missing_candidate_pools": missing, "candidate_events_dropped_nonpositive": dropped, "classes": {},
           "probes": {}}
    scale, cand, edges = {}, {}, {}
    for k, lst in raw.items():
        allx = np.concatenate([x for _, x, _, _, _ in lst])
        scale[k] = allx.std(0)
        # NBIN equal-population bins per observable over the class's candidate events
        edges[k] = [np.quantile(allx[:, j], np.linspace(0, 1, NBIN + 1)[1:-1]) for j in range(allx.shape[1])]
        # reweighted (default, 2026-12-08 after the d d~ -> ZZZ edge bin): each candidate's profile is built per probe,
        # read at the probe's x inside every bin (Matched); plain: the profiles of step 3 (929f7af7f), once for all
        cand[k] = lst if a.reweight else [(n, Profile(x, f, edges[k]), Profile(xb, fb, edges[k]))
                                          for n, x, f, xb, fb in lst]
        out["classes"][ckey(k)] = {"n_candidates": len(lst), "scale": scale[k].tolist()}
    out["reweighted"], out["nsub"] = bool(a.reweight), NSUB
    out["candidate_names"] = {ckey(k): [n for n, *_ in v] for k, v in cand.items()}
    out["candidate_class"] = cclass
    out["stage_b"] = {"factors": getattr(a, "grow_factors", None), "reads": getattr(a, "grow_reads", None), "n_grown_candidates": len(grown)} if fac else None
    for pr in probes:
        if any(pr not in npz[arm] for arm in reads):
            out["probes"][pr] = {"error": "no read for an arm"}
            continue
        z0 = np.load(npz[next(iter(reads))][pr])
        pool, prow = str(z0["pool"]), np.asarray(z0["pool_row"])
        if not os.path.exists(pool):    # a read made on another site: the same pool file in this site's DATA_DIR
            pool = os.path.join(os.environ["DATA_DIR"], os.path.basename(pool))
        perm = perms[pr]
        E = np.sort(perm[:N_EVAL])
        rest = perm[N_EVAL:]
        R1, R2 = np.sort(rest[:len(rest) // 2]), np.sort(rest[len(rest) // 2:])   # step 6: the whole fit split
        mom, amp, npart = load_rows(pool, rows=prow)
        F = max(1.0, float(fac.get(pr, 1.0)))
        gz = None
        if F > 1:   # B3: the probe's grown events (its B2 read of the mimicB pool) join its fit halves, E unchanged
            gz = {arm: np.load(gnpz[arm][pr]) for arm in reads}
            g0 = gz[next(iter(reads))]
            gpool = str(g0["pool"])
            if not os.path.exists(gpool):
                gpool = os.path.join(os.environ["DATA_DIR"], os.path.basename(gpool))
            gm, ga, gnp = load_rows(gpool, rows=np.asarray(g0["pool_row"]))
            assert gnp == npart, f"{pr}: grown pool of another multiplicity"
            n0, ng = len(prow), len(ga)
            # every grown event read (B2 with --eval-subsample below the pool's n_train would grow the probe less than
            # its candidates, which B3 cuts to F x their stored events; design review 2026-12-15)
            assert ng == grown_n.get(pr, ng), f"{pr}: B2 read {ng} of the {grown_n[pr]} grown events"
            mom, amp = np.concatenate([mom, gm]), np.concatenate([amp, ga])
            R1, R2 = np.concatenate([R1, n0 + np.arange(0, ng, 2)]), np.concatenate([R2, n0 + np.arange(1, ng, 2)])
            rest = np.concatenate([rest, n0 + np.arange(ng)])
        k = "all"
        if k not in cand:
            out["probes"][pr] = {"error": f"no candidate of class {ckey(k)}"}
            continue
        names = out["candidate_names"][ckey(k)]
        x, s = kin(mom)
        lf = lambda z: np.asarray(z["logF"], np.float64) if len(z["logF"]) else np.zeros(len(z["pool_row"]))
        logF = lf(z0) if gz is None else np.concatenate([lf(z0), lf(gz[next(iter(reads))])])
        t = np.asarray(z0["t"], np.float64) if gz is None else np.concatenate([z0["t"], gz[next(iter(reads))]["t"]])
        t = t - logF
        R = R1                             # the measure on R1, its replicate on R2: always disjoint
        rec = {"class": ckey((npart, is_loop(pr))), "n_events": len(t), "n_fit": [len(R1), len(R2)], "pool": pool,
               "factor": F,
               # the read's truth against the pool's |M|^2 at pool_row (float32 rounding of values ~10-50: ~1e-5)
               "align_max": float(np.max(np.abs(t - np.log(np.abs(amp)))))}
        ft = dimless(t, s, npart)
        Ed = edges[k]
        ck = cand[k]
        if a.reweight:   # every candidate half read at the probe's fit events' x (R1 + R2) inside each bin
            sls = [slices(x[rest, j], e) for j, e in enumerate(Ed)]
            # B3: every candidate at the probe's own factor: its stored halves plus up to (F - 1) x their size of its
            # grown events (stage A subsampled both sides by one F; a candidate grown for another probe to more is cut)
            def at_F(n, xa, fa, xb, fb):
                if F <= 1 or n not in grown:
                    return n, xa, fa, xb, fb
                gxa, gfa, gxb, gfb = grown[n]
                na, nb = int(round((F - 1) * len(fa))), int(round((F - 1) * len(fb)))
                if len(gfa) < na or len(gfb) < nb:   # one-loop |M|^2 <= 0 dropped: listed, never cut silently
                    rec.setdefault("short_candidates", []).append([n, len(gfa) - na, len(gfb) - nb])
                return (n, np.concatenate([xa, gxa[:na]]), np.concatenate([fa, gfa[:na]]),
                        np.concatenate([xb, gxb[:nb]]), np.concatenate([fb, gfb[:nb]]))
            ck = [(n, Matched(None, xa, fa, Ed, sls=sls), Matched(None, xb, fb, Ed, sls=sls))
                  for n, xa, fa, xb, fb in (at_F(*c) for c in ck)]
        w = Profile(x[E], np.zeros(len(E)), Ed).n.astype(float)      # the probe's own events per bin weigh the bins
        tR, t1, t2 = (Profile(x[r], ft[r], Ed) for r in (R, R1, R2))
        rec["noise"] = D2(t1, t2, w)                                   # 0 up to the estimator's spread
        dtj = np.array([D2(tR, c, w, per_obs=True) for _, c, _ in ck])     # (candidates, observables)
        dt = dtj.mean(1)
        if np.isfinite(dt).sum() < 2:    # listed apart, never plotted (no candidate covers the probe's range)
            out["probes"][pr] = {"error": f"{int(np.isfinite(dt).sum())} candidates cover the probe's range"}
            continue
        rec["true"] = dt.tolist()
        # candidates filling every bin of the probe's range (the others are inf: no match)
        rec["n_covering"] = int(np.isfinite(dt).sum())
        # replicate: truth on R2 against each candidate's B half, every profile disjoint from the measure's (R1);
        # resolution = median |D2 - D2_replicate| over the 10 closest
        dtbj = np.array([D2(t2, c, w, per_obs=True) for _, _, c in ck])
        dtb = dtbj.mean(1)
        # step 7: each observable alone (is one of them resolving, or diluting the mean?)
        rec["per_obs"] = []
        for j in range(dtj.shape[1]):
            o = np.argsort(dtj[:, j])[:10]
            f_ = np.isfinite(dtj[o, j]) & np.isfinite(dtbj[o, j])
            rec["per_obs"].append({"P_true": names[o[0]], "P_true_replicate": names[int(np.argmin(dtbj[:, j]))],
                                   "gap": float(dtj[o[1], j] - dtj[o[0], j]),
                                   "resolution": float(np.median(np.abs(dtj[o, j] - dtbj[o, j])[f_]))
                                   if f_.any() else float("inf")})
        top = np.argsort(dt)[:10]
        rec["true_replicate"] = dtb.tolist()
        rec["P_true_replicate"] = names[int(np.argmin(dtb))]
        fin = np.isfinite(dt[top]) & np.isfinite(dtb[top])
        rec["resolution"] = float(np.median(np.abs(dt[top] - dtb[top])[fin])) if fin.any() else float("inf")
        rec["P_true"], rec["D_true_Ptrue"], rec["P_true_2nd"], rec["D_true_2nd"] = ranked(dt, names)
        it = names.index(rec["P_true"])
        rec["cover_Ptrue"] = cover(tR, ck[it][1], w)
        if "__" in pr and pr.split("__")[0] in names:   # a hard-region probe: its own process at a new energy or cut
            rec["base_rank"] = int(np.argsort(np.argsort(dt))[names.index(pr.split("__")[0])])
        # positive control: a 'prediction' made of the second-closest candidate's other (B) half of events, an
        # independent sample of that process: it must find that candidate's A half
        i2 = names.index(rec["P_true_2nd"])
        cp = ck[i2][2]
        dc = np.array([D2(cp, c, w) for _, c, _ in ck])
        rec["copy"] = {"P_pred": ranked(dc, names)[0], "D_pred_truth": D2(cp, tR, w), "D_pred_Ppred": float(dc.min()),
                       "D_true_Ppred": float(dt[int(np.argmin(dc))])}
        for arm in reads:
            za = np.load(npz[arm][pr])
            assert np.array_equal(np.asarray(za["pool_row"]), prow), f"{pr}: arms read different events"
            q = np.asarray(za["q"], np.float64)
            if gz is not None:
                assert np.array_equal(gz[arm]["pool_row"], gz[next(iter(reads))]["pool_row"]), f"{pr}: grown reads differ"
                q = np.concatenate([q, gz[arm]["q"]])
            q = q - logF
            fq = dimless(q, s, npart)
            qR = Profile(x[R], fq[R], Ed)
            dq = np.array([D2(qR, c, w) for _, c, _ in ck])
            P, d1, P2, d2 = ranked(dq, names)
            # the y = x comparison on the bins the truth's other half (R2) also fills: an edge bin with >= NMIN
            # prediction events on R1 but fewer truth events on R2 made D2(pred, true) inf on 25 of 343 probes (a
            # sampling fluctuation of one process, not a missing range); x and y then use the same bins
            mR2 = t2.n >= NMIN
            # replicate of the prediction (R2 against each candidate's B half): its closest and its resolution
            dqb = np.array([D2(Profile(x[R2], fq[R2], Ed), c, w) for _, _, c in ck])
            top = np.argsort(dq)[:10]
            fin = np.isfinite(dq[top]) & np.isfinite(dqb[top])
            rec[arm] = {"cand": dq.tolist(), "P_pred": P, "D_pred_Ppred": d1, "P_pred_2nd": P2, "D_pred_2nd": d2,
                        "P_pred_replicate": names[int(np.argmin(dqb))],
                        "resolution": float(np.median(np.abs(dq[top] - dqb[top])[fin])) if fin.any() else float("inf"),
                        # pred on R1 against the truth on R2: two independent samples, the same footing as a
                        # candidate (D_pred_truth below shares its events and carries no sample noise)
                        "D_pred_truth_rep": D2(qR, t2, w, mask=mR2),
                        "D_pred_Ppred_rep_bins": D2(qR, ck[names.index(P)][1], w, mask=mR2),
                        # pred and truth share their events: the profile of q - t, against zero
                        "D_pred_truth": D2(Profile(x[R], fq[R] - ft[R], Ed), None, w),
                        "D_pred_Ptrue": float(dq[it]),
                        # the truth's distance to the prediction's closest, same candidate profile (copy: y < x)
                        "D_true_Ppred": float(dt[names.index(P)]),
                        "cover_Ppred": cover(qR, ck[names.index(P)][1], w),
                        "med_abs_err": float(np.median(np.abs(q - t))),
                        # step 11's copy fraction on the replicate (R2 against each candidate's B half): the prediction's
                        # D2 to every candidate and its error profile's, on R2
                        "cand_rep": dqb.tolist(),
                        "D_pred_truth_R2": D2(Profile(x[R2], fq[R2] - ft[R2], Ed), None, w)}
        out["probes"][pr] = rec
        print(f"{pr}: P_true {rec['P_true']} copy->{rec['copy']['P_pred']} " +
              " ".join(f"{arm} {rec[arm]['P_pred']}" for arm in reads), flush=True)
    # the reweighted result never takes the plain step-3 name (repo review 2026-12-08)
    dst = a.out or os.path.join(os.environ.get("SCRATCH", "."),
                                f"mimic_measure{'_rw' if a.reweight else ''}_{a.group}.json")
    json.dump(out, open(dst, "w"))
    print("MIMIC_MEASURE_DONE", dst)


NSUB = 3     # sub-bins per bin: an identical-shape candidate at F = 1/8 (~31 events per bin) fills each with ~10


def slices(xp, edges, nsub=NSUB):
    """the probe's side of matched, computed once per probe and observable: its nsub equal-population slice edges
    inside each bin, which bins hold >= nsub of its events, its mean x per slice and its x range. An observable
    without spread (sum m_f/sqrt(s) of a massless final state, ln y_min of 2 -> 2: float rounding) is neither sliced
    nor clipped: the candidate's events in the probe's bin count as they are, as in the plain profiles"""
    edges, xp = np.asarray(edges, float), np.asarray(xp, float)
    flat = np.ptp(xp) < 1e-3
    nsub = 1 if flat else nsub
    nb = len(edges) + 1
    bp = np.searchsorted(edges, xp)
    sub = np.full((nb, nsub - 1), np.nan)
    has = np.bincount(bp, minlength=nb) >= nsub
    for b in np.flatnonzero(has) if nsub > 1 else []:
        sub[b] = np.quantile(xp[bp == b], np.linspace(0, 1, nsub + 1)[1:-1])
    ip = bp * nsub + (xp[:, None] > sub[bp]).sum(1)
    cp = np.bincount(ip, minlength=nb * nsub)
    lo, hi = (-np.inf, np.inf) if flat else (xp.min(), xp.max())
    return {"edges": edges, "nsub": nsub, "sub": sub, "has": has, "lo": lo, "hi": hi, "flat": flat,
            "mxp": np.bincount(ip, xp, minlength=nb * nsub) / np.maximum(cp, 1)}


def matched(xp, xc, fc, edges=None, nsub=NSUB, nmin=NMIN, sl=None):
    """a candidate P's mean f in each bin of `edges`, read at the probe's x distribution inside the bin (Joaquin
    2026-12-08 on the d d~ -> ZZZ edge bin: a bin's plain mean f of P is read at P's own x, not the probe's). The bin
    is cut in nsub slices of equal probe population (xp); in each slice P's mean f is moved from P's mean x to the
    probe's mean x along P's own slope df/dx in that bin (least squares over P's events in the bin), and the slices
    are averaged with equal weight, as the probe's events are. P's events outside the probe's x range are dropped (no
    probe event there). Simulated (x exponential, P sampled 1.6x wider and shifted, 20 bins): the worst bin's offset
    from the probe's own mean is 0.27 with 3 plain slices, 0.04 with 10, 0.00 with 3 slices and the slope (f = 2x;
    0.06 for f = 2x + x^2/2, 0.12 with 10 plain slices); 10 slices need 8x the events. A bin is matched when P
    has >= nmin events in it inside the probe's range (compute: NMIN, as the plain profiles ask of a candidate); a slice
    P leaves empty there falls back to the whole bin, P's bin mean moved along its slope to the probe's bin mean x
    (worst-bin offset 0.00 for f = 2x, 0.11 for f = 2x + x^2/2). NaN where P has under nmin events in the bin or the
    probe under nsub. -> (mean per bin, P's events per bin)"""
    sl = sl or slices(xp, edges, nsub)
    edges, nsub, sub, has = sl["edges"], sl["nsub"], sl["sub"], sl["has"]
    nb = len(edges) + 1
    k = (xc >= sl["lo"]) & (xc <= sl["hi"])
    xc, fc = np.asarray(xc, float)[k], np.asarray(fc, float)[k]
    bc = np.searchsorted(edges, xc)
    i = bc * nsub + (xc[:, None] > sub[bc]).sum(1)
    S = lambda idx, v, n: np.bincount(idx, v, minlength=n)
    c = S(i, None, nb * nsub)
    mx, mf = S(i, xc, nb * nsub) / np.maximum(c, 1), S(i, fc, nb * nsub) / np.maximum(c, 1)
    # P's slope per bin, about its own bin mean
    cb = S(bc, None, nb)
    xb, fb = S(bc, xc, nb) / np.maximum(cb, 1), S(bc, fc, nb) / np.maximum(cb, 1)
    vx = S(bc, xc * xc, nb) / np.maximum(cb, 1) - xb ** 2
    cxf = S(bc, xc * fc, nb) / np.maximum(cb, 1) - xb * fb
    slope = np.where(vx > 1e-12 * np.maximum(xb ** 2, 1), cxf / np.where(vx > 0, vx, 1), 0.0)
    mc = (mf + (0 if sl["flat"] else np.repeat(slope, nsub) * (sl["mxp"] - mx))).reshape(nb, nsub)
    full = (c >= 1).reshape(nb, nsub).all(1)
    # the whole-bin fallback: P's bin mean moved to the probe's bin mean x (the slices hold equal probe events)
    whole = fb + slope * (sl["mxp"].reshape(nb, nsub).mean(1) - xb) * (not sl["flat"])
    mean = np.where(full, mc.mean(1), whole)
    return np.where((cb >= nmin) & has, mean, np.nan), cb


class Matched:
    """a candidate's profile on `edges` (one array per observable), reweighted to the probe's x (xp) inside each bin
    (matched); sls: the probe's slices per observable (computed once per probe); the D2 interface: n (large where the
    bin is matched, 0 elsewhere) and m"""
    def __init__(self, xp, xc, fc, edges, nsub=NSUB, sls=None, nmin=NMIN):
        sls = sls or [slices(xp[:, j], e, nsub) for j, e in enumerate(edges)]
        m = np.array([matched(None, xc[:, j], fc, sl=s_, nmin=nmin)[0] for j, s_ in enumerate(sls)])
        self.m = np.nan_to_num(m)
        self.n = np.where(np.isfinite(m), 10 ** 9, 0)


SCALE_FRACS = (0.125, 0.25, 0.5, 1.0)
SCALE_CMIN = 3      # a candidate's events per compared bin in scaling (compute: NMIN)


def scaling(a):
    """extrap_explain part 4 (D890, Joaquin "go ahead" 2026-12-08 on more events to sharpen the closeness measure):
    the truth's closest pretraining process and its half-to-half spread against the number of events, on the measure
    of compute (reweighted, the default): the same bins (NBIN equal-population over all candidates' events), the same
    observables, the same even/odd candidate halves and the same probe split (E, R1, R2), so F = 1 is compute's truth
    ranking. Each half is shuffled once (seed SEED), so a fraction F is a random subsample of it. Per probe and F:
    P_true (R1 vs half A), its replicate (R2 vs half B), the gap to the runner-up, the spread = median |D2 - D2_rep|
    over the F = 1 top 10 (the same candidates at every F) and over that F's own top 10, the noise D2(R1, R2).
    --mm-v V names the candidate list's version in the output ($SCRATCH/mimic_scaling<V>_<i>of<n>.json)"""
    import time
    global MM_V
    if getattr(a, "mm_v", None) is not None:
        MM_V = a.mm_v
    from analysis.common.readers import find_pool
    rng = np.random.default_rng(SEED)
    reads = {k: os.path.expandvars(v) for k, v in (r.split("=", 1) for r in a.reads)}   # '$SCRATCH/...' from the submit
    npzs = read_npz(reads)
    npz = npzs[next(iter(npzs))]
    cands = []
    for name, sq in candidates(os.path.join(ROOT, "recipes/catalog_v4_train.yaml")):
        p = find_pool(name, sq, role="val")
        if p is None:
            continue
        mom, amp, npart = load_rows(p)
        ok = amp > 0
        x, s = kin(mom[ok])
        f = dimless(np.log(amp[ok]), s, npart)
        h = [(x[i::2], f[i::2]) for i in (0, 1)]            # compute's halves: even rows A, odd rows B
        h = [(xx[o], ff[o]) for xx, ff in h for o in [rng.permutation(len(ff))]]   # shuffled: F = a random subsample
        cands.append((name, h[0][0], h[0][1], h[1][0], h[1][1]))
    names = [c[0] for c in cands]
    allx = np.concatenate([c[1] for c in cands])
    edges = [np.quantile(allx[:, j], np.linspace(0, 1, NBIN + 1)[1:-1]) for j in range(allx.shape[1])]
    del allx
    out = {"fracs": SCALE_FRACS, "nbin": NBIN, "nsub": NSUB, "n_candidates": len(cands), "names": names, "probes": {}}
    probes = a.probes or open(a.probes_file).read().split()[a.part::a.parts]
    perms = {}
    for g in GROUP_LABEL:        # compute's split of each probe (E, R1, R2), so F = 1 is compute's truth ranking
        if any(pr in group_probes(g) for pr in probes):
            # a probe in two groups (step 8's and s4b's) keeps its first group's split, the one step 8's compute drew
            for k, v in group_splits(g, npzs).items():
                perms.setdefault(k, v)
    for pr in probes:
        t0 = time.time()
        z = np.load(npz[pr])
        pool, prow = str(z["pool"]), np.asarray(z["pool_row"])
        if not os.path.exists(pool):
            pool = os.path.join(os.environ["DATA_DIR"], os.path.basename(pool))
        mom, amp, npart = load_rows(pool, rows=prow)
        x, s = kin(mom)
        logF = np.asarray(z["logF"], np.float64) if len(z["logF"]) else np.zeros(len(x))
        ft = dimless(np.asarray(z["t"], np.float64) - logF, s, npart)
        perm = perms[pr]
        E, rest = np.sort(perm[:N_EVAL]), perm[N_EVAL:]
        R1, R2 = np.sort(rest[:len(rest) // 2]), np.sort(rest[len(rest) // 2:])
        R1, R2 = (R[np.random.default_rng(SEED).permutation(len(R))] for R in (R1, R2))   # F = a random subsample
        w = Profile(x[E], np.zeros(len(E)), edges).n.astype(float)
        sls = [slices(x[rest, j], e) for j, e in enumerate(edges)]
        rec = {"n_events": len(x), "n_fit": [len(R1), len(R2)], "F": {}}
        top1 = None
        # the bins compared at every F (design review 2026-12-08T14:10: a candidate set changing with F mixes the set
        # with N): those where R1 holds >= NMIN events even at the lowest F; a candidate needs >= SCALE_CMIN events
        # in each (a candidate drawn like the probe at F = 1/8 has ~NMIN there)
        fixed = Profile(x[R1], ft[R1], edges).n >= NMIN / min(SCALE_FRACS)
        # design review 2026-12-08 (2nd): compute's own truth ranking (all bins R1 fills with >= NMIN, candidates
        # >= NMIN events per bin) beside the fixed-bin variant, so F = 1 of the variant is compared with it per probe
        tA, tB = Profile(x[R1], ft[R1], edges), Profile(x[R2], ft[R2], edges)
        dx = np.array([D2(tA, Matched(None, xa, fa, edges, sls=sls), w) for _, xa, fa, _, _ in cands])
        dxb = np.array([D2(tB, Matched(None, xb, fb, edges, sls=sls), w) for _, _, _, xb, fb in cands])
        P, d1, P2, d2 = ranked(dx, names)
        tx = np.argsort(dx)[:10]
        fx = np.isfinite(dx[tx]) & np.isfinite(dxb[tx])
        rec["compute"] = {"P_true": P, "P_true_replicate": names[int(np.argmin(dxb))], "gap": d2 - d1,
                          "resolution": float(np.median(np.abs(dx[tx] - dxb[tx])[fx])) if fx.any() else float("inf"),
                          "n_bins_compute": int(((tA.n >= NMIN) & (w > 0)).sum()),
                          "n_bins_fixed": int((fixed & (w > 0)).sum())}
        for F in sorted(SCALE_FRACS, reverse=True):              # F = 1 first: its top 10 is tracked at every F
            r1, r2 = R1[:int(F * len(R1))], R2[:int(F * len(R2))]
            t1, t2 = Profile(x[r1], ft[r1], edges), Profile(x[r2], ft[r2], edges)
            d, db = [], []
            for _, xa, fa, xb, fb in cands:
                na, nb = int(F * len(fa)), int(F * len(fb))
                d.append(D2(t1, Matched(None, xa[:na], fa[:na], edges, sls=sls, nmin=SCALE_CMIN), w, nmin=1,
                            mask=fixed))
                db.append(D2(t2, Matched(None, xb[:nb], fb[:nb], edges, sls=sls, nmin=SCALE_CMIN), w, nmin=1,
                             mask=fixed))
            d, db = np.array(d), np.array(db)
            top = np.argsort(d)[:10]
            top1 = top if top1 is None else top1
            spread = lambda T: (float(np.median(np.abs(d[T] - db[T])[np.isfinite(d[T]) & np.isfinite(db[T])]))
                                if (np.isfinite(d[T]) & np.isfinite(db[T])).any() else float("inf"))
            P, d1, P2, d2 = ranked(d, names)
            rec["F"][str(F)] = {"P_true": P, "P_true_replicate": names[int(np.argmin(db))], "gap": d2 - d1,
                                "D_true_Ptrue": d1, "noise": D2(t1, t2, w, nmin=1, mask=fixed), "resolution": spread(top1),
                                "resolution_own_top": spread(top), "n_top1_finite": int(np.isfinite(d[top1]).sum()),
                                "n_fit_half": len(r1), "n_cand_half": int(F * min(len(c[2]) for c in cands)),
                                "n_finite": int(np.isfinite(d).sum()),
                                # step 8 FIX (1): each F's whole ranking (indices into out["names"], finite D2 first),
                                # so the containment of F = 1's closest and runner-up is read at any list length
                                "rank": np.argsort(d).tolist(), "rank_replicate": np.argsort(db).tolist(),
                                "top10": [names[i] for i in top], "top10_replicate": [names[i] for i in np.argsort(db)[:10]]}
        rec["n_fixed_bins"] = fixed.sum(1).tolist()
        rec["seconds"] = round(time.time() - t0, 1)
        out["probes"][pr] = rec
        print(pr, rec["seconds"], "s", json.dumps({F: (v["P_true"] == v["P_true_replicate"], round(v["gap"], 4),
                                                       round(v["resolution"], 4), v["n_top1_finite"])
                                                   for F, v in rec["F"].items()}), flush=True)
    dst = a.out or os.path.join(os.environ.get("SCRATCH", "."), f"mimic_scaling{MM_V}_{a.part}of{a.parts}.json")
    json.dump(out, open(dst, "w"))
    print("MIMIC_SCALING_DONE", dst)


SCALE_FETCH = r"""
import glob, json, os
print("MIMICSC " + json.dumps({os.path.basename(f): dict(json.load(open(f)), mtime=os.path.getmtime(f))
                               for f in sorted(glob.glob(os.path.join(os.environ["SCRATCH"], "mimic_scaling@V@_[0-9]*of*.json")))}))
"""


def scaling_fit(rec):
    """one probe's spread against events: least squares of ln spread on ln N over the fractions with a finite, positive
    spread (N = the probe half's events at F); beta = -slope and its standard error; N_need = the F = 1 events times
    (spread/gap)^(1/beta) at F = 1 (inf when beta <= 0 or the gap is 0); None under 3 usable fractions"""
    F = sorted(rec["F"].items(), key=lambda kv: float(kv[0]))
    pts = [(v["n_fit_half"], v["resolution"]) for _, v in F if np.isfinite(v["resolution"]) and v["resolution"] > 0]
    if len(pts) < 3:
        return None
    lx, ly = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    A = np.stack([lx, np.ones_like(lx)], 1)
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    dof = len(lx) - 2
    s2 = float(res[0]) / dof if dof > 0 and len(res) else 0.0
    se = float(np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0]))
    beta = -float(coef[0])
    one = rec["F"]["1.0"]
    # N_need from the gap and spread of compute's measure (the one that left the probe undecided), beta from the
    # fixed-bin variant's spread against N (design review 2026-12-08, 2nd)
    ref = rec.get("compute", one)
    gap, sp, n1 = ref["gap"], ref["resolution"], one["n_fit_half"]
    # in logs: a small beta overflows a float power (np.exp returns inf there)
    with np.errstate(over="ignore"):
        need = float(np.exp(np.log(n1) + np.log(sp / gap) / beta)) if beta > 0 and gap > 0 and np.isfinite(sp) \
            else float("inf")
    return {"beta": beta, "beta_se": se, "n_need": float(need), "n1": n1,
            "resolved_F1": ref["P_true"] == ref["P_true_replicate"] and gap > sp}


def scaling_read(a):
    """stage A's readout: fetch the six parts from CC's $SCRATCH (a CPU job: call again once it has ended) into
    data/mimic_scaling.json, then per probe beta and N_need (scaling_fit), and the aggregate: the median beta over the
    fitted probes with its 95% bootstrap interval (2000 resamples, seed 0); yes (more events sharpen the measure) when
    the interval's lower end is above 0. Probes with under 3 finite spreads are listed apart"""
    global MM_V
    if a.mm_v is not None:
        MM_V = a.mm_v
    from analysis.common.readers import site_python
    dst = os.path.join(HERE, "data", f"mimic_scaling{MM_V}.json")
    if not os.path.exists(dst) or a.refetch:
        parts = site_python(SCALE_FETCH.replace("@V@", MM_V), [], "MIMICSC", job=True)
        # a probe in several parts: the newest part's record (a rerun supersedes), the older ones listed
        order = sorted(parts, key=lambda f: parts[f].get("mtime", 0))
        probes, superseded, src = {}, [], {}
        for f in order:
            for k, v in parts[f]["probes"].items():
                if k in probes:
                    superseded.append([k, src[k], f])     # probe, the older file dropped, the file that wins
                probes[k] = v
                src[k] = f
        json.dump({"parts": order, "superseded": superseded, "probes": probes}, open(dst, "w"))
    d = json.load(open(dst))
    summ = scaling_summary(d["probes"])
    if MM_V:
        # the scaling record's own compute ranking against the versioned compute on the same reads and candidates:
        # a mismatch is listed, never dropped
        cv = {p: v for g in SETS_GROUPS for p, v in
              json.load(open(os.path.join(HERE, "data", f"mimic_measure_rw_{g}{MM_V}.json")))["probes"].items()}
        summ["compute_mismatch"] = sorted(p for p, v in d["probes"].items() if p not in cv or "error" in cv[p] or
                                          (v["compute"]["P_true"], v["compute"]["P_true_replicate"]) !=
                                          (cv[p]["P_true"], cv[p]["P_true_replicate"]) or
                                          abs(v["compute"]["gap"] - (cv[p]["D_true_2nd"] - cv[p]["D_true_Ptrue"])) > 1e-9)
        # stage B kept its v2 selection (N_need within 10x of the stored events, stageb_need); the same rule on this list
        v2 = stageb_need(scaling_summary(json.load(open(os.path.join(HERE, "data", "mimic_scaling.json")))["probes"])
                         ["per_probe"], {}, 10)[0]
        v3 = stageb_need(summ["per_probe"], {}, 10)[0]
        summ["stageb_within10"] = {"v2": len(v2), "here": len(v3), "both": len(set(v2) & set(v3))}
    sp = os.path.join(HERE, "figs", f"mimic_scaling_spread{MM_V}.spec.json")
    json.dump(scaling_spec(d["probes"], summ), open(sp, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)
    print(json.dumps(summ))  # one line, after plot.py's output: tools/verify_claims.py reads the last {...} line


def scaling_spec(probes, summ):
    """D890 stage A as a figure: per event fraction F the median over the fitted probes (bars: quartiles) of the
    truth's half-to-half spread of D2 and of the noise D2(R1, R2), against the median events per probe half; the
    median beta as N^-beta through the F = 1 median; the median gap of compute's ranking as the line the spread must
    fall under"""
    ok = [probes[p] for p in summ["per_probe"]]
    recs = []
    for F in sorted(ok[0]["F"], key=float):
        n = float(np.median([r["F"][F]["n_fit_half"] for r in ok]))
        for arm, key in (("spread", "resolution"), ("noise", "noise")):
            v = np.array([r["F"][F][key] for r in ok])
            q1, m, q3 = np.percentile(v[np.isfinite(v)], [25, 50, 75])
            recs.append({"arm": arm, "x": n, "y": float(m), "yerr": [float(m - q1), float(q3 - m)]})
    b = summ["median_beta"]
    x1, y1 = max((r["x"], r["y"]) for r in recs if r["arm"] == "spread")
    recs += [{"arm": "fit", "x": x, "y": y1 * (x / x1) ** -b} for x in (x1 / 8, x1 * 16)]
    gap = float(np.median([r["compute"]["gap"] for r in ok if "compute" in r]))
    recs += [{"arm": "gap", "x": x, "y": gap} for x in (x1 / 8, x1 * 16)]
    return {"kind": "metric", "out": "analysis/extrap_explain/figs/mimic_scaling_spread" + MM_V, "records": recs,
            "xscale": "log", "yscale": "log", "xlabel": r"$N_{\rm half}$", "ylabel": r"$D^2$",
            "legend": "upper right",
            "arms": {"noise": {"label": r"$D^2(\mathrm{true}_1, \mathrm{true}_2)$", "color": "grey", "marker": "s"},
                     "spread": {"label": r"$\sigma_{D^2}$", "color": "blue", "marker": "o"},
                     "fit": {"label": r"$\propto N_{\rm half}^{-%.2f}$" % b, "color": "blue", "marker": None,
                             "line": ":"},
                     "gap": {"label": r"$\Delta D^2$", "color": "vermillion", "marker": None, "line": "--"}}}


def scaling_summary(probes):
    fits = {p: scaling_fit(r) for p, r in probes.items()}
    ok = {p: f for p, f in fits.items() if f}
    b = np.array([f["beta"] for f in ok.values()])
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(b, (2000, len(b))), 1) if len(b) else np.array([np.nan])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    need = np.array([f["n_need"] for f in ok.values()])
    return {"n_probes": len(probes), "n_fitted": len(ok), "not_fitted": sorted(set(fits) - set(ok)),
            "median_beta": float(np.median(b)) if len(b) else None, "median_beta_95": [float(lo), float(hi)],
            "more_events_sharpen": bool(lo > 0), "resolved_F1": sum(f["resolved_F1"] for f in ok.values()),
            "n_need_finite": int(np.isfinite(need).sum()),
            # the fixed-bin variant at F = 1 against compute's measure (design review 2026-12-08, 2nd)
            "F1_same_P_true_as_compute": sum(r["F"]["1.0"]["P_true"] == r["compute"]["P_true"]
                                             for r in probes.values() if "compute" in r),
            "F1_same_P_and_replicate_as_compute": sum(
                (r["F"]["1.0"]["P_true"], r["F"]["1.0"]["P_true_replicate"]) ==
                (r["compute"]["P_true"], r["compute"]["P_true_replicate"]) for r in probes.values() if "compute" in r),
            "resolved_compute": sum(r["compute"]["P_true"] == r["compute"]["P_true_replicate"] and
                                    r["compute"]["gap"] > r["compute"]["resolution"]
                                    for r in probes.values() if "compute" in r),
            "n_need_quartiles": np.percentile(need[np.isfinite(need)], [25, 50, 75]).tolist()
            if np.isfinite(need).any() else None,
            "per_probe": ok}


def resolved(v, arm):
    """the prediction's closest process is resolved: the same in both replicates and its gap to the runner-up above
    the replicate spread (step 6/7 gate, applied per probe)"""
    a = v[arm]
    return a["P_pred_replicate"] == a["P_pred"] and a["D_pred_2nd"] - a["D_pred_Ppred"] > a["resolution"]


def probes_all(ds):
    """every probe of every group's file with a result, as (group, name, record)"""
    return [(g, k, v) for g, d in ds.items() for k, v in d["probes"].items() if "error" not in v]


def spec(ds, arm):
    """tools/plot.py panels spec for one network (D877: both matches, and the copy question), one point per held-out
    process. Left: D2(pred, P_pred) against D2(true, P_true), the two closest-process matches. Right: D2(pred, P_pred)
    against D2(pred, true) (pred on R1, truth on R2: independent samples like a candidate), y = x: below it the
    prediction is nearer a pretraining process than its own truth. Marker: filled circle P_pred = P_true, open square
    P_pred != P_true. Error bars: the replicate spread of each ranking (truth's on x left, prediction's on y), left out
    where it is undefined. Log axes, no point dropped"""
    recs = []
    for _, _, v in probes_all(ds):
        a = v[arm]
        kind = "same" if a["P_pred"] == v["P_true"] else "diff"
        ye = {"yerr": a["resolution"]} if np.isfinite(a["resolution"]) else {}
        xe = {"xerr": v["resolution"]} if np.isfinite(v["resolution"]) else {}
        recs.append(dict(panel=0, arm=kind, x=v["D_true_Ptrue"], y=a["D_pred_Ppred"], **ye, **xe))
        recs.append(dict(panel=1, arm=kind, x=a["D_pred_truth_rep"], y=a["D_pred_Ppred_rep_bins"], **ye))
    v = np.array([r[k] for r in recs for k in ("x", "y")])
    assert np.isfinite(v).all() and (v > 0).all(), "a D2 the log axes cannot show reached the figure"
    lo, hi = float(v.min() / 1.5), float(v.max() * 1.5)
    recs += [{"panel": 1, "arm": "diag", "x": lo, "y": lo}, {"panel": 1, "arm": "diag", "x": hi, "y": hi}]
    arms = {"same": {"label": r"$P_{\rm pred} = P_{\rm true}$", "color": "blue", "marker": "o", "line": "",
                     "err_light": True},
            "diff": {"label": r"$P_{\rm pred} \neq P_{\rm true}$", "color": "orange", "marker": "s", "line": "",
                     "open": True, "err_light": True},
            "diag": {"label": "$y = x$", "color": "grey", "marker": None, "line": "--", "key": True}}
    lab = ARMS[arm][0]
    return {"kind": "panels", "out": f"analysis/extrap_explain/figs/mimic_match_{arm}", "records": recs,
            "arms": arms, "panel_loc": "upper right", "ncols": 2, "xscale": "log", "yscale": "log",
            "xlim": [lo, hi], "ylim": [lo, hi],
            "panels": [{"label": lab, "xlabel": r"$D^2(\mathrm{true}, P_{\rm true})$"},
                       {"label": lab, "xlabel": r"$D^2(\mathrm{pred}, \mathrm{true})$"}],
            "ylabel": r"$D^2(\mathrm{pred}, P_{\rm pred})$"}


def summary(ds):
    """per network: probes, resolved, below y = x (copies), below by more than the replicate spread, P_pred = P_true;
    per group the same counts; the truth's own resolution"""
    P = probes_all(ds)
    cc = {n: c for d in ds.values() for n, c in d.get("candidate_class", {}).items()}
    mult = lambda c: c.split("_")[0]     # number of particles of a class key "<n>_tree|loop"
    out = {"n": len(P),
           "P_true_other_multiplicity": sum(mult(cc[v["P_true"]]) != mult(v["class"]) for _, _, v in P), "errors": {f"{g}:{k}": v["error"] for g, d in ds.items() for k, v in d["probes"].items()
                                   if "error" in v},
           "true_resolved": sum(v["P_true_replicate"] == v["P_true"] and v["D_true_2nd"] - v["D_true_Ptrue"] >
                                v["resolution"] for _, _, v in P),
           "copy_control_found": sum(v["copy"]["P_pred"] == v["P_true_2nd"] for _, _, v in P)}
    for arm in ARMS:
        c = lambda S: {"n": len(S), "resolved": sum(resolved(v, arm) for v in S),
                       "copies": sum(v[arm]["D_pred_Ppred_rep_bins"] < v[arm]["D_pred_truth_rep"] for v in S),
                       "copies_beyond_spread": sum(v[arm]["D_pred_truth_rep"] - v[arm]["D_pred_Ppred_rep_bins"] >
                                                   v[arm]["resolution"] for v in S),
                       "copies_beyond_spread_resolved": sum(resolved(v, arm) and v[arm]["D_pred_truth_rep"] -
                                                            v[arm]["D_pred_Ppred_rep_bins"] > v[arm]["resolution"]
                                                            for v in S),
                       "P_pred_is_P_true": sum(v[arm]["P_pred"] == v["P_true"] for v in S),
                       "P_pred_other_multiplicity": sum(mult(cc[v[arm]["P_pred"]]) != mult(v["class"]) for v in S)}
        out[arm] = c([v for _, _, v in P])
        out[arm]["groups"] = {g: c([v for gg, _, v in P if gg == g]) for g in ds}
    return out


def outcome(v, arm):
    """the design's copy test per probe (design passed 2026-12-08T11:13): 'pretraining' = the prediction is nearer
    its closest pretraining process than its own truth by more than the replicate spread, that closest process
    resolved; 'truth' = it is at least as near its own truth (on or above y = x); else 'undecided'"""
    a = v[arm]
    if a["D_pred_Ppred_rep_bins"] >= a["D_pred_truth_rep"]:
        return "truth"
    return "pretraining" if resolved(v, arm) and a["D_pred_truth_rep"] - a["D_pred_Ppred_rep_bins"] > a["resolution"] \
        else "undecided"


def share_spec(ds, arm):
    """tools/plot.py stack spec: per held-out group (and all of them) the share of its processes whose zero-shot
    prediction is closer to its own truth / undecided / closer to a pretraining process (Joaquin 2026-12-08: the D2
    scatter was 'incomprehensible'); every network on one 0-1 axis"""
    P = probes_all(ds)
    G = [g for g in GROUP_LABEL if g in ds]
    rows = [(GROUP_LABEL[g], [v for gg, _, v in P if gg == g]) for g in G] + [("all", [v for _, _, v in P])]
    recs = [{"arm": o, "group": i, "y": sum(outcome(v, arm) == o for v in S) / len(S)}
            for i, (_, S) in enumerate(rows) for o in ("truth", "undecided", "pretraining")]
    arms = {"truth": {"label": "closer to own truth", "color": "blue"},
            "undecided": {"label": "not resolved", "color": "grey"},
            "pretraining": {"label": "closer to a pretraining process", "color": "vermillion"}}
    return {"kind": "stack", "out": f"analysis/extrap_explain/figs/mimic_share_{arm}", "records": recs, "arms": arms,
            "groups": [r for r, _ in rows], "xlim": [0, 1], "xlabel": r"$N_{\rm outcome}/N_{\rm group}$",
            "process": ARMS[arm][0], "process_loc": "upper right", "row_in": 0.45, "ncol": 1, "legend_pt": "min"}


def share_both_spec(tags=("", "_rw"), labels=("as generated", "reweighted"), out="mimic_share_both"):
    """the share figure, both networks side by side, the step-3 (plain) and the reweighted measure as two bars per
    group, the reweighted one hatched (main session 2026-12-08: one figure, physics names for groups and bars)"""
    ds = {t: {g: json.load(open(f)) for g in GROUP_LABEL
              for f in [os.path.join(HERE, "data", f"mimic_measure{t}_{g}.json")] if os.path.exists(f)}
          for t in tags}
    for t, d in ds.items():   # a plain file holding reweighted numbers (or the reverse) would swap the bars
        assert all(bool(g.get("reweighted")) == (t != "") for g in d.values()), t
    recs = [dict(r, set=k, panel=i) for i, arm in enumerate(ARMS) for k, t in enumerate(tags)
            for r in share_spec(ds[t], arm)["records"]]
    sp = share_spec(ds[tags[0]], next(iter(ARMS)))
    sp.pop("process")
    return dict(sp, records=recs, out=f"analysis/extrap_explain/figs/{out}",
                panels=[{"label": ARMS[a][0]} for a in ARMS], legend_panel=1, legend="upper right",
                process_loc="upper left",
                sets=[{"label": labels[0]}, {"label": labels[1], "hatch": "///"}])


def draw(a):
    ds = {g: json.load(open(f)) for g in GROUP_LABEL
          for f in [os.path.join(HERE, "data", f"mimic_measure{a.tag}_{g}.json")] if os.path.exists(f)}
    assert all(bool(d.get("reweighted")) == (a.tag in ("_rw", "_stageb")) for d in ds.values()), "tag and measure disagree"
    if a.tag == "_rw":
        sp = os.path.join(HERE, "figs", "mimic_share_both.spec.json")
        json.dump(share_both_spec(), open(sp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)
    if a.tag == "_stageb":   # step 8 stage B: the same shares at the stored events and with the grown ones
        sp = os.path.join(HERE, "figs", "mimic_share_stageb.spec.json")
        json.dump(share_both_spec(("_rw", "_stageb"), ("stored events", "up to 10x events"), "mimic_share_stageb"),
                  open(sp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)
    print(json.dumps(summary(ds), indent=1))
    for arm in ARMS:     # one figure per network: the two matches side by side, then the copy question
        sp = os.path.join(HERE, "figs", f"mimic_match_{arm}{a.tag}.spec.json")
        json.dump(dict(spec(ds, arm), out=f"analysis/extrap_explain/figs/mimic_match_{arm}{a.tag}"), open(sp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)
        sp = os.path.join(HERE, "figs", f"mimic_share_{arm}{a.tag}.spec.json")
        json.dump(dict(share_spec(ds, arm), out=f"analysis/extrap_explain/figs/mimic_share_{arm}{a.tag}"), open(sp, "w"),
                  indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)


# Main session 2026-12-08, after Joaquin found the D2 scatter "incomprehensible": a few held-out processes spanning
# the outcomes, each shown as distributions: truth, the quantum-numbers network's zero-shot prediction and the
# prediction's closest pretraining process (P_pred), along the observable where truth and P_pred differ most.
EXAMPLES = [("newcomb", "v4_dg_cxsuz"), ("legs", "v4_gg_acsxwm"), ("interp", "dc_gs_svtvtx"), ("dan_new", "dc_ddx_zzz")]
# Joaquin 2026-12-08 13:44 (copies unrelated to their target): the two copies are now the clearest of COPY_CANDIDATES
# whose P_pred is related to the probe (d g -> c~ s u Z from u g -> c c~ u Z: same initial state, three quarks and a Z;
# g g -> gamma c s~ W- from d g -> gamma u W-: a gluon in, gamma W- and a quark out); before: g g -> ZH (1-loop) from
# b b~ -> W+W-, e+e- -> c c~ g (1-loop) from u d~ -> e+ g nu_e
# cold read 2026-12-08: e-e+ -> gamma nu nu~ ZZ read as neither copy nor no copy; of the next copies read
# (v4_epem_ddxz_nlo, v4_epem_ccxg_nlo, dc_dux_wpwmwm, dc_sxsx_gsxsx, data/mimic_examples.json) e+e- -> c c~ g at one
# loop is the clearest; legend and process label placed in each figure's empty corners, so y follows the data
EX_LOC = {"dc_gs_svtvtx": ("upper right", "lower left"), "v4_dg_cxsuz": ("upper left", "lower left"), "v4_gg_acsxwm": ("upper left", "lower left"), "v4_gg_zh_loop": ("lower left", "upper right"), "v4_epem_ccxg_nlo": ("upper right", "lower left"),
          "dc_ddx_zzz": ("upper right", "lower left")}

# Joaquin 2026-12-08 13:44: "it would be much more relevant if out of the "copied" processes we looked at one that had
# anything to do with the target": the quantum-numbers network's pretraining-like probes whose P_pred shares the
# initial state, most final particles or the topology with the probe, read to pick the two clearest
COPY_CANDIDATES = [("dan_new", "dc_dux_wpwmwm"), ("interp", "dc_sxsx_gsxsx"), ("interp", "dc_sxsx_sxsxa"),
                   ("loop", "v4_uux_ccxz_qcdborn_nlo"), ("newcomb", "v4_dg_cxsuz"), ("newcomb", "v4_ds_dggs"),
                   ("legs", "v4_usx_cxuwpz"), ("legs", "v4_us_cuwmz"), ("legs", "v4_us_dhswp"),
                   ("legs", "v4_gg_acsxwm")]
# d d~ -> ZZZ stays on ln t_min, the observable of the figure Joaquin asked about (2026-12-08 13:44, "that last bin")
EX_OBS = {"dc_ddx_zzz": 2, "dc_gs_svtvtx": 1}   # g s -> s nu nu~ likewise on ln y_min, as sent
EX_ARM = "v4_qn"
OBS = [r"$\sum m_f/\sqrt{s}$", r"$\ln y_{\min}$", r"$\ln t_{\min}$"]
# Joaquin 2026-12-08: "It's not clear at all what the y axis shows and why": the whole formula on the axis. Each curve's
# mean over the probe's events is subtracted (the shape along x is compared, not the overall size); s^(n-2) makes
# |M|^2 dimensionless, so processes of different multiplicity n and events of different s sit on one axis
YLAB = (r"$\delta = \langle\ln(|\mathcal{M}|^2 s^{n-2})\rangle_{\rm bin}$" "\n"
        r"$-\,\langle\ln(|\mathcal{M}|^2 s^{n-2})\rangle_{\rm all}$")


def ex_profiles(x, f, edges, nmin=NMIN, keep=None):
    """per observable j: per bin of edges[j] the event count, mean x_j, mean f (NaN under nmin events) and the standard
    deviation of f; keep[j] (a mask of the events) restricts observable j to those events"""
    out = []
    for j, e in enumerate(edges):
        k = np.ones(len(x), bool) if keep is None else keep[j]
        b = np.searchsorted(e, x[k, j])
        c = np.bincount(b, minlength=len(e) + 1).astype(float)
        mx = np.bincount(b, x[k, j], minlength=len(e) + 1) / np.maximum(c, 1)
        s1, s2 = np.bincount(b, f[k], minlength=len(e) + 1), np.bincount(b, f[k] ** 2, minlength=len(e) + 1)
        mf = np.where(c >= nmin, s1 / np.maximum(c, 1), np.nan)
        sd = np.where(c >= nmin, np.sqrt(np.maximum(s2 / np.maximum(c, 1) - mf ** 2, 0)), np.nan)
        out.append((c, mx, mf, sd))
    return out


def ex_matched(xp, xc, fc, nbin, nsub=NSUB):
    """matched on nbin equal-population bins of the probe's xp (the examples' bins)"""
    return matched(xp, xc, fc, np.quantile(xp, np.linspace(0, 1, nbin + 1)[1:-1]), nsub)


def lim(y, pad=0.2):
    """an axis range holding every value with `pad` of the span on each side (whole markers inside the frame)"""
    lo, hi = min(y), max(y)
    return [lo - pad * (hi - lo), hi + pad * (hi - lo)]


def ex_gap(o, a, b, nmin=NMIN):
    """rms over the probe's events of the level-removed difference of profiles a and b (bins both fill); NaN when they
    share under half the bins or the probe's x spans under 1e-3
    (sum m_f/sqrt(s) of a massless final state: float rounding)"""
    n = np.array(o["n"], float)
    w = n * (np.isfinite(o[a]) & np.isfinite(o[b]) & (n >= nmin))
    lo, hi = o.get("x_range", (0, 1))
    if (w > 0).sum() < len(n) / 2 or hi - lo < 1e-3:   # no spread: sum m_f/sqrt(s) of massless particles is rounding
        return np.nan
    d = np.nan_to_num(np.array(o[a], float) - np.array(o[b], float))
    d = d - (w * d).sum() / w.sum()
    return float(np.sqrt((w * d * d).sum() / w.sum()))


def examples_compute(reads_dir, pairs):
    """on the site: for each probe:P, the profiles of f = ln(|M|^2 s^(n-2)) of the probe's truth and prediction (all its
    read events) and of P's truth (its whole validation pool) in NBIN equal-population bins of the probe's own events
    per observable, and each observable's level-removed squared distance between the truth and P (the D2 term)"""
    from analysis.common.readers import find_pool
    npz = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(reads_dir, "*", "*.npz")) if ".prev" not in f}
    sq = dict(candidates(os.path.join(ROOT, "recipes/catalog_v4_train.yaml")))
    out = {}
    for pr, P in (q.split(":") for q in pairs):
        z = np.load(npz[pr])
        pool = str(z["pool"])
        if not os.path.exists(pool):
            pool = os.path.join(os.environ["DATA_DIR"], os.path.basename(pool))
        mom, amp, npart = load_rows(pool, rows=np.asarray(z["pool_row"]))
        x, s = kin(mom)
        logF = np.asarray(z["logF"], np.float64) if len(z["logF"]) else np.zeros(len(x))
        ft = dimless(np.asarray(z["t"], np.float64) - logF, s, npart)
        fq = dimless(np.asarray(z["q"], np.float64) - logF, s, npart)
        cm, ca, cn = load_rows(find_pool(P, sq[P], role="val"))
        ok = ca > 0
        cx, cs = kin(cm[ok])
        fc = dimless(np.log(ca[ok]), cs, cn)
        edges = [np.quantile(x[:, j], np.linspace(0, 1, NBIN + 1)[1:-1]) for j in range(x.shape[1])]
        T, Q, C = (ex_profiles(xx, ff, edges) for xx, ff in ((x, ft), (x, fq), (cx, fc)))
        # Joaquin 2026-12-08 on the last bin of d d~ -> ZZZ: a wide bin (the two open edge bins above all) holds P's
        # events at other x than the probe's (P's own sampler), so its mean f is read at another x; P_rw is P's
        # profile reweighted to the probe's x distribution within each bin
        RW = [ex_matched(x[:, j], cx[:, j], fc, NBIN) for j in range(x.shape[1])]
        rec = {"n_probe": len(x), "n_P": int(ok.sum()), "obs": []}
        for j in range(x.shape[1]):
            w = T[j][0] * np.isfinite(C[j][2]) * np.isfinite(T[j][2])
            d = np.nan_to_num(T[j][2] - C[j][2])
            d = d - (w * d).sum() / w.sum()
            rec["obs"].append({"x": T[j][1].tolist(), "n": T[j][0].tolist(), "true": T[j][2].tolist(),
                               "pred": Q[j][2].tolist(), "P": C[j][2].tolist(), "nP": C[j][0].tolist(),
                               "xP": C[j][1].tolist(), "sdP": C[j][3].tolist(), "sd_true": T[j][3].tolist(),
                               "P_rw": RW[j][0].tolist(), "cover_rw": RW[j][1].tolist(),
                               "x_range": [float(x[:, j].min()), float(x[:, j].max())],
                               "d2_true_P": float((w * d * d).sum() / w.sum()), "share_P": float(w.sum() / len(x))})
        out[pr] = rec
    return out


EX_SRC = r"""
import json, sys
from analysis.extrap_explain.mimic_measure import examples_compute
print("MIMICEX " + json.dumps(examples_compute(sys.argv[1], sys.argv[2:])))
"""


def process_tex(name):
    """mimic_figs.tex, the one-loop pools (_nlo, _loop) marked"""
    from analysis.extrap_explain.mimic_figs import tex
    return tex(name.removesuffix("_nlo").removesuffix("_qcdborn")) + (" (1-loop)" if name.endswith(("_nlo", "_loop")) else "")


def examples(a):
    """the example figures: fetch the profiles from CC (a CPU job: call again once it has ended), then one figure per
    probe on the observable where its truth and P_pred differ most"""
    from analysis.common.readers import site_python
    dst = os.path.join(HERE, "data", "mimic_examples.json")
    d = json.load(open(dst)) if os.path.exists(dst) else {"pairs": [], "profiles": {}}
    ds = {g: json.load(open(os.path.join(HERE, "data", f"mimic_measure_{g}.json"))) for g, _ in EXAMPLES + COPY_CANDIDATES}
    pairs = [f"{p}:{ds[g]['probes'][p][EX_ARM]['P_pred']}" for g, p in dict.fromkeys(EXAMPLES + COPY_CANDIDATES)]
    # read again a profile written before the reweighted P profile (P_rw) existed
    new = [q for q in pairs if "P_rw" not in d["profiles"].get(q.split(":")[0], {"obs": [{}]})["obs"][0]]
    if new:   # only the probes not read yet (a CPU job: call again once it has ended)
        rd = ds[EXAMPLES[0][0]]["reads"][EX_ARM]
        d["profiles"].update(site_python(EX_SRC, [rd] + new, "MIMICEX", job=True))
        json.dump(d, open(dst, "w"))
    d["pairs"] = pairs
    for pair in d["pairs"]:
        pr, P = pair.split(":")
        r = d["profiles"][pr]
        # P reweighted to the probe's x distribution inside each bin (ex_matched)
        obs = [dict(o, P=o.get("P_rw", o["P"])) for o in r["obs"]]
        j = EX_OBS.get(pr, int(np.nanargmax([ex_gap(o, "true", "P") for o in obs])))   # where truth and P differ most
        o = obs[j]
        n = np.array(o["n"])
        ok = np.isfinite(o["true"]) & np.isfinite(o["P"]) & (n >= NMIN)
        w = n * ok
        lev = {k: float(np.nansum(w * np.nan_to_num(o[k])) / w.sum()) for k in ("true", "pred", "P")}
        recs = []
        for k in ("true", "pred", "P"):
            for i in np.flatnonzero(ok):
                y = o[k][i] - lev[k]
                # P's standard error of its bin mean (per-event sd / sqrt(events)): its bin-to-bin noise is read off
                # the bar (g s -> s nu nu~: ~330 events per bin at sd ~3)
                e = {"yerr": o["sdP"][i] / np.sqrt(o["nP"][i])} if k == "P" and "sdP" in o else {}
                recs.append({"arm": k, "x": o["x"][i], "y": y, **e})
                if k != "true":
                    recs.append({"arm": k, "x": o["x"][i], "y": y - (o["true"][i] - lev["true"]), "lower": True, **e})
        # cold read 2026-12-08: the prediction drawn on top (solid, filled), the pretraining process under it (dashed,
        # open), so a copy reads as the blue line running along the orange one
        arms = {"true": {"label": "true", "color": "grey", "marker": None, "lw": 2.5, "zorder": 1},
                "P": {"label": process_tex(P) + " true", "color": "vermillion", "marker": "s", "line": "--",
                      "open": True, "ms": 7, "zorder": 2},
                "pred": {"label": "zero-shot prediction", "color": "blue", "marker": "o", "ms": 4, "zorder": 3}}
        sp = os.path.join(HERE, "figs", f"mimic_example_{pr}.spec.json")
        json.dump({"kind": "metric", "out": f"analysis/extrap_explain/figs/mimic_example_{pr}", "records": recs,
                   "arms": arms, "xlabel": OBS[j], "ylabel": YLAB,
                   "lower": {"ylabel": r"$\delta - \delta_{\rm true}$", "ylim": lim([q["y"] for q in recs if q.get("lower")])}, "process": process_tex(pr), "legend": EX_LOC.get(pr, ("upper left",))[0],
                   "process_loc": EX_LOC.get(pr, (0, "lower left"))[1], "fit_top": True, "legend_pt": "min"},
                  open(sp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)
        # the plotted gaps as one number each: rms over the probe's events of the level-removed difference of two curves
        v = {k: np.nan_to_num(np.array(o[k], float)) for k in ("true", "pred", "P")}
        wn = w / w.sum()

        def rms(a_, b_):
            dd = v[a_] - v[b_]
            dd = dd - (wn * dd).sum()
            return round(float(np.sqrt((wn * dd * dd).sum())), 2)
        print(pr, "P_pred", P, "observable", OBS[j], "events probe/P", r["n_probe"], r["n_P"], "bins", int(ok.sum()),
              "rms pred-true", rms("pred", "true"), "P-true", rms("P", "true"), "pred-P", rms("pred", "P"),
              "share of probe events in bins P fills", round(o["share_P"], 3))


# Joaquin 2026-12-08 14:16 ("I don't understand what you mean by reweighting ... Explain what you are doing and why it
# is correct"): the per-event ln t_min and f of d d~ -> ZZZ (truth, quantum-numbers prediction) and of u d~ -> W+ZZ
# (its whole validation pool), so the binning can be shown three ways from the events themselves
ANAT_SRC = r"""
import glob, json, os, sys
import numpy as np
from analysis.common.readers import find_pool
from analysis.extrap_explain.mimic_measure import kin, dimless, load_rows, candidates, ROOT
rd, pr, P, j = sys.argv[1:5]
j = int(j)
npz = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(rd, "*", "*.npz")) if ".prev" not in f}
z = np.load(npz[pr])
pool = str(z["pool"])
if not os.path.exists(pool):
    pool = os.path.join(os.environ["DATA_DIR"], os.path.basename(pool))
mom, amp, npart = load_rows(pool, rows=np.asarray(z["pool_row"]))
x, s = kin(mom)
logF = np.asarray(z["logF"], np.float64) if len(z["logF"]) else np.zeros(len(x))
ft = dimless(np.asarray(z["t"], np.float64) - logF, s, npart)
fq = dimless(np.asarray(z["q"], np.float64) - logF, s, npart)
cm, ca, cn = load_rows(find_pool(P, dict(candidates(os.path.join(ROOT, "recipes/catalog_v4_train.yaml")))[P], role="val"))
ok = ca > 0
cx, cs = kin(cm[ok])
fc = dimless(np.log(ca[ok]), cs, cn)
r = lambda v: np.round(np.asarray(v, float), 5).tolist()
print("MIMICANAT " + json.dumps({"probe": pr, "P": P, "obs": j, "x": r(x[:, j]), "true": r(ft), "pred": r(fq), "xP": r(cx[:, j]),
                                 "fP": r(fc)}))
"""

ANAT = ["dc_ddx_zzz", "dc_gs_svtvtx"]   # the first also gets the edge-bin figure


def anatomy(a):
    """from data/mimic_anatomy_<probe>.json (ANAT_SRC on CC, the same events as the example figures): (1) for d d~ ->
    ZZZ, inside its first ln t_min bin (its lowest 5% of events, no lower edge), each process's events along ln t_min
    and f against ln t_min, the bin means marked; (2) per example the profile with P three ways: its plain mean in the
    probe's 20 bins, 100 bins of its own events at its own x, and read at the probe's x inside the 20 bins (matched)"""
    for k, pr in enumerate(ANAT):
        d = json.load(open(os.path.join(HERE, "data", f"mimic_anatomy_{pr}.json")))
        j = d.get("obs", 2)
        X = OBS[j]
        x, t, q, xP, fP = (np.array(d[k_], float) for k_ in ("x", "true", "pred", "xP", "fP"))
        e = np.quantile(x, np.linspace(0, 1, NBIN + 1)[1:-1])
        nP, nT = process_tex(d["P"]), process_tex(d["probe"])
        info = {"probe": pr, "P": d["P"], "first_edge": float(e[0]), "probe_min": float(x.min()),
                "P_below_probe_min": int((xP < x.min()).sum())}
        if k == 0:
            in0, in0P = x <= e[0], xP <= e[0]
            h = np.linspace(min(x.min(), xP.min()), e[0], 16)
            recs = []
            for arm, v in (("T", x[in0]), ("P", xP[in0P])):
                c = np.histogram(v, h)[0] / len(v) / np.diff(h)
                recs += [{"panel": 0, "arm": arm, "x": float(h[i]), "y": float(c[min(i, len(c) - 1)])}
                         for i in range(len(h))]
            for arm, xv, fv in (("T", x[in0], t[in0]), ("P", xP[in0P], fP[in0P])):
                b_ = np.searchsorted(h[1:-1], xv)
                c = np.bincount(b_, minlength=len(h) - 1)
                mx = np.bincount(b_, xv, len(h) - 1) / np.maximum(c, 1)
                mf = np.bincount(b_, fv, len(h) - 1) / np.maximum(c, 1)
                recs += [{"panel": 1, "arm": arm + "f", "x": float(mx[i]), "y": float(mf[i])}
                         for i in np.flatnonzero(c >= NMIN)]
                recs.append({"panel": 1, "arm": arm + "m", "x": float(xv.mean()), "y": float(fv.mean())})
            sl = {k_: float(np.polyfit(xv, fv, 1)[0]) for k_, xv, fv in (("T", x[in0], t[in0]), ("P", xP[in0P], fP[in0P]))}
            arms = {"T": {"label": nT, "color": "grey", "marker": None, "step": True, "lw": 2.5},
                    "P": {"label": nP, "color": "vermillion", "marker": None, "line": "--", "step": True},
                    "Tf": {"label": nT, "color": "grey", "marker": None, "lw": 2.5},
                    "Pf": {"label": nP, "color": "vermillion", "marker": "s", "line": "--", "open": True},
                    "Tm": {"label": nT + ", bin mean", "color": "grey", "marker": "D", "line": "", "ms": 9},
                    "Pm": {"label": nP + ", bin mean", "color": "vermillion", "marker": "D", "line": "", "ms": 9}}
            sp1 = {"kind": "panels", "out": f"analysis/extrap_explain/figs/mimic_edge_bin_{pr}", "records": recs,
                   "arms": arms, "ncols": 2, "sharey": False, "legend_each": True, "panel_loc": "lower right",
                   "legend_pt": "min",
                   "panels": [{"label": "", "ylabel": r"$N^{-1}\,\mathrm{d}N/\mathrm{d}\ln t_{\min}$"},
                              {"label": "", "ylabel": r"$f=\ln(|\mathcal{M}|^2 s^{n-2})$"}],
                   "xlabel": X}
            fT = np.polyval(np.polyfit(x[in0], t[in0], 1), xP[in0P].mean())   # the truth's line at P's mean x
            info.update({"n_bin": [int(in0.sum()), int(in0P.sum())], "mean_x": [float(x[in0].mean()),
                         float(xP[in0P].mean())], "mean_f": [float(t[in0].mean()), float(fP[in0P].mean())],
                         "slope": sl, "P_minus_truth_at_P_mean_x": float(fP[in0P].mean() - fT)})
            _plot(sp1)
        T, Q, C = (ex_profiles(xx[:, None], ff, [e])[0] for xx, ff in ((x, t), (x, q), (xP, fP)))
        M_ = matched(x, xP, fP, e)[0]
        eF = np.quantile(xP, np.linspace(0, 1, 101)[1:-1])
        CF = ex_profiles(xP[:, None], fP, [eF])[0]
        lev = lambda prof, edges: float(np.nanmean(prof[np.searchsorted(edges, x)]))   # mean over the probe's events
        curves = {"true": (T[1], T[2] - lev(T[2], e)), "pred": (T[1], Q[2] - lev(Q[2], e)),
                  "P20": (T[1], C[2] - lev(C[2], e)), "P100": (CF[1], CF[2] - lev(CF[2], eF)),
                  "Prw": (T[1], M_ - lev(M_, e))}
        recs2 = [{"panel": 0, "arm": k_, "x": float(xx), "y": float(yy)} for k_, (xs, ys) in curves.items()
                 for xx, yy in zip(xs, ys) if np.isfinite(yy)]
        # cold read 2026-12-08: the 20 bins pile up in the 100-bin curve's wider range; each 20-bin curve minus the
        # truth in a second panel, on its own x range (the 100-bin curve has no truth at its own x)
        recs2 += [{"panel": 1, "arm": k_, "x": float(xx), "y": float(yy - yt)} for k_ in ("pred", "P20", "Prw")
                  for xx, yy, yt in zip(curves[k_][0], curves[k_][1], curves["true"][1]) if np.isfinite(yy - yt)]
        arms2 = {"true": {"label": nT + " true", "color": "grey", "marker": None, "lw": 2.5, "zorder": 1},
                 "pred": {"label": "zero-shot prediction", "color": "blue", "marker": "o", "ms": 4, "zorder": 2},
                 "P20": {"label": nP + ", 20 bins", "color": "vermillion", "marker": "s", "line": "", "open": True,
                         "ms": 7, "zorder": 3},
                 "P100": {"label": nP + ", 100 bins", "color": "orange", "marker": None, "line": "-", "zorder": 2},
                 "Prw": {"label": nP + ", 20 bins, reweighted", "color": "vermillion", "marker": "o", "line": "",
                         "open": True, "ms": 11, "zorder": 4}}
        sp2 = {"kind": "panels", "out": f"analysis/extrap_explain/figs/mimic_binning_{pr}", "records": recs2,
               "arms": arms2, "ncols": 2, "sharey": False, "xlabel": X, "legend": "upper right", "legend_pt": "min",
               "panel_loc": "lower left",
               "panels": [{"label": "", "ylabel": YLAB}, {"label": "", "ylabel": r"$\delta - \delta_{\rm true}$"}]}
        _plot(sp2)
        dP20 = np.array(curves["P20"][1]) - np.array(curves["true"][1])
        dRw = np.array(curves["Prw"][1]) - np.array(curves["true"][1])
        info.update({"P20_minus_true": np.round(dP20, 2).tolist(), "Prw_minus_true": np.round(dRw, 2).tolist(),
                     "rms_P20_true": float(np.sqrt(np.nanmean((dP20 - np.nanmean(dP20)) ** 2))),
                     "rms_Prw_true": float(np.sqrt(np.nanmean((dRw - np.nanmean(dRw)) ** 2)))})
        print(json.dumps(info))


def _plot(sp):
    f = os.path.join(ROOT, sp["out"] + ".spec.json")
    json.dump(sp, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), f], check=True)


FETCH_SRC = r"""
import json, os, sys
out = {}
tag = sys.argv[1].lstrip("=")
for g in sys.argv[2:]:
    d = json.load(open(os.path.join(os.environ["SCRATCH"], f"mimic_measure{tag}_{g}.json")))
    # the per-candidate D2 lists (hundreds per probe) stay on the site: draw and summary read only the scalars
    for v in d["probes"].values():
        for k in ("true", "true_replicate"):
            v.pop(k, None)
        for arm in d["reads"]:
            if arm in v:
                v[arm].pop("cand", None)
    out[g] = d
print("MIMIC " + json.dumps(out))
"""


# D918 (Joaquin 2026-12-09, "4. Yes"): the answer per held-out process is the set of pretraining processes within the
# measure's half-to-half spread of the closest, not the single closest. Read on CC from compute's own per-candidate
# D2 lists ($SCRATCH/mimic_measure<tag>_<G>.json, kept there by FETCH_SRC), plain and reweighted
SETS_SRC = r"""
import json, os, sys
import numpy as np
from analysis.extrap_explain.mimic_measure import near_set, null_copy
out = {}
tags = sys.argv[1].lstrip("=").split(",")   # the result sets, e.g. "=,_rw" (stage A) or "=_stageb,_stagebctl"
for tag in tags:
    for g in sys.argv[2:]:
        d = json.load(open(os.path.join(os.environ["SCRATCH"], f"mimic_measure{tag}_{g}@V@.json")))
        names = d["candidate_names"]["all"]
        pr = {}
        for k, v in d["probes"].items():
            if "error" in v or "true" not in v:
                continue
            r = {"S_true": near_set(names, v["true"], v["resolution"])}
            for arm in d["reads"]:
                r[arm] = near_set(names, v[arm]["cand"], v[arm]["resolution"])
            # false-copy null (design review 2026-12-09): the truth's other half R2 as a stand-in prediction; it
            # 'copies' when its distance to its own R1 truth exceeds its closest candidate's by more than the spread
            r["null_copy"] = null_copy(v["noise"], v["true_replicate"], v["resolution"])
            pr[k] = r
        out[f"{tag}:{g}"] = pr
print("MIMICSETS " + json.dumps(out))
"""


# the candidate list's version: '' (v2, before 9ff1819ea) or '_v3' (the mass variants among the candidates): every
# file the sets read takes it (mimic_measure<tag>_<G><V>.json, data/mimic_sets<V>.json, figs/mimic_*_sets<V>)
MM_V = os.environ.get("MM_V", "")
SETS_GROUPS = [g for g in GROUP_LABEL if g != "s4b"]   # step 8's six groups (s4b's sets are s4b_copy_read's)


def near_set(names, D, res):
    """D918: the candidates within res of the closest finite D2 (inf = the candidate does not cover the probe's bins);
    None when the spread res is undefined or no candidate is finite"""
    D = np.asarray(D, float)
    if not np.isfinite(res) or not np.isfinite(D).any():
        return None
    return [n for n, x in zip(names, D) if x <= D[np.isfinite(D)].min() + res]


def null_copy(noise, rep, res):
    """the false-copy null of one probe: the truth's second half as a stand-in prediction 'copies' when its distance
    to its own first half exceeds its closest candidate's by more than the spread; None (counted apart) when the noise
    is inf (an edge bin only one half fills, 965ba63d1), the spread undefined or no candidate finite"""
    rep = np.asarray(rep, float)
    if not (np.isfinite(noise) and np.isfinite(res) and np.isfinite(rep).any()):
        return None
    return bool(noise - rep[np.isfinite(rep)].min() > res)


def chance_overlap(pairs):
    """the overlap expected by chance within a group (design review 2026-12-09): each prediction's set against the
    truth sets of the group's other probes; returns (expected count, binomial spread) over the probes with both sets"""
    P = [(st, sp) for st, sp in pairs if st is not None and sp is not None]
    p = [np.mean([bool(set(sp) & set(st2)) for j, (st2, _) in enumerate(P) if j != i]) for i, (_, sp) in enumerate(P)
         if len(P) > 1]
    return float(np.sum(p)), float(np.sqrt(np.sum([q * (1 - q) for q in p])))


def sets_of(v, S, arm):
    """per probe and network under D918: the truth's set S_true and the prediction's set S_pred (pretraining processes
    within the half-to-half spread of each one's closest); 'overlap' = the two sets share a process; the copy outcome
    with the set in place of the single closest: 'pretraining' when the prediction is nearer its closest pretraining
    process than its own truth by more than the spread (the set makes the closest-process identity question moot),
    'truth' when at least as near its own truth, else 'undecided'; controls: each replicate's closest inside its set"""
    a, St, Sp = v[arm], S["S_true"], S[arm]
    o = ("truth" if a["D_pred_Ppred_rep_bins"] >= a["D_pred_truth_rep"] else
         "pretraining" if a["D_pred_truth_rep"] - a["D_pred_Ppred_rep_bins"] > a["resolution"] else "undecided")
    return {"outcome": o, "overlap": None if St is None or Sp is None else bool(set(St) & set(Sp)),
            "n_true": None if St is None else len(St), "n_pred": None if Sp is None else len(Sp),
            "rep_true_in": None if St is None else v["P_true_replicate"] in St,
            "rep_pred_in": None if Sp is None else a["P_pred_replicate"] in Sp}


def sets_read(a):
    """fetch the sets (CC CPU job: call again once ended) into data/mimic_sets<MM_V>.json, then per tag, group and
    network the counts of the D918 measure (sets_of)"""
    global MM_V
    if a.mm_v is not None:
        MM_V = a.mm_v
    from analysis.common.readers import site_python
    dst = os.path.join(HERE, "data", f"mimic_sets{MM_V}.json")
    if not os.path.exists(dst) or a.refetch:
        json.dump(site_python(SETS_SRC.replace("@V@", MM_V), ["=,_rw"] + list(SETS_GROUPS), "MIMICSETS", job=True),
                  open(dst, "w"))
    S = json.load(open(dst))
    out = {}
    for tag in ("", "_rw"):
        ds = {g: json.load(open(os.path.join(HERE, "data", f"mimic_measure{tag}_{g}{MM_V}.json"))) for g in SETS_GROUPS}
        for arm in ARMS:
            rows = {g: [sets_of(v, S[f"{tag}:{g}"][k], arm) for k, v in d["probes"].items()
                        if "error" not in v and k in S[f"{tag}:{g}"]] for g, d in ds.items()}
            rows["all"] = [r for g in SETS_GROUPS for r in rows[g]]
            nulls = {g: [S[f"{tag}:{g}"][k]["null_copy"] for k, v in d["probes"].items()
                         if "error" not in v and k in S[f"{tag}:{g}"]] for g, d in ds.items()}
            nulls["all"] = [x for g in SETS_GROUPS for x in nulls[g]]
            pairs = {g: [(S[f"{tag}:{g}"][k]["S_true"], S[f"{tag}:{g}"][k][arm]) for k, v in d["probes"].items()
                         if "error" not in v and k in S[f"{tag}:{g}"]] for g, d in ds.items()}
            ch = {g: chance_overlap(pairs[g]) for g in SETS_GROUPS}
            ch["all"] = (sum(c[0] for c in ch.values()), float(np.sqrt(sum(c[1] ** 2 for c in ch.values()))))
            ocs = {g: [sets_of(v, S[f"{tag}:{g}"][k], arm)["outcome"] for k, v in d["probes"].items()
                       if "error" not in v and k in S[f"{tag}:{g}"]] for g, d in ds.items()}
            ocs["all"] = [x for g in SETS_GROUPS for x in ocs[g]]
            out[f"{tag or 'plain'}:{arm}"] = {g: {
                # null and pretraining-like counted over the same probes, those with a defined null
                "null_defined": sum(x is not None for x in nulls[g]), "null_copy": sum(x is True for x in nulls[g]),
                **{f"{o}_null_defined": sum(c == o for c, x in zip(ocs[g], nulls[g]) if x is not None)
                   for o in ("truth", "undecided", "pretraining")}, "overlap_chance": ch[g][0], "overlap_chance_spread": ch[g][1],
                "n": len(R), **{o: sum(r["outcome"] == o for r in R) for o in ("truth", "undecided", "pretraining")},
                "overlap": sum(r["overlap"] is True for r in R), "set_undefined": sum(r["overlap"] is None for r in R),
                "median_n_true": float(np.median([r["n_true"] for r in R if r["n_true"] is not None])),
                "median_n_pred": float(np.median([r["n_pred"] for r in R if r["n_pred"] is not None])),
                "rep_true_in": sum(r["rep_true_in"] is True for r in R),
                "rep_pred_in": sum(r["rep_pred_in"] is True for r in R)} for g, R in rows.items()}
    for name, sp in (("mimic_share_sets", sets_spec(S)), ("mimic_overlap_sets", overlap_spec(S))):
        spp = os.path.join(HERE, "figs", f"{name}{MM_V}.spec.json")
        json.dump(sp, open(spp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), spp], check=True)
    print(json.dumps(out))  # one line, after plot.py's output: tools/verify_claims.py reads the last {...} line
    return out, S


def overlap_spec(S, tag="_rw"):
    """D918's match question per group, both networks: the share of held-out processes whose prediction set shares a
    pretraining process with its truth set (solid) against the share expected by chance, each prediction set paired
    with the truth sets of the group's other processes (hatched); the reweighted measure"""
    sp = share_both_spec()
    ds = {g: json.load(open(os.path.join(HERE, "data", f"mimic_measure{tag}_{g}{MM_V}.json"))) for g in SETS_GROUPS}
    recs = []
    for i, arm in enumerate(ARMS):
        pairs = [[(S[f"{tag}:{g}"][n]["S_true"], S[f"{tag}:{g}"][n][arm]) for n, v in ds[g]["probes"].items()
                  if "error" not in v and n in S[f"{tag}:{g}"]] for g in SETS_GROUPS]
        pairs.append([p for r in pairs for p in r])
        for j, P in enumerate(pairs):
            P = [p for p in P if p[0] is not None and p[1] is not None]
            obs = sum(bool(set(a) & set(b)) for a, b in P) / len(P)
            # the 'all' row's chance is the sum of the groups' (pairs within a group only)
            ch = (sum(chance_overlap(q)[0] for q in pairs[:-1]) if j == len(pairs) - 1 else chance_overlap(P)[0]) / len(P)
            for k, y in enumerate((obs, ch)):
                recs += [{"arm": "overlap", "group": j, "y": y, "set": k, "panel": i},
                         {"arm": "disjoint", "group": j, "y": 1 - y, "set": k, "panel": i}]
    return dict(sp, records=recs, out="analysis/extrap_explain/figs/mimic_overlap_sets" + MM_V,
                xlabel=r"$N_{S_{\rm pred}\cap S_{\rm true}\neq\emptyset}/N_{\rm group}$",
                arms={"overlap": {"label": "sets share a process", "color": "blue"},
                      "disjoint": {"label": "disjoint sets", "color": "grey"}},
                sets=[{"label": "own truth"}, {"label": "other processes' truths", "hatch": "///"}])


def sets_spec(S):
    """D918's copy outcome per group in mimic_share_both's layout (both networks, plain and reweighted bars), the
    outcome read with the set in place of the single closest (sets_of)"""
    sp = share_both_spec()
    recs = []
    for i, arm in enumerate(ARMS):
        for k, tag in enumerate(("", "_rw")):
            ds = {g: json.load(open(os.path.join(HERE, "data", f"mimic_measure{tag}_{g}{MM_V}.json"))) for g in SETS_GROUPS}
            rows = [[sets_of(v, S[f"{tag}:{g}"][n], arm)["outcome"] for n, v in ds[g]["probes"].items()
                     if "error" not in v and n in S[f"{tag}:{g}"]] for g in SETS_GROUPS]
            rows.append([o for r in rows for o in r])
            recs += [{"arm": o, "group": j, "y": r.count(o) / len(r), "set": k, "panel": i}
                     for j, r in enumerate(rows) for o in ("truth", "undecided", "pretraining")]
    return dict(sp, records=recs, out="analysis/extrap_explain/figs/mimic_share_sets" + MM_V)


# step 8 stage B (D890, Joaquin "go ahead" 2026-12-08: more events for a subset of held-out processes): which pools
# need how many events. The truth's candidates per probe, closest first (cut to --topk; 0 keeps all) are read on CC from compute's stored D2 lists
STAGEB_SRC = r"""
import json, os, sys
import numpy as np
out = {}
for g in sys.argv[1:]:
    d = json.load(open(os.path.join(os.environ["SCRATCH"], f"mimic_measure_rw_{g}.json")))
    names = d["candidate_names"]["all"]
    for k, v in d["probes"].items():
        if "true" in v:
            D = np.asarray(v["true"], float)
            out[k] = [names[i] for i in np.argsort(D) if np.isfinite(D[i])]   # every candidate, closest first; stageb cuts --topk
print("MIMICSTAGEB " + json.dumps(out))
"""


# step 8 FIX (1): how long a candidate list read at fewer events must be to hold the closest and runner-up at more
# events. Read on CC from stage A's whole rankings (scaling's rank, rank_replicate): per probe and F < 1, the worst
# rank at F of F = 1's closest and runner-up (+1 = the list length that holds them), truth half and replicate half
STAGEB_CONTAIN_SRC = r"""
import glob, json, os
out = {}
for f in sorted(glob.glob(os.path.join(os.environ["SCRATCH"], "mimic_scaling_[0-9]*of*.json"))):   # v2 only (stage B's)
    d = json.load(open(f))
    for p, v in d["probes"].items():
        F1 = v["F"]["1.0"]
        out[p] = {F: [max(list(r[h]).index(i) for i in F1[h][:2]) + 1 for h in ("rank", "rank_replicate")]
                  for F, r in v["F"].items() if F != "1.0"}
print("MIMICCONTAIN " + json.dumps(out))
"""


def contain_counts(need, Ks=(10, 20, 30, 50, 100, 200)):
    """{F: {K: probes whose list of length K at F holds F = 1's closest and runner-up in both halves}} and per F the
    quartiles and maximum of the length needed (the worse half)"""
    out = {}
    for F in sorted({F for v in need.values() for F in v}, key=float):
        n = [max(v[F]) for v in need.values()]
        out[F] = {"n_probes": len(n), "held": {K: int(sum(x <= K for x in n)) for K in Ks},
                  "need_q50_q75_q90_max": [float(np.quantile(n, q)) for q in (0.5, 0.75, 0.9)] + [int(max(n))]}
    return out


def stageb_contain(a):
    """data/mimic_stageb_contain.json (the CC read, a CPU job: call again once ended) and its counts"""
    from analysis.common.readers import site_python
    dst = os.path.join(HERE, "data", "mimic_stageb_contain.json")
    if not os.path.exists(dst) or a.refetch:
        json.dump(site_python(STAGEB_CONTAIN_SRC, [], "MIMICCONTAIN", job=True), open(dst, "w"))
    print(json.dumps(contain_counts(json.load(open(dst)))))


def stageb_need(per_probe, top10, fmax):
    """the probes whose spread falls below their gap within fmax times their events (N_need / N1 <= fmax) and the
    pools that needs: each such probe's pool and each of its truth's ten closest candidates' validation pools at that
    factor (stage A subsampled both sides by the same F); a candidate shared by several probes takes the largest"""
    probes = {p: f["n_need"] / f["n1"] for p, f in per_probe.items() if np.isfinite(f["n_need"])
              and f["n_need"] / f["n1"] <= fmax}
    cands = {}
    for p, fac in probes.items():
        for c in top10.get(p, []):
            cands[c] = max(cands.get(c, 1.0), fac)
    return probes, cands


def stageb(a):
    """stage B's sizing: data/mimic_stageb.json (the CC read, a CPU job: call again once ended), then per factor cap the
    probes kept and the extra events: a probe's pool grows from its events to factor x them, a candidate's
    validation pool likewise"""
    from analysis.common.readers import site_python
    dst = os.path.join(HERE, "data", "mimic_stageb.json")
    if not os.path.exists(dst) or a.refetch:
        json.dump(site_python(STAGEB_SRC, list(GROUP_LABEL), "MIMICSTAGEB", job=True), open(dst, "w"))
    top10 = {p: v[:a.topk or None] for p, v in json.load(open(dst)).items()}
    d = json.load(open(os.path.join(HERE, "data", "mimic_scaling.json")))
    per = scaling_summary(d["probes"])["per_probe"]
    out = {"topk": a.topk, "n_probes_stage_a": len(per), "n_top10_read": sum(p in top10 for p in per)}
    nv = {c: e["n_val"] for c, (e, _) in stageb_sources({c for v in top10.values() for c in v},
                                                        [os.path.join(ROOT, f) for f in STAGEB_SOURCES]).items()}
    for fmax in (2, 5, 10):
        probes, cands = stageb_need(per, top10, fmax)
        pev = sum(max(fac - 1, 0) * d["probes"][p]["n_events"] for p, fac in probes.items())
        out[f"fmax{fmax}"] = {"n_probes": len(probes), "n_candidates": len(cands),
                              "probe_extra_events": float(pev),
                              # a candidate's validation pool size: its generating entry's n_val
                              "candidate_extra_events": float(sum(max(fac - 1, 0) * int(nv[c]) for c, fac in cands.items())),
                              "by_prefix": {k: sum(p.split("_")[0] == k for p in probes) for k in ("v4", "dc", "hd")}}
    print(json.dumps(out))


STAGEB_SOURCES = ("recipes/catalog_v4_gen_stage1.yaml", "recipes/catalog_v4_gen_stage2.yaml",
                  "recipes/catalog_v4_gen_stage3.yaml", "recipes/catalog_v4_gen_stage4.yaml",
                  "recipes/catalog_v4_gen_stage5.yaml", "recipes/catalog_daniel_all.yaml")
STAGEB_TAG = "mimicB"


def stageb_sources(names, sources):
    """{name: (its generating recipe entry, that recipe's top-level sampling)}: the first source holding it"""
    import yaml
    out = {}
    for f in sources:
        y = yaml.safe_load(open(f)) or {}
        for e in y.get("processes") or []:
            if e.get("name") in names and e["name"] not in out:
                out[e["name"]] = (e, y.get("sampling") or {})
    missing = sorted(set(names) - set(out))
    assert not missing, f"no generating recipe entry for {missing}"
    return out


def stageb_entries(extra, sources):
    """stage B's generation entries: each pool's generating recipe entry (stageb_sources; the recipe's top-level
    sampling under the entry's own, the load-time default share dropped: the stored pools carry none) as a train-role
    pool of its extra events (rounded up to 1000) under its own file name (store_tag), no val or test pool. The train
    role's seed stream is independent of the val and test pools' (mg5_pipeline_final ROLE_SEED_OFFSET)"""
    out = []
    for n, (e, top) in sorted(stageb_sources(set(extra), sources).items()):
        smp = {k: v for k, v in {**top, **(e.get("sampling") or {})}.items() if k not in ("f_default", "default_source")}
        q = {k: v for k, v in e.items() if k not in ("sampling", "n_train", "n_val", "n_test")}
        out.append({**q, **({"sampling": smp} if smp else {}), "n_train": int(-(-extra[n] // 1000) * 1000),
                    "n_val": 0, "n_test": 0, "store_tag": STAGEB_TAG})
    return out


def stageb_recipe(a):
    """write recipes/mimic_stageb.yaml: the pools stage B grows (stageb_need at the factor cap a.fmax, only those
    whose factor is above 1), a probe's test pool to factor x its events, a candidate's validation pool likewise"""
    import yaml
    d = json.load(open(os.path.join(HERE, "data", "mimic_scaling.json")))
    per = scaling_summary(d["probes"])["per_probe"]
    probes, cands = stageb_need(per, {p: v[:a.topk or None] for p, v in
                                      json.load(open(os.path.join(HERE, "data", "mimic_stageb.json"))).items()}, a.fmax)
    extra = {p: (f - 1) * d["probes"][p]["n_events"] for p, f in probes.items() if f > 1}
    srcs = [os.path.join(ROOT, f) for f in STAGEB_SOURCES]
    # a candidate's stored validation pool size is its generating entry's own n_val (trees 1e4, one-loop and
    # loop-induced 5e3), never guessed from its name
    src = stageb_sources(set(extra) | {c for c, f in cands.items() if f > 1}, srcs)
    extra.update({c: (f - 1) * int(src[c][0]["n_val"]) for c, f in cands.items() if f > 1})
    # pools whose stored sidecar's recipe id the entry does not reproduce (stageb_check) get no new events: new events
    # of another spec would not share the stored ones' distribution
    ck = os.path.join(HERE, "data", "mimic_stageb_check.json")
    drop = sorted({k.split(":")[0] for k, v in json.load(open(ck)).items() if not v[0]}) if os.path.exists(ck) else []
    extra = {k: v for k, v in extra.items() if k not in drop}
    ents = stageb_entries(extra, srcs)
    dst = os.path.join(ROOT, "recipes", "mimic_stageb.yaml")
    # the stored roles' counts, for stageb_check's identity read (the recipe id holds the event count)
    json.dump({n: [int(src[n][0]["n_val"]), int(src[n][0]["n_test"])] for n in extra},
              open(os.path.join(HERE, "data", "mimic_stageb_stored.json"), "w"), indent=0, sort_keys=True)
    with open(dst, "w") as fh:
        fh.write(f"# extrap_explain step 8 stage B (D890): mimic_measure.py stageb_recipe --fmax {a.fmax} --topk {a.topk}\n")
        yaml.safe_dump({"processes": ents}, fh, sort_keys=False)
    # B2's recipe: the grown probes alone (tools/zero_shot_parent.py --split val reads each from its train role, the
    # mimicB pool: n_val = n_test = 0, rebuild_run.stand_in_role), so no candidate pool is scored
    with open(os.path.join(ROOT, "recipes", "mimic_stageb_probes.yaml"), "w") as fh:
        fh.write(f"# extrap_explain step 8 stage B, B2 reads: mimic_measure.py stageb_recipe --fmax {a.fmax}\n")
        yaml.safe_dump({"processes": [e for e in ents if e["name"] in probes]}, fh, sort_keys=False)
    print(json.dumps({"n_entries": len(ents), "n_probes": sum(p in extra for p in probes),
                      "n_candidates": sum(c in extra for c in cands),
                      "events": sum(e["n_train"] for e in ents), "dropped_by_check": drop, "out": dst}))


# stage B's identity check (run on CC): each entry, with its stored roles' counts back (data/mimic_stageb_stored.json),
# must resolve to the stored val/test pool with the sidecar's own recipe id, so the new events share its distribution
STAGEB_CHECK_SRC = r"""
import json, os, sys, tempfile, yaml
sys.path.insert(0, os.getcwd())
from tools.audit_pools import recipe_pools
import mg5_pipeline_final as mg
ents = yaml.safe_load(open("recipes/mimic_stageb.yaml"))["processes"]
stored = json.load(open("analysis/extrap_explain/data/mimic_stageb_stored.json"))
for e in ents:
    e.update(n_train=0, n_val=stored[e["name"]][0], n_test=stored[e["name"]][1])
    e.pop("store_tag", None)
f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
yaml.safe_dump({"processes": ents}, f); f.close()
out = {}
for name, role, path, rec, _ in recipe_pools(f.name):
    sc = path + ".recipe.json"
    have = json.load(open(sc)).get("recipe_id") if os.path.exists(sc) else None
    out[f"{name}:{role}"] = [have == mg.recipe_id(rec), os.path.basename(path), have]
print("MIMICSTAGEBCHECK " + json.dumps(out))
"""


def stageb_check(a):
    """the identity check of recipes/mimic_stageb.yaml on CC (a CPU job: call again once ended)"""
    from analysis.common.readers import site_python
    r = site_python(STAGEB_CHECK_SRC, [], "MIMICSTAGEBCHECK", job=True, job_timeout=1800)
    bad = {k: v for k, v in r.items() if not v[0]}
    json.dump(r, open(os.path.join(HERE, "data", "mimic_stageb_check.json"), "w"))
    print(json.dumps({"n": len(r), "n_match": len(r) - len(bad), "mismatch": bad}))


def stageb_factors(a):
    """B3's --grow-factors: data/mimic_stageb_factors.json, {probe: factor} for stage B's probes (stageb_need at
    a.fmax, every candidate); a grown probe's factor is the one it was generated to, 1 + n_train / its stored events
    (the recipe rounds n_train up to 1000s, <= 0.1 above N_need / N1), so its candidates are cut to the same factor"""
    d = json.load(open(os.path.join(HERE, "data", "mimic_scaling.json")))
    per = scaling_summary(d["probes"])["per_probe"]
    probes, _ = stageb_need(per, json.load(open(os.path.join(HERE, "data", "mimic_stageb.json"))), a.fmax)
    nt = stageb_ntrain()
    fac = {p: (1 + nt[p] / d["probes"][p]["n_events"]) if p in nt else min(f, 1.0) for p, f in probes.items()}
    assert all(f > 1 for p, f in fac.items() if p in nt) and set(nt) <= set(fac), "B2's probes are stage B's grown ones"
    json.dump(fac, open(os.path.join(HERE, "data", "mimic_stageb_factors.json"), "w"), indent=0, sort_keys=True)
    print(json.dumps({"n_probes": len(fac), "n_grown": len(nt)}))


def stageb_read(a):
    """step 8 stage B readout (design 2026-12-17): among the 158 stage-B probes, how many have the truth's closest
    pretraining process resolved (the same in both disjoint halves, gap to the runner-up above the half-to-half
    resolution) at the stored events (_rw, stage A's compute) and with the grown events (_stageb), against 55; figure:
    gap against resolution of the 104 grown probes, before and after"""
    from tools.plot import draw as pdraw
    fac = json.load(open(os.path.join(HERE, "data", "mimic_stageb_factors.json")))
    L = lambda t: {p: v for g in GROUP_LABEL for p, v in
                   json.load(open(os.path.join(HERE, "data", f"mimic_measure{t}_{g}.json")))["probes"].items()}
    A, B = L("_rw"), L("_stageb")
    res = lambda v: ("P_true" in v and v["P_true_replicate"] == v["P_true"]
                     and v["D_true_2nd"] - v["D_true_Ptrue"] > v["resolution"])
    assert all(A[p].get("true") == B[p].get("true") for p in fac if fac[p] <= 1), "ungrown probes must read as stage A"
    out = {"n": len(fac), "threshold": 55,
           "resolved_stored": sum(res(A[p]) for p in fac), "resolved_grown": sum(res(B[p]) for p in fac),
           "grown": sum(f > 1 for f in fac.values()),
           "grown_resolved_stored": sum(res(A[p]) for p in fac if fac[p] > 1),
           "grown_resolved": sum(res(B[p]) for p in fac if fac[p] > 1),
           "grown_same_closest_halves": sum(B[p]["P_true_replicate"] == B[p]["P_true"] for p in fac if fac[p] > 1),
           "by_group": {g: [sum(res(A[p]) for p in fac if p in d), sum(res(B[p]) for p in fac if p in d), sum(p in d for p in fac)]
                        for g in GROUP_LABEL for d in [json.load(open(os.path.join(HERE, "data", f"mimic_measure_stageb_{g}.json")))["probes"]]}}
    fl = lambda x: max(float(x), 1e-4)   # a zero gap floored for the log axis (counted as unresolved)
    recs = []
    for p, f in fac.items():
        if f <= 1:
            continue
        for k, v in (("stored", A[p]), ("grown", B[p])):
            arm = k if k == "stored" else ("grown_same" if v["P_true_replicate"] == v["P_true"] else "grown_other")
            x, y = fl(v["resolution"]), fl(v["D_true_2nd"] - v["D_true_Ptrue"])
            if np.isfinite(x) and np.isfinite(y):   # an infinite resolution (no finite replicate) is counted, not drawn
                recs.append({"panel": 0, "arm": arm, "x": x, "y": y})
            else:
                out.setdefault(f"not_drawn_{k}", []).append(p)
    pdraw({"kind": "diag", "out": os.path.join(HERE, "figs", "mimic_stageb_resolved"), "records": recs,
           "diag_label": "$y=x$", "ncols": 1, "xscale": "log", "yscale": "log", "legend": "upper left",
           "arms": {"stored": {"label": "stored events", "color": "grey", "marker": "o", "open": True},
                    "grown_same": {"label": "more events, same closest", "color": "blue", "marker": "s"},
                    "grown_other": {"label": "more events, other closest", "color": "vermillion", "marker": "^"}},
           "panels": [{"label": "", "loc": "lower right"}],
           "xlabel": r"$\mathrm{med}_{\rm top\,10}\,|D_2-D_2^{\rm rep}|$", "ylabel": r"$D_2^{(2)}-D_2^{(1)}$"})
    json.dump(out, open(os.path.join(HERE, "data", "mimic_stageb_read.json"), "w"), indent=1)
    print(json.dumps(out))


def stageb_copy(a):
    """step 8 stage B copy outcome (D877's two matches) on the probes whose truth's closest is resolved with the grown
    events: does the zero-shot prediction's closest pretraining process equal the truth's (P_pred = P_true)? Grown
    (_stageb) against the matched control: the same networks (B2's parents, the large-width catcase_v4_*_large_s42
    reads) at the stored events (_stagebctl); chance: each prediction's P_pred against the P_true of its group's other
    resolved probes. Stage A's trial-1333 reads (_rw, another network) beside, in the JSON only"""
    from tools.plot import draw as pdraw
    fac = json.load(open(os.path.join(HERE, "data", "mimic_stageb_factors.json")))
    L = lambda t: {p: dict(v, group=g) for g in GROUP_LABEL for p, v in
                   json.load(open(os.path.join(HERE, "data", f"mimic_measure{t}_{g}.json")))["probes"].items()}
    A, B, C = L("_rw"), L("_stageb"), L("_stagebctl")
    for t in ("_stageb", "_stagebctl"):   # both sets read the large_s42 networks, never stage A's trial_1333
        assert all("large_s42" in r for r in json.load(open(os.path.join(HERE, "data", f"mimic_measure{t}_legs.json")))["reads"].values()), t
    res = lambda v: ("P_true" in v and v["P_true_replicate"] == v["P_true"]
                     and v["D_true_2nd"] - v["D_true_Ptrue"] > v["resolution"])
    # the control's truth side is the grown read's on every ungrown probe (the same events and reads)
    assert all(C[p]["P_true"] == B[p]["P_true"] and C[p]["v4_qn"] == B[p]["v4_qn"] for p in fac if fac[p] <= 1)
    R = [p for p in fac if res(B[p])]
    same = lambda D, p, arm: D[p][arm]["P_pred"] == D[p]["P_true"]
    rows = [[p for p in R if B[p]["group"] == g] for g in GROUP_LABEL] + [R]
    out = {"n_resolved": len(R), "probes": R, "arms": {}}
    recs = []
    for i, arm in enumerate(ARMS):
        def chance(S):   # expected P_pred = P_true when each prediction is paired with its group's other truths
            return sum(np.mean([B[q]["P_true"] == B[p][arm]["P_pred"] for q in S if q != p and B[q]["group"] == B[p]["group"]])
                       for p in S if sum(B[q]["group"] == B[p]["group"] for q in S) > 1)
        o = out["arms"][arm] = {}
        for j, S in enumerate(rows):
            gname = (list(GROUP_LABEL) + ["all"])[j]
            ch = chance(S) if j < len(rows) - 1 else sum(chance(s) for s in rows[:-1])
            o[gname] = {"n": len(S), "same_grown": sum(same(B, p, arm) for p in S),
                        "same_stored": sum(same(C, p, arm) for p in S), "same_chance": float(ch),
                        "Ppred_resolved_grown": sum(resolved(B[p], arm) for p in S),
                        "Ppred_resolved_stored": sum(resolved(C[p], arm) for p in S),
                        "outcome_grown": {k: sum(outcome(B[p], arm) == k for p in S) for k in ("truth", "undecided", "pretraining")},
                        "outcome_stored": {k: sum(outcome(C[p], arm) == k for p in S) for k in ("truth", "undecided", "pretraining")},
                        "trial1333_same_stored": sum(same(A, p, arm) for p in S)}
            if not S:
                continue
            for k, y in enumerate((o[gname]["same_grown"], o[gname]["same_stored"], ch)):
                recs += [{"arm": "same", "group": j, "y": y / len(S), "set": k, "panel": i},
                         {"arm": "other", "group": j, "y": 1 - y / len(S), "set": k, "panel": i}]
        o["mismatch_grown"] = {p: [B[p]["P_true"], B[p][arm]["P_pred"]] for p in R if not same(B, p, arm)}
    sp = share_both_spec()
    G = [f"{GROUP_LABEL[g]} ({len(s)})" for g, s in zip(GROUP_LABEL, rows)] + [f"all ({len(R)})"]
    pdraw(dict(sp, records=recs, out=os.path.join(HERE, "figs", "mimic_stageb_copy"), groups=G,
               xlabel=r"$N_{P_{\rm pred}=P_{\rm true}}/N_{\rm group}$",
               arms={"same": {"label": r"$P_{\rm pred}=P_{\rm true}$", "color": "blue"},
                     "other": {"label": r"$P_{\rm pred}\neq P_{\rm true}$", "color": "grey"}},
               sets=[{"label": "up to 10x events"}, {"label": "stored events", "hatch": "///"},
                     {"label": "other processes' truths", "hatch": "..."}]))
    json.dump(out, open(os.path.join(HERE, "data", "mimic_stageb_copy.json"), "w"), indent=1)
    print(json.dumps({arm: out["arms"][arm]["all"] for arm in ARMS}))


def stageb_sets(a):
    """step 8 stage B, D918's sets beside the single closest: S_true, S_pred (candidates within the spread of each
    one's closest) from the stage-B D2 lists (_stageb) and the matched control's (_stagebctl), read on CC (a CPU job:
    call again once ended) into data/mimic_sets_stageb.json; per network over the 158 stage-B probes and the 59
    resolved ones: overlap (the sets share a process), chance overlap, the set-copy outcome"""
    from analysis.common.readers import site_python
    dst = os.path.join(HERE, "data", "mimic_sets_stageb.json")
    if not os.path.exists(dst) or a.refetch:
        json.dump(site_python(SETS_SRC, ["=_stageb,_stagebctl"] + list(GROUP_LABEL), "MIMICSETS", job=True), open(dst, "w"))
    S = json.load(open(dst))
    fac = json.load(open(os.path.join(HERE, "data", "mimic_stageb_factors.json")))
    L = lambda t: {p: v for g in GROUP_LABEL for p, v in
                   json.load(open(os.path.join(HERE, "data", f"mimic_measure{t}_{g}.json")))["probes"].items()}
    gof = {p: g for g in GROUP_LABEL for p in json.load(open(os.path.join(HERE, "data", f"mimic_measure_stageb_{g}.json")))["probes"]}
    B = L("_stageb")
    R = set(json.load(open(os.path.join(HERE, "data", "mimic_stageb_copy.json")))["probes"])
    out = {}
    for tag in ("_stageb", "_stagebctl"):
        D = L(tag)
        for arm in ARMS:
            for nm, P in (("all158", list(fac)), ("resolved59", [p for p in fac if p in R])):
                P = [p for p in P if p in S[f"{tag}:{gof[p]}"]]
                rows = [sets_of(D[p], S[f"{tag}:{gof[p]}"][p], arm) for p in P]
                pairs = {g: [(S[f"{tag}:{g}"][p]["S_true"], S[f"{tag}:{g}"][p][arm]) for p in P if gof[p] == g]
                         for g in GROUP_LABEL}
                out[f"{tag}:{arm}:{nm}"] = {"n": len(rows), "overlap": sum(r["overlap"] is True for r in rows),
                                            "overlap_chance": sum(chance_overlap(q)[0] for q in pairs.values() if len(q) > 1),
                                            **{o: sum(r["outcome"] == o for r in rows) for o in ("truth", "undecided", "pretraining")},
                                            "median_n_true": float(np.median([r["n_true"] for r in rows if r["n_true"] is not None])),
                                            "median_n_pred": float(np.median([r["n_pred"] for r in rows if r["n_pred"] is not None]))}
    json.dump(out, open(os.path.join(HERE, "data", "mimic_stageb_sets.json"), "w"), indent=1)
    print(json.dumps(out))


def fetch(a):
    """the six groups' results from CC's $SCRATCH (a CPU job: call again once it has ended) -> data/mimic_measure_<G>.json"""
    from analysis.common.readers import site_python
    for g, d in site_python(FETCH_SRC, ["=" + a.tag] + list(GROUP_LABEL), "MIMIC").items():
        json.dump(d, open(os.path.join(HERE, "data", f"mimic_measure{a.tag}_{g}.json"), "w"))
        print(g, len(d["probes"]), "probes")


def selftest():
    rng = np.random.default_rng(1)
    # a massless 2->2 event at s = 4, final pair back to back at 90 degrees: y_min = 1, t_min = 1/2, threshold 0
    p = np.array([[[1, 0, 0, 1], [1, 0, 0, -1], [1, 1, 0, 0], [1, -1, 0, 0]]], float)
    x, s = kin(p)
    assert np.allclose(x[0], [0, 0, np.log(0.5)]) and np.isclose(s[0], 4), x
    # D: a level offset costs nothing, a shape difference does; kNN fits recover a smooth shape
    u = rng.uniform(size=(4000, 3))
    fa, fb = np.sin(3 * u[:, 0]), np.sin(3 * u[:, 0]) + 0.5 * u[:, 1]
    e = rng.uniform(size=(500, 3))
    # profiles: D2 between two noisy samples of one shape is their noise; a u_1 shape term stands clear of it
    E3 = [np.quantile(u[:, j], np.linspace(0, 1, NBIN + 1)[1:-1]) for j in range(3)]
    w = Profile(e, np.zeros(len(e)), E3).n.astype(float)
    fn = lambda f: f + rng.normal(0, 1.0, len(f))
    same = [D2(Profile(u, fn(fa), E3), Profile(u, fn(fa), E3), w) for _ in range(20)]
    # a u_1 shape term: noise-free D2 = Var(u_1)/3 observables = 0.028; with the noise it must stand 4 spreads clear
    diff = D2(Profile(u, fn(fa), E3), Profile(u, fn(fa + u[:, 1]), E3), w)
    assert diff > np.mean(same) + 4 * np.std(same), (same, diff)
    # 52bcd9320's debiased D2 let a sparse noisy candidate of the wrong shape beat a well-sampled right one
    sp = rng.choice(len(u), 300, replace=False)
    t_ = Profile(u, fn(fa), E3)
    assert D2(t_, Profile(u, fn(fa), E3), w) < D2(t_, Profile(u[sp], fn(fa + u[:, 1])[sp] * 3, E3), w)
    # repo review of c839d5908: a candidate of the wrong shape filling only a narrow slice of the probe's range
    # (one bin per observable shared) scored D2 = 0; it must not beat a full-support candidate of the right shape
    un = rng.uniform(0, 0.04, size=(500, 3))          # inside the first bin of every observable
    assert D2(t_, Profile(u, fn(fa), E3), w) < D2(t_, Profile(un, 5 * un[:, 1], E3), w)
    # 25 of 343 probes: the truth's other half one event short of NMIN in a bin the prediction fills -> inf;
    # restricted to the bins both fill it is finite, and equal to the full D2 when nothing is missing
    a_, b_ = Profile(u, fn(fa), E3), Profile(u, fn(fa), E3)
    b_.n[0, 0] = NMIN - 1
    assert D2(a_, b_, w) == float("inf") and np.isfinite(D2(a_, b_, w, mask=b_.n >= NMIN))
    assert D2(a_, a_, w, mask=a_.n >= NMIN) == D2(a_, a_, w)
    # ex_matched: a candidate sampled at other x (further forward) than the probe, f linear in x: reweighted inside
    # each bin, its bin means match the probe's own; unweighted, the open edge bin is off by about the x shift
    xp, xc = rng.normal(size=10000), rng.normal(-1, 1.5, size=10000)
    m, _ = ex_matched(xp, xc, 2 * xc, NBIN)
    e = np.quantile(xp, np.linspace(0, 1, NBIN + 1)[1:-1])
    tm = np.bincount(np.searchsorted(e, xp), 2 * xp) / np.bincount(np.searchsorted(e, xp))
    raw = np.bincount(np.searchsorted(e, xc), 2 * xc) / np.bincount(np.searchsorted(e, xc))
    assert np.abs(m - tm).max() < 0.15 and abs(raw[0] - tm[0]) > 1, (m - tm, raw[0] - tm[0])
    # Matched in D2 (scaling): a candidate of the probe's shape f = 2x sampled further forward scores near the
    # truth's own two-halves noise, one of another shape (f = 2x + x^2) far above it
    xp2 = rng.normal(size=(8000, 1))
    e2 = [np.quantile(xp2[:1000, 0], np.linspace(0, 1, NBIN + 1)[1:-1])]
    w2 = Profile(xp2[:1000], np.zeros(1000), e2).n.astype(float)
    tp = Profile(xp2[1000:], 2 * xp2[1000:, 0] + rng.normal(size=7000), e2)
    xc2 = rng.normal(-1, 1.5, size=(8000, 1))
    same = D2(tp, Matched(xp2[1000:], xc2, 2 * xc2[:, 0] + rng.normal(size=8000), e2), w2)
    other = D2(tp, Matched(xp2[1000:], xc2, 2 * xc2[:, 0] + xc2[:, 0] ** 2, e2), w2)
    assert same < 0.05 < other, (same, other)
    # design review 2026-12-08T14:10: (a) bins whose edges are not the probe's quantiles (compute's edges come from
    # all candidates' events): a noise-free candidate of the probe's shape f = 2x sampled elsewhere, x exponential
    # like ln t_min, scores D2 < 0.003 (mismatched edges with plain slices gave 0.002-0.12); (b) at F = 1/8 of a
    # ~5000-event half (625 events) a candidate drawn like the probe is matched in every bin the probe fills
    for seed in range(5):
        r_ = np.random.default_rng(seed)
        xp3 = -r_.exponential(1.0, size=(9000, 1))
        eg = [np.quantile(np.concatenate([xp3[:, 0], -r_.exponential(2.0, 30000)]), np.linspace(0, 1, NBIN + 1)[1:-1])]
        wg = Profile(xp3[:1000], np.zeros(1000), eg).n.astype(float)
        tp3 = Profile(xp3[1000:], 2 * xp3[1000:, 0], eg)
        xc3 = -r_.exponential(1.6, size=(10000, 1))
        dm = D2(tp3, Matched(xp3[1000:], xc3, 2 * xc3[:, 0], eg), wg)
        assert dm < 3e-3, (seed, dm)
        R1_ = xp3[1000:5500]
        fixed = Profile(R1_, 2 * R1_[:, 0], eg).n >= NMIN / min(SCALE_FRACS)
        t18 = Profile(R1_[:562], 2 * R1_[:562, 0] + r_.normal(size=562), eg)
        xi = -r_.exponential(1.0, size=(625, 1))
        mi = Matched(xp3[1000:], xi, 2 * xi[:, 0] + r_.normal(size=625), eg, nmin=SCALE_CMIN)
        assert np.isfinite(D2(t18, mi, wg, nmin=1, mask=fixed)), (seed, mi.n, fixed)
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("compute", "fetch", "draw", "examples", "selftest", "scaling", "anatomy",
                                         "scaling_read", "sets", "stageb", "stageb_recipe", "stageb_check", "stageb_contain", "stageb_factors", "stageb_read", "stageb_copy", "stageb_sets"))
    ap.add_argument("--group", choices=list(GROUP_LABEL))
    ap.add_argument("--reads", action="append", default=[])
    ap.add_argument("--probes", nargs="*", default=None, help="only these probes of the group (a timing run)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--probes-file", default=None, help="scaling: one probe per line, this job's share part::parts")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--mm-v", default=None, help="sets: the candidate list's version ('_v3': the mass variants among the candidates)")
    ap.add_argument("--tag", default="", help="fetch/draw: the result set, '' (step 3, plain) or '_rw' (reweighted)")
    ap.add_argument("--refetch", action="store_true", help="scaling_read, stageb: fetch again")
    ap.add_argument("--plain", dest="reweight", action="store_false",
                    help="compute: candidates' plain bin means (step 3 as run at 929f7af7f), not read at the probe's x")
    ap.add_argument("--grow-factors", help="compute (stage B, B3): JSON {probe: factor}, the probes' grown event factors")
    ap.add_argument("--grow-reads", action="append", default=[], help="compute (B3): ARM=DIR, the B2 reads of the mimicB pools")
    ap.add_argument("--fmax", type=float, default=10, help="stageb_recipe: the factor cap on a pool's events")
    ap.add_argument("--topk", type=int, default=10, help="stageb, stageb_recipe: candidates grown per probe (its truth's closest; 0: every candidate, step 8 FIX (1): stageb_contain's F=1/8 list holding F=1's top two in both halves reaches 1008)")
    ap.add_argument("--nbin", type=int, default=NBIN, help="equal-population bins per observable (step 7)")
    a = ap.parse_args()
    NBIN = a.nbin
    {"compute": compute, "scaling": scaling, "fetch": fetch, "draw": draw, "examples": examples, "anatomy": anatomy, "scaling_read": scaling_read, "sets": sets_read, "stageb": stageb, "stageb_recipe": stageb_recipe, "stageb_check": stageb_check, "stageb_contain": stageb_contain, "stageb_factors": stageb_factors, "stageb_read": stageb_read, "stageb_copy": stageb_copy, "stageb_sets": stageb_sets, "selftest": lambda a: selftest()}[a.mode](a)

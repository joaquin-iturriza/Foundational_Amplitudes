"""Suprio's learned per-chain antenna power against our generalised antenna, on target distributions only (plan entry
preproc_settle, D662: "we see which one simplifies the targets the better in the cases where his old method failed, and
we keep that, no running needed"). His proposal: backups/suprio_target/learned_switching_summary_2026-11-30.pdf, eq. 1-4.

Targets, per event (a per-process constant drops out of every width, so ln K and N_c powers never show):
    plain    ln|M|^2
    suprio   ln|M|^2 + (N-4) ln s_hat - ln R          R = experiment._antenna_log (the merged generalised antenna: p = 0
                                                       on every chain, the cyclic ring without quarks, R = 1 colourless)
    learned_kept  as learned with every gluon-less chain kept at s_hat/s_ab (its p = 0 term of the merged antenna): it
             differs from suprio only in the power of the chains with gluons
    learned  ln|M|^2 + (N-4) ln s_hat - ln R(p_c)     ln R(p_c) = LSE over colour terms of sum over chains with m_c > 0 of
             ln W_c, W_c = s_hat^(m_c+1) (s_ab/s_hat)^p_c / (s_a g1 ... s_gm b) (his eq. 1-2); all-gluon processes keep
             the ring (his chains need quark ends)
His three choices, written before the fit (his note asks for them):
    default p0   theory: +1 when the chain's ends sit on different fermion lines, else 0 with a colour-neutral boson in
                 the process, else -1 (a pure-QCD line)
    base         the suprio arm's target (mass dimension and couplings removed), so the two arms differ only in R
    pass rule    D662's: per process the half-width (q84 - q16)/2 of the target; the narrower target is kept. A process
                 counts narrower when the ratio of half-widths is beyond the bootstrap spread of that ratio (95%)
p_c = p0(d_c) + theta . phi(d_c), phi = [1, ends incoming, boson in process, gluons incoming, gluons outgoing, massive
ends, ends on different lines]; theta = argmin sum over training processes of Var(target) + KAPPA |theta|^2 (his eq. 4),
on catalog_v4_base_train.yaml's tree classes only (no held-out class enters the fit).
Processes read: every tree class (train and held-out sets) where his original R was undefined: not one massless
q qbar line (both ends in or both out) plus gluons; categories massive line, one in one out, several lines, all-gluon.
    site run --job --item preproc_settle ccin2p3 FA -- python analysis/preproc_settle/learned_power.py collect
        [--theta <fit> --part i/k]   (one fit, then k parallel one-CPU parts; site run --job asks for -c 1)
    ... learned_power.py diag --theta <fit> --part i/k   (per training process: the fit's variance at p = 0, p0, fitted; power scans)
    python analysis/preproc_settle/learned_power.py read <the parts' stdout files>  -> data/learned_power.json, .npz
                                                                                       (+ learned_power_diag.json)
    python analysis/preproc_settle/learned_power.py plot                            -> figs/learned_power_*
"""
import argparse, base64, functools, io, itertools, json, os, sys
from multiprocessing import Pool

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

SETS = ("train", "H1", "H2", "H2p5", "H3", "H6", "H7c", "H7E")
KAPPA = 1e-2
N_FIT, N_READ = 1000, 2000
BOSONS = (22, 23, 24, 25)
NPHI = 7
# shortcut: fermion lines matched by flavour (a W line by its generation partner), ambiguous with two lines of one
# flavour; upgrade to the diagrams' colour flow if the verdict ever hinges on such a process
PARTNER = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5}


def lines(pdgs, trip, anti):
    """{triplet slot: its natural antitriplet slot}: same flavour first, then a W's generation partner"""
    nat, free = {}, list(anti)
    for t in trip:
        a = next((a for a in free if abs(pdgs[a]) == abs(pdgs[t])), None)
        if a is not None:
            nat[t] = a; free.remove(a)
    for t in trip:
        if t not in nat:
            a = next((a for a in free if abs(pdgs[a]) == PARTNER.get(abs(pdgs[t]))), free[0])
            nat[t] = a; free.remove(a)
    return nat


def classify(pdgs, P):
    trip = [i for i, p in enumerate(pdgs) if 1 <= abs(p) <= 6 and (p > 0) == (i > 1)]
    anti = [i for i, p in enumerate(pdgs) if 1 <= abs(p) <= 6 and (p > 0) != (i > 1)]
    gs = [i for i, p in enumerate(pdgs) if p == 21]
    m2 = np.median(P[:, :, 0] ** 2 - (P[:, :, 1:] ** 2).sum(-1), axis=0)
    massive = {i for i in trip + anti if m2[i] > 1.0}
    L, n = len(trip), len(gs)
    if L == 0:
        cat = "all-gluon" if n >= 2 else "colourless"
    elif L >= 2:
        cat = "several lines"
    elif massive:
        cat = "massive line"
    elif (trip[0] < 2) != (anti[0] < 2):
        cat = "one in one out"
    else:
        cat = "covered"   # one massless q qbar line plus gluons: his original R
    return cat, trip, anti, gs, massive


def terms(trip, anti, gs):
    """the colour terms of experiment._antenna_log in its order: per term the chains (end, gluons..., end)"""
    L, n = len(trip), len(gs)
    for pair in itertools.permutations(anti):
        ends = [(min(t, a), max(t, a)) for t, a in zip(trip, pair)]
        for o in itertools.permutations(gs):
            for cut in itertools.combinations_with_replacement(range(n + 1), L - 1):
                b = (0,) + cut + (n,)
                yield [(ends[k][0],) + o[b[k]:b[k + 1]] + (ends[k][1],) for k in range(L)]


def load(p, n, alphas=False):
    from analysis.common.readers import find_pool
    f = find_pool(p["name"], p.get("sqrts"), any_window=True)
    if f is None:
        return None
    x = np.asarray(np.load(f, mmap_mode="r")[:n], dtype=np.float64)
    N = (x.shape[1] - 1) // 5
    P = x[:, :4 * N].reshape(len(x), N, 4); pdgs = [int(v) for v in x[0, 4 * N:5 * N]]; amp = x[:, -1]
    if np.any(amp <= 0) or not np.all(np.isfinite(amp)):
        return None
    if not alphas:
        return P, pdgs, np.log(amp)
    af = f[:-4] + ".alphas.npy"   # the tree pools' per-event alpha_s (fa-generation); else the generator's running
    if os.path.exists(af):
        a = np.asarray(np.load(af, mmap_mode="r")[:n], dtype=np.float64)
    else:
        from mg5_pipeline_final import compute_alphas
        q = P[:, 0] + P[:, 1]
        a = compute_alphas(np.sqrt(np.abs(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1))))
    return P, pdgs, np.log(amp), a


def arrays(P, pdgs):
    """per term: A (the p-independent chain sum), X0 (sum p0 x), XF (sum phi x); x = ln(s_ab / s_hat)"""
    cat, trip, anti, gs, massive = classify(pdgs, P)
    pp = P * np.array([1.0, -1.0, -1.0, -1.0])
    lg = np.log(np.clip(2.0 * np.abs(np.einsum("npc,nqc->npq", pp, P)), 1e-300, None))
    q = P[:, 0] + P[:, 1]
    ls = np.log(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(axis=1))
    nat = lines(pdgs, trip, anti) if trip else {}
    boson = float(any(abs(p) in BOSONS for p in pdgs))
    A, X0, XF, A0 = [], [], [], []
    if not trip:   # no quark: no chain of his (the all-gluon ring stays with the merged antenna)
        return cat, ls, None, None, None, None
    for t in terms(trip, anti, gs):
        a, x0, xf, a0 = 0.0, 0.0, 0.0, 0.0
        for c in t:
            m = len(c) - 2
            cs = sum(lg[:, u, v] for u, v in zip(c[:-1], c[1:]))
            a0 = a0 + (m + 1) * ls - cs   # p = 0 on every chain, m = 0 included: the merged antenna, term by term
            if m == 0:
                continue
            e1, e2 = c[0], c[-1]
            tr, an = (e1, e2) if e1 in trip else (e2, e1)
            diff = float(nat.get(tr) != an)
            p0 = 1.0 if diff else (0.0 if boson else -1.0)
            phi = np.array([1.0, (e1 < 2) + (e2 < 2), boson, sum(g < 2 for g in c[1:-1]), sum(g >= 2 for g in c[1:-1]),
                            (e1 in massive) + (e2 in massive), diff])
            x = lg[:, e1, e2] - ls
            a, x0, xf = a + (m + 1) * ls - cs, x0 + p0 * x, xf + x[:, None] * phi
        A.append(a + np.zeros_like(ls)); X0.append(x0 + np.zeros_like(ls)); A0.append(a0)
        XF.append(xf + np.zeros((len(ls), NPHI)))
    return cat, ls, np.stack(A), np.stack(X0), np.stack(XF), np.stack(A0)


def merged_antenna(name, P, pdgs):
    """experiment._antenna_log itself (the merged code), on a stand-in object"""
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from experiment import AmplitudeExperiment
    s = SimpleNamespace(cfg=OmegaConf.create({"data": {"target_physics_antenna": True}}), _slot_pdgs_by_name={name: pdgs})
    return AmplitudeExperiment._antenna_log(s, name, P)


def other_arms(name, P, pdgs, lm, ls, al, T):
    """target_hists' targets on this process (its module docstring): emis (A1: eikonal and couplings removed), hybrid
    (A7's regular part: mass dimension and couplings removed), dipole (Maitre: ln|M|^2 - ln sum D_t, unit coefficients,
    final-state dipoles as the catalog runs, input_asym_initial false); the couplings q ln(4 pi alpha_s) also come off
    Suprio's two targets here (A2's definition), their coupling-free form kept as *_nocoup"""
    import torch
    import mg5_pipeline_final as mg
    from physics_scales import qperp_logs
    from particle_ids import GLOBAL_PROPERTY_MATRIX as G, global_encode, species_pdgs
    from wrappers import _asym_terms
    pc = mg.PROCESSES.get(name) or mg.PROCESSES[name.split("__")[0]]   # __mt50, __as090 ... variants: the base entry's orders
    q = int(mg.order_vector(pc)[2])
    lord = q * np.log(4 * np.pi * al)
    N, n_ev = P.shape[1], len(lm)
    out = {"suprio_nocoup": T["suprio"], "learned_nocoup": T["learned"], "learned_kept_nocoup": T["learned_kept"],
           "suprio": T["suprio"] - lord, "learned": T["learned"] - lord, "learned_kept": T["learned_kept"] - lord, "emis": lm + qperp_logs(P) - lord, "hybrid": lm + (N - 4) * ls - lord}
    Gt = torch.as_tensor(G)[torch.as_tensor(global_encode(species_pdgs(np.asarray(pdgs), None, pc)))]
    logD, on, _ = _asym_terms(torch.as_tensor(P.reshape(-1, 4)), torch.arange(0, n_ev * N + 1, N), N,
                              Gt[:, 7].repeat(n_ev), (Gt[:, 2] >= 0).repeat(n_ev),
                              torch.zeros(n_ev, dtype=torch.float64), None, False)
    if on.any():
        lse = torch.logsumexp(torch.where(on, logD, torch.full_like(logD, -torch.inf)), 1)
        out["dipole"] = lm - torch.where(on.any(1), lse, torch.zeros_like(lse)).numpy()
    return out


def lnR(A, X0, XF, th):
    z = A + X0 + XF @ th
    mx = z.max(0)
    w = np.exp(z - mx)
    return mx + np.log(w.sum(0)), w / w.sum(0)


def fit_one(args):
    p, = args
    r = load(p, N_FIT)
    if r is None:
        return None
    P, pdgs, lm = r
    if not any(1 <= abs(x) <= 6 for x in pdgs) or not any(x == 21 for x in pdgs):
        return None   # no chain with a gluon: no p dependence
    cat, ls, A, X0, XF, _ = arrays(P, pdgs)
    N = P.shape[1]
    return p["name"], (lm + (N - 4) * ls).astype(np.float64), A, X0, XF


def objective(th, data):
    f, g = KAPPA * th @ th, 2 * KAPPA * th
    for base, A, X0, XF in data:
        R, w = lnR(A, X0, XF, th)
        T = base - R
        dR = np.einsum("te,tek->ek", w, XF)
        d = T - T.mean()
        f += d @ d / len(d)
        g += -2 * (d @ (dR - dR.mean(0))) / len(d)
    return f, g


def read_one(args):
    s, p, th = args
    r = load(p, N_READ, alphas=True)
    if r is None:
        return s, p["name"], "no pool or signed"
    P, pdgs, lm, al = r
    cat = classify(pdgs, P)[0]
    if cat in ("covered", "colourless"):
        return s, p["name"], cat
    N = P.shape[1]
    _, ls, A, X0, XF, A0 = arrays(P, pdgs)
    R1 = merged_antenna(p["name"], P, pdgs)
    if cat != "all-gluon":
        lse0 = np.logaddexp.reduce(A0, axis=0)
        chk = float(np.max(np.abs((R1 - R1.mean()) - (lse0 - lse0.mean()))))
        assert chk < 1e-6, (p["name"], chk)   # the term enumeration is the merged antenna's
        R2 = lnR(A, X0, XF, th)[0]
        # the fitted powers with every gluon-less chain kept at s_hat/s_ab (A0 = A plus those chains' terms): it
        # differs from the merged antenna (R1) only in the power of the chains with gluons
        R3 = lnR(A0, X0, XF, th)[0]
    else:
        R2 = R3 = R1   # his chains need quark ends: the ring stays
    base = lm + (N - 4) * ls
    T = {"plain": lm, "suprio": base - R1, "learned": base - R2, "learned_kept": base - R3}
    T.update(other_arms(p["name"], P, pdgs, lm, ls, al, T))
    G = np.einsum("npc,nqc->npq", P * np.array([1.0, -1.0, -1.0, -1.0]), P)
    ys = [2 * np.abs(G[:, i, j]) / np.exp(ls) for i in range(N) for j in range(i + 1, N) if (i, j) != (0, 1)]
    hw = lambda x: float(np.subtract(*np.quantile(x, [0.84, 0.16])) / 2)   # noqa: E731
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(lm), len(lm)) for _ in range(200)]
    boot = [hw(T["learned"][i]) / hw(T["suprio"][i]) for i in idx]
    boot_k = [hw(T["learned_kept"][i]) / hw(T["suprio"][i]) for i in idx]
    w95 = lambda x: float(np.subtract(*np.quantile(x, [0.975, 0.025])) / 2)   # noqa: E731
    return s, p["name"], {"cat": cat, "N": N, "pdgs": pdgs, "hw": {k: hw(v) for k, v in T.items()},
                          "w95": {k: w95(v) for k, v in T.items()}, "std": {k: float(np.std(v)) for k, v in T.items()},
                          "std_lord": float(np.std(T["suprio"] - T["suprio_nocoup"])),
                          "ratio_ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                          "ratio_kept_ci": [float(np.quantile(boot_k, 0.025)), float(np.quantile(boot_k, 0.975))],
                          "ev": {**{k: v.astype(np.float32) for k, v in T.items() if not k.endswith("_nocoup")},
                                 "lymin": np.log10(np.min(ys, 0)).astype(np.float32),
                                 "lnshat": ls.astype(np.float32)}}


def chain_powers(P, pdgs, th):
    """every chain with gluons of the process's colour terms, once: (theory p0, fitted p_c, ends on different lines)"""
    cat, trip, anti, gs, massive = classify(pdgs, P)
    nat, boson, seen = lines(pdgs, trip, anti), float(any(abs(p) in BOSONS for p in pdgs)), {}
    for t in terms(trip, anti, gs):
        for c in t:
            if len(c) > 2 and c not in seen:
                e1, e2 = c[0], c[-1]
                tr, an = (e1, e2) if e1 in trip else (e2, e1)
                diff = float(nat.get(tr) != an)
                p0 = 1.0 if diff else (0.0 if boson else -1.0)
                phi = np.array([1.0, (e1 < 2) + (e2 < 2), boson, sum(g < 2 for g in c[1:-1]), sum(g >= 2 for g in c[1:-1]),
                                (e1 in massive) + (e2 in massive), diff])
                seen[c] = (p0, float(p0 + phi @ th), diff)
    return list(seen.values())


PSCAN = np.round(np.linspace(-2, 2, 21), 2)


def diag_one(args):
    """one training process of the fit, the fit's own target (no couplings, as fitted): its eq.-4 variance term at
    p = 0 on every chain (the merged antenna), at his theory p0 and at the fitted p_c; its half-width and 95% width at
    each, and the merged antenna's (p = 0 with the gluon-less chains kept); for several-line processes the variance and half-width with one common power p on every chain (PSCAN) and
    the chains' fitted powers against p0"""
    p, th = args
    r = fit_one((p,))
    if r is None:
        return None
    name, base, A, X0, XF = r
    P, pdgs, _ = load(p, N_FIT)
    cat = classify(pdgs, P)[0]
    hw = lambda x: float(np.subtract(*np.quantile(x, [0.84, 0.16])) / 2)   # noqa: E731
    w95 = lambda x: float(np.subtract(*np.quantile(x, [0.975, 0.025])) / 2)   # noqa: E731
    o = {"cat": cat, "pdgs": pdgs}
    A0 = arrays(P, pdgs)[5]   # the merged antenna also keeps the chains without gluons (ŝ/s_ab each); his eq. 1 drops them
    for k, T in (("merged", base - np.logaddexp.reduce(A0, axis=0)),
                 ("p=0", base - lnR(A, 0 * X0, XF, 0 * th)[0]), ("p0", base - lnR(A, X0, XF, 0 * th)[0]),
                 ("fitted", base - lnR(A, X0, XF, th)[0])):
        o[k] = {"var": float(np.var(T)), "hw": hw(T), "w95": w95(T)}
    if cat == "several lines":
        sc = [base - lnR(A + q * XF[..., 0], 0 * X0, XF, 0 * th)[0] for q in PSCAN]
        o["scan"] = {"p": PSCAN.tolist(), "var": [float(np.var(T)) for T in sc], "hw": [hw(T) for T in sc]}
        o["chains"] = chain_powers(P, pdgs, th)
    return name, o


def diag(th, part):
    i, k = map(int, part.split("/"))
    out = {}
    with Pool(len(os.sched_getaffinity(0))) as pl:
        for r in pl.imap_unordered(diag_one, [(p, th) for p in procs("train")][i::k], chunksize=1):
            if r:
                out[r[0]] = r[1]
    print("LPDIAG " + json.dumps({"part": part, "rows": out}))


def procs(setname):
    f = "catalog_v4_base_train.yaml" if setname == "train" else f"catalog_v4_heldout_{setname}.yaml"
    return [p for p in yaml.safe_load(open(os.path.join(ROOT, "recipes", f)))["processes"]
            if "_nlo" not in p["name"] and "_loop" not in p["name"]]


def fit(nw):
    from scipy.optimize import minimize
    with Pool(nw) as pl:
        data = [r for r in pl.imap_unordered(fit_one, [(p,) for p in procs("train")], chunksize=1) if r]
    print("FIT processes", len(data), flush=True)
    fitd = [d[1:] for d in data]
    th0 = np.zeros(NPHI)
    f0 = objective(th0, fitd)[0]
    res = minimize(objective, th0, args=(fitd,), jac=True, method="L-BFGS-B")
    print("FIT theta", res.x.tolist(), "objective p0", f0, "fitted", res.fun, res.message, flush=True)
    return res.x, f0, float(res.fun)


def collect(theta=None, part="0/1"):
    """theta: the fitted powers' coefficients of an earlier fit (its "FIT theta" line, with "objective p0" and "fitted"
    after them), so parallel parts (--part i/k: every k-th process from the i-th) share one fit"""
    nw = len(os.sched_getaffinity(0))   # the CPUs Slurm allocated, never the node's count
    if theta is None:
        th, f0, fun = fit(nw)
    else:
        th, f0, fun = np.array(theta[:NPHI]), theta[NPHI], theta[NPHI + 1]
    i, k = map(int, part.split("/"))
    jobs = [(s, p, th) for s in SETS for p in procs(s)][i::k]
    out, skipped, ev = {}, [], {}
    with Pool(nw) as pl:
        for s, n, r in pl.imap_unordered(read_one, jobs, chunksize=1):
            if isinstance(r, str):
                skipped.append((s, n, r)); continue
            for k, v in r.pop("ev").items():
                ev[f"{s}|{n}|{k}"] = v
            out.setdefault(s, {})[n] = r
            print("LPW", s, n, r["cat"], json.dumps(r["hw"]), flush=True)
    buf = io.BytesIO(); np.savez_compressed(buf, **ev)
    od = os.path.join(os.environ.get("SCRATCH", "/tmp"), "zz_preproc_settle", part.replace("/", "of"))
    os.makedirs(od, exist_ok=True)
    meta = {"theta": th.tolist(), "objective_p0": f0, "objective_fit": fun, "kappa": KAPPA, "part": part,
            "n_jobs": len(jobs), "rows": out, "skipped": [x for x in skipped if x[2] not in ("covered", "colourless")],
            "n_covered": sum(x[2] == "covered" for x in skipped)}
    json.dump(meta, open(os.path.join(od, "learned_power.json"), "w"))
    open(os.path.join(od, "learned_power.npz"), "wb").write(buf.getvalue())
    print("LPMETA " + json.dumps(meta))
    print("LPNPZ " + base64.b64encode(buf.getvalue()).decode())


def read(paths):
    """the parts' job outputs merged into one json and one npz; every part must carry the same fit"""
    meta, ev, diag_rows = None, {}, {}
    for path in paths:
        for l in open(path, errors="replace"):
            if l.startswith("LPMETA "):
                m = json.loads(l[7:])
                if meta is None:
                    meta = {**m, "parts": [], "rows": {}, "skipped": [], "n_covered": 0, "n_jobs": 0}
                assert m["theta"] == meta["theta"], (path, "a part of another fit")
                meta["parts"].append(m["part"]); meta["n_jobs"] += m["n_jobs"]
                meta["skipped"] += m["skipped"]; meta["n_covered"] += m["n_covered"]
                for s, r in m["rows"].items():
                    meta["rows"].setdefault(s, {}).update(r)
            elif l.startswith("LPDIAG "):
                diag_rows.update(json.loads(l[7:])["rows"])
            elif l.startswith("LPNPZ "):
                ev.update(np.load(io.BytesIO(base64.b64decode(l[6:].strip()))))
    k = {int(p.split("/")[1]) for p in meta["parts"]}
    assert len(k) == 1 and sorted(int(p.split("/")[0]) for p in meta["parts"]) == list(range(k.pop())), meta["parts"]
    meta.pop("part")
    if diag_rows:
        json.dump(diag_rows, open(os.path.join(HERE, "data", "learned_power_diag.json"), "w"), indent=0)
    json.dump(meta, open(os.path.join(HERE, "data", "learned_power.json"), "w"), indent=0)
    np.savez_compressed(os.path.join(HERE, "data", "learned_power.npz"), **ev)
    print("->", os.path.join(HERE, "data", "learned_power.{json,npz}"), meta["n_jobs"], "processes,", len(ev), "arrays")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "diag", "read", "plot"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--theta", help="comma-separated: the fit's 7 coefficients, its objective at p0, fitted")
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect([float(x) for x in a.theta.split(",")] if a.theta else None, a.part)
    elif a.cmd == "diag":
        diag(np.array([float(x) for x in a.theta.split(",")][:NPHI]), a.part)
    elif a.cmd == "read":
        read(a.paths)
    else:
        from analysis.preproc_settle.learned_power_plot import plot
        plot()

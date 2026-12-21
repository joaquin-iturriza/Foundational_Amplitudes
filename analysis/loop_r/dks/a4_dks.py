"""loop_r step 27 design rev 6, A4 (massive finals) tested against the paper point by point. On every placed point
(data/forward_synth_all.json) of the q q~ -> V V' and q q~ -> V gamma sides with a light-quark exchange:
  R = (c0 - U_dl) - 2 C_F X,
X the finite remainder of Dixon-Kunszt-Signer hep-ph/9803250 at the point's |t| and masses (dkshp.py, 60 digits; the
primitive-a V V' form for Z Z, W Z, W+W-; eqs. 4.4-4.7 for Z gamma, W gamma), decay-angle averaged by Monte Carlo
(REP independent replicas of N events; sigma = their standard error). The test: R is one constant K per side and
energy (the scheme constant: DKS's pole part depends on s only), (rev 6: max|R - median R| within 4 sigma of the point; rev 7: see rev7());
then U_amp (rev 5) leaves exactly c_DKS = 2 C_F (X - g) + K, g = (L^2 - sum l_i^2)/2 - 3/2 (L - sum l_i), whose range
over the points is listed against the pool's IQR(V/B) (data/cat_spread_step27.json, test rows). Written so that
c0 - U_amp is taken from the a4_check emulation of rev 5 (pre-build) or from loop_factor (--built).
    python analysis/loop_r/dks/a4_dks.py [--built]   -> data/a4_dks.json and one line per side and energy
    python analysis/loop_r/dks/a4_dks.py rev7        -> data/a4_rev7.json (design rev 7's tests on the built U_amp)
    python analysis/loop_r/dks/a4_dks.py pools       -> data/a4_pools.json (test (ii'), the pools' window events)
    python analysis/loop_r/dks/a4_dks.py judge       -> data/a4_pools_judged.json (test (ii') under design rev 10)
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
CF, MW, MZ = 4 / 3, 80.419, 91.188
N, REP = 80, 8   # 640 decay configurations per point; sigma from 8 replicas (4 understated it: pulls to 49 on the first read)
# side -> (evaluator, masses near the t of DKS, then the other); the W Z and W+W- sides their own amplitude (dkshp.X_W:
# DKS (3.3)-(3.8), (3.13)-(3.14), (3.19), the s-channel primitive with F^b = 0); W gamma its own (vgam.X_Wg: (4.13)-(4.15),
# Q_d A^a_gamma + Q_u A^b_gamma)
SIDES = {"uubar_ZZ_nlo:t": ("VV", MZ, MZ), "uubar_ZZ_nlo:u": ("VV", MZ, MZ),
         "v4_bbx_zz_nlo:t": ("VV", MZ, MZ), "v4_bbx_zz_nlo:u": ("VV", MZ, MZ),
         "v4_udx_wpz_nlo:t": ("WZ_t", MW, MZ), "v4_udx_wpz_nlo:u": ("WZ_u", MZ, MW),
         "v4_uux_wpwm_nlo:t": ("WW_u", MW, MW), "v4_ddx_wpwm_nlo:u": ("WW_d", MW, MW),
         "v4_bbx_az_nlo:t": ("Vg", MZ), "v4_bbx_az_nlo:u": ("Vg", MZ),
         "v4_udx_awp_nlo:t": ("Wg_t", MW), "v4_udx_awp_nlo:u": ("Wg_u", MW)}
W_EV = {"WW_u", "WW_d", "WZ_t", "WZ_u", "Wg_t", "Wg_u"}   # the sides with a W in the final
IQR_POOL = {"v4_bbx_az_nlo", "v4_udx_wpz_nlo", "v4_udx_awp_nlo", "v4_ddx_wpwm_nlo", "v4_bbx_wpwm_nlo"}


def X_point(arg):
    ev, rs, t, masses, seed = arg
    import dkshp
    import vgam
    import zzhp
    dkshp.rng = np.random.default_rng(seed)   # each replica its own decay angles
    xs = []
    for _ in range(REP):
        r = (zzhp.X_s(rs, -t, *masses, N=N) if ev == "VV" else vgam.X_Vg(rs, -t, masses[0], N=N) if ev == "Vg"
             else vgam.X_Wg(rs, -t, masses[0], ev[-1], N=N) if ev.startswith("Wg") else dkshp.X_W(rs, -t, *masses, ev, N=N))
        xs.append(sum(r.values()))
    return float(np.mean(xs)), float(np.std(xs, ddof=1) / np.sqrt(REP))


def u_amp(e, key, rs, built):
    """(v, c0 - U_dl, c0 - U_amp) on a side's placed points: U_amp from a4_check's rev-5 emulation (pre-build) or, built,
    from loop_factor(forward="amplitude") itself"""
    if not built:
        from analysis.loop_r import a4_check
        v, ydl, y5, _, _ = a4_check.side(e, key, rs)
        return v, ydl, y5
    from analysis.loop_r.forward_synth import SQRTS, V, V_MASSIVE, events
    from loop_factor import loop_factor
    m2, m3 = e["masses"]
    r = e[rs]
    p, v = events(float(rs), key.split(":")[1], m2, m3, V_MASSIVE if int(rs) == int(SQRTS[-1]) else V)
    assert np.allclose(v, r["v"])
    n = len(p)
    parts = {}
    cc = np.asarray(r["cc"]) if "cc" in r else None
    loop_factor(p.reshape(n, -1), np.broadcast_to(np.asarray(e["pdg"]), (n, 4)), soft_x0=0.7, forward="amplitude",
                cc=cc, cc_legs=r.get("cc_legs"), parts=parts)
    Ua = sum(np.broadcast_to(np.asarray(x, np.float64), (n,)) for x in parts.values())
    c0 = np.array(r["c0"], float)
    return v, c0 - np.array(r["Urun.dl"], float), c0 - Ua


# sides without a point-by-point source, the rev-5 form carried by topology (q q~ -> g V; q g -> q V's quark-exchange
# side) or BDK App. IV not coded (q g -> q V's no-exchange side): judged on T3 only (design rev 7, FIX 5)
UNSOURCED = ["v4_bbx_gz_nlo:t", "v4_bbx_gz_nlo:u", "v4_udx_gwp_nlo:t", "v4_udx_gwp_nlo:u", "v4_bg_bz_nlo:u",
             "v4_dg_dz_nlo:u", "v4_dg_uwm_nlo:u", "v4_bg_bz_nlo:t", "v4_dg_dz_nlo:t", "v4_dg_uwm_nlo:t"]
P4_T7 = 0.0052   # P(|t_7| > 4), Student t with 7 dof (sigma from 8 replicas)


def rev7():
    """design rev 7 on the built U_amp: per side and energy
      T1 (reference check, judged on Z Z and Z gamma; W sides listed until rev 11 passes): pulls |R - K| / sigma (the point's own), count beyond 4 against
         P4_T7 x n (fail when above the 99% Poisson bound of that expectation);
      T1' the slope of R in L over |t|/s <= 1e-3 (100 TeV judged, < 0.25);
      T2 dc_DKS/dL over the most forward decade at 100 TeV (< 0.25);
      T3 a(9) of c0 - U_amp at 100 TeV (|a| <= max(3 d, 0.05)), on these sides and the UNSOURCED ones;
      built: max|(c0 - U_amp)_built - (c0 - U_amp)_emulated| / max(1, |.|) on the DKS sides (< 1e-5; the built one
         takes |t| and p_i^2 from the momenta, whose float cancellation at |t| ~ 1 GeV^2 of s = 1e10 is ~1e-6 relative).
    -> data/a4_rev7.json, one line per side and energy"""
    from scipy.stats import poisson
    from analysis.loop_r.forward_synth import coeffs
    d = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "forward_synth_all.json")))
    A = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_dks.json")))
    res = {}
    for key in list(SIDES) + UNSOURCED:
        for rs in [k for k in d[key] if k.isdigit()]:
            v, ydl, yb = u_amp(d[key], key, rs, True)
            row = {}
            if int(rs) == 100000:
                a9 = coeffs(v, yb, full=True).get(9)
                row["T3_a9"] = a9[:2] if a9 else None
                row["T3"] = None if not a9 else bool(abs(a9[0]) <= max(3 * a9[1], 0.05))
            k = f"{key}@{rs}"
            if k in A:
                r = A[k]
                R = np.array(r["R"])
                pull = np.abs(R - r["K"]) / np.array(r["sigma"])   # each point's own 8-replica sigma: t with 7 dof
                n4, exp4 = int((pull > 4).sum()), P4_T7 * len(R)
                emu = np.array(r["residual_amp_minus_dks"]) + np.array(r["c_dks"])
                m = np.array(r["v"]) <= 1e-3 * 1.0001
                row.update(T1_n_beyond4=n4, T1_expected=exp4, T1_max_dev=r["max_dev"],
                           # the W sides judged too since design rev 11 passed (2026-12-20); W gamma's 8-replica verdict
                           # stands as read, rev 12's 32-replica one is wg32()'s
                           T1=bool(n4 <= poisson.ppf(0.99, exp4)),
                           T1p_slope=float(np.polyfit(np.log(1 / np.array(r["v"])[m]), R[m], 1)[0]),
                           T2_slope=r["c_dks_slope_fwd"], built_vs_emulated=float((np.abs(yb - emu) / np.maximum(1, np.abs(emu))).max()))
                if int(rs) == 100000:
                    row["T1p"] = bool(abs(row["T1p_slope"]) < 0.25)
                    row["T2"] = bool(abs(row["T2_slope"]) < 0.25)
                assert row["built_vs_emulated"] < 1e-5, (k, "the built U_amp differs from the rev-5 emulation")
            res[k] = row
    json.dump(res, open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_rev7.json"), "w"), indent=1)
    for k, r in res.items():
        print(f"{k:28s} " + " ".join(f"{a}={b:.3g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()
                                     if a not in ("T3_a9",)) + (f" a9={r['T3_a9'][0]:+.3f}+-{r['T3_a9'][1]:.3f}" if r.get("T3_a9") else ""))


def main(built=False, only=None, rep=None, seed0=0, out_name="a4_dks.json"):
    """only/rep/seed0/out: design rev 12 (wg32) reruns W gamma alone at 32 replicas on seeds from 10**8 (disjoint)"""
    global REP
    REP = rep or REP
    d = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "forward_synth_all.json")))
    spread = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "cat_spread_step27.json")))
    jobs, rows = [], {}
    for key, (ev, *masses) in SIDES.items():
        if only and key not in only:
            continue
        for rs in [k for k in d[key] if k.isdigit()]:
            v, ydl, y5 = u_amp(d[key], key, rs, built)
            s = float(rs) ** 2
            rows[(key, rs)] = (v, ydl, y5, masses)
            jobs += [(key, rs, i, (ev, float(rs), float(v[i] * s), masses, seed0 + 1000 * len(jobs) + i))
                     for i in range(len(v))]
    with Pool() as P:
        X = P.map(X_point, [j[3] for j in jobs])
    out = {}
    for (key, rs, i, _), x in zip(jobs, X):
        out.setdefault(f"{key}@{rs}", {"i": [], "X": [], "dX": []})
        o = out[f"{key}@{rs}"]
        o["i"].append(i), o["X"].append(x[0]), o["dX"].append(x[1])
    res = {}
    for (key, rs), (v, ydl, y5, masses) in rows.items():
        o = out[f"{key}@{rs}"]
        X, dX = np.array(o["X"]), np.array(o["dX"])
        t = v * float(rs) ** 2
        L = np.log(1 / v)
        l = [np.log(1 + M ** 2 / t) for M in masses]
        g = (L ** 2 - sum(x ** 2 for x in l)) / 2 - 1.5 * (L - sum(l))
        R = ydl - 2 * CF * X
        K = float(np.median(R))
        pull = np.abs(R - K) / (2 * CF * np.maximum(dX, 1e-12))
        cdks = 2 * CF * (X - g) + K
        pool = key.split(":")[0]
        iqr = None
        if pool in IQR_POOL and spread.get(pool, {}).get("status") == "U":
            iqr = [x for n, x in spread[pool]["pools"].items() if "_test_" in n][0]["vb_iqr"]
        res[f"{key}@{rs}"] = {
            "v": v.tolist(), "R": R.tolist(), "sigma": (2 * CF * dX).tolist(), "K": K,
            "max_dev": float(np.abs(R - K).max()), "max_pull": float(pull.max()),
            "residual_amp_minus_dks": (y5 - cdks).tolist(), "c_dks": cdks.tolist(),
            "c_dks_range": float(cdks.max() - cdks.min()),
            "c_dks_range_above_M2": float(np.ptp(cdks[t >= max(masses) ** 2])) if (t >= max(masses) ** 2).sum() else None,
            # the remainder's local slope dc/dL over the most forward decade: ~0 where it is bounded (|t| << M^2)
            "c_dks_slope_fwd": float(np.polyfit(L[v <= v.min() * 10.0001], cdks[v <= v.min() * 10.0001], 1)[0]),
            "t_over_M2_fwd": float(t.min() / max(masses) ** 2),
            # rev 6's per-point rule, kept as read; rev 7 (rev7()) counts points beyond 4 on Student t (7 dof)
            "iqr_vb": iqr, "verdict": "pass" if pull.max() <= 4 else "fail"}
    json.dump(res, open(os.path.join(ROOT, "analysis", "loop_r", "data", out_name), "w"), indent=1)
    for k, r in res.items():
        print(f"{k:28s} K {r['K']:6.3f} max|R-K| {r['max_dev']:.3f} max pull {r['max_pull']:.1f} {r['verdict']}"
              f" | range c_DKS {r['c_dks_range']:.2f} (|t|>=M^2: {r['c_dks_range_above_M2']})"
              f" max|c0-U_amp-c_DKS| {np.abs(r['residual_amp_minus_dks']).max():.3f} IQR(V/B) {r['iqr_vb']}")


def pools(rep=4, n=40, only=None):
    """step 27 test (ii') (design rev 8): on the pools' own window events (|t_side|/s < 0.01; forward_cat.py kin, CC CPU
    job, data/forward_kin_step27.json), the paper's remainder c_DKS = 2 C_F (X - g) at each event's sqrt s, |t| and
    masses; R = (c0 - U_amp) - c_DKS should be one constant (about 2.5, T1's K) per side; then the L^2 coefficient of
    c0 - U_amp (a_amp, as forward_cat amp_test reads it) against that of c_DKS on the same events (a_dks; limits._fit,
    bootstrap) and of R; the verdict fields here are rev 9's (superseded): the rule in force is rev 10's, applied by
    judge() on the events stored per side. only: recompute these sides and keep the others' stored rows (`pools W`:
    the four W sides, after their own amplitude replaced the Z-pair one, 2026-12-20). -> data/a4_pools.json"""
    global N, REP
    N, REP = n, rep
    from analysis.loop_r.limits import _fit
    K = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "forward_kin_step27.json")))
    fout = os.path.join(ROOT, "analysis", "loop_r", "data", "a4_pools.json")
    old = json.load(open(fout)) if only else {}
    K = {k: e for k, e in K.items() if not only or k in only}
    jobs = []
    for key, e in K.items():
        ev, *masses = SIDES[key]
        jobs += [(key, i, (ev, rs, t, masses, 7 * len(jobs) + i)) for i, (rs, t) in enumerate(zip(e["sqrts"], e["t"]))]
    with Pool() as P:
        X = P.map(X_point, [j[2] for j in jobs])
    res = {k: r for k, r in old.items() if k not in K}
    for key, e in K.items():
        idx = [j for j, job in enumerate(jobs) if job[0] == key]
        x = np.array([X[j][0] for j in idx])
        rs, t, ramp = (np.array(e[k]) for k in ("sqrts", "t", "ramp"))
        masses = SIDES[key][1:]
        L = np.log(rs ** 2 / t)
        l = [np.log1p(M ** 2 / t) for M in masses]
        g = (L ** 2 - sum(q ** 2 for q in l)) / 2 - 1.5 * (L - sum(l))
        cd = 2 * CF * (x - g)
        R = ramp - cd
        fa, fd, fr = _fit(L, ramp), _fit(L, cd), _fit(L, R)
        # rev 9 (repo-review FIX at 338bebe63): a_amp - a_dks = a(R) exactly (same events, linear fit), judged with
        # a(R)'s own bootstrap std, not the two correlated errors in quadrature; (1) R one constant: IQR(R) at most
        # half of IQR(c0 - U_amp) on the same events
        iqr = lambda y: float(np.subtract(*np.percentile(y, [75, 25])))
        c1 = iqr(R) <= 0.5 * iqr(ramp)
        c2 = abs(fr[0][0]) <= 2 * fr[1][0]
        res[key] = {"n": len(t), "t_over_M2_median": float(np.median(t / max(masses) ** 2)), "K_median": float(np.median(R)),
                    "R_iqr": iqr(R), "ramp_iqr": iqr(ramp), "a_amp": [fa[0][0], fa[1][0]], "a_dks": [fd[0][0], fd[1][0]],
                    "a_R": [fr[0][0], fr[1][0]], "c1": bool(c1), "c2": bool(c2),
                    "verdict": "pass" if c1 and c2 else "fail",
                    "events": {"L": L.tolist(), "ramp": ramp.tolist(), "c_dks": cd.tolist(),
                               "x_mc_sigma": [float(X[j][1]) for j in idx]}}
        r = res[key]
        print(f"{key:24s} n {r['n']} |t|/M^2 {r['t_over_M2_median']:.1f} K {r['K_median']:.2f} IQR(R) {r['R_iqr']:.2f} "
              f"IQR(ramp) {r['ramp_iqr']:.2f} a_amp {fa[0][0]:+.3f} a_dks {fd[0][0]:+.3f} a_R {fr[0][0]:+.4f}+-{fr[1][0]:.4f} "
              f"{r['verdict']}")
    json.dump(res, open(fout, "w"), indent=1)


def judge():
    """step 27 test (ii') under design rev 10, on data/a4_pools.json's stored events (no X recomputed): per side a(R),
    b(R) and their bootstrap std (limits._fit), IQR(R), IQR(c0 - U_amp), the IQR Monte Carlo noise alone gives
    (1.35 x 2 C_F x median per-event sigma of X); verdict on the Z-only sides |a(R)| <= max(3 sigma, 0.05) (rev 10);
    the W sides, now against their own amplitude (dkshp.X_W), listed with the same numbers but not judged until design
    rev 11 (which would judge them by that rule) passes review. -> data/a4_pools_judged.json, one JSON line printed"""
    from analysis.loop_r.limits import _fit
    P = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_pools.json")))
    iqr = lambda y: float(np.subtract(*np.percentile(y, [75, 25])))
    out = {}
    for key, r in P.items():
        ev = r["events"]
        L, ramp, cd = (np.asarray(ev[k], float) for k in ("L", "ramp", "c_dks"))
        R = ramp - cd
        f = _fit(L, R)
        o = out[key] = {"n": len(L), "a_R": f[0][0], "sig_a_R": f[1][0], "b_R": f[0][1], "sig_b_R": f[1][1],
                        "R_iqr": iqr(R), "ramp_iqr": iqr(ramp),
                        "mc_iqr": 1.35 * 2 * CF * float(np.median(ev["x_mc_sigma"])), "a_amp": r["a_amp"][0],
                        "a_dks": r["a_dks"][0], "t_over_M2_median": r["t_over_M2_median"]}
        o["reference"] = SIDES[key][0]
        o["verdict"] = "pass" if abs(o["a_R"]) <= max(3 * o["sig_a_R"], 0.05) else "fail"   # W sides too: rev 11 passed
    s = {"sides": out}
    for g, sel in (("z", lambda k: SIDES[k][0] not in W_EV), ("w", lambda k: SIDES[k][0] in W_EV)):
        o = [out[k] for k in out if sel(k)]
        s.update({f"{g}_pass": None if any(r["verdict"] == "listed" for r in o) else sum(r["verdict"] == "pass" for r in o),
                  f"{g}_n": len(o),
                  f"{g}_abs_a_R_max": max(abs(r["a_R"]) for r in o)})
    json.dump(s, open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_pools_judged.json"), "w"), indent=1)
    print(json.dumps(s))


WG = ["v4_udx_awp_nlo:t", "v4_udx_awp_nlo:u"]


def wg32():
    """design step 27 rev 12 (A): every W gamma point at REP = 32 (seeds from 10**8, disjoint from the 8-replica run's
    < 1e6 and wg_re.py's < 4e6); T1 per side and energy on Student t with 31 dof -> data/a4_dks_wg32.json"""
    from scipy.stats import poisson, t as student
    main(True, only=WG + ["v4_bbx_az_nlo:u"], rep=32, seed0=10 ** 8, out_name="a4_dks_wg32.json")   # Z gamma u: rev 12 (B) control
    f = os.path.join(ROOT, "analysis", "loop_r", "data", "a4_dks_wg32.json")
    A = json.load(open(f))
    p4 = float(2 * student.sf(4, 31))   # 3.65e-4
    for k, r in A.items():
        R, sg = np.array(r["R"]), np.array(r["sigma"])
        pull = (R - r["K"]) / sg
        n4 = int((np.abs(pull) > 4).sum())
        r.update(T1_n_beyond4=n4, T1_expected=p4 * len(R), T1=bool(n4 <= poisson.ppf(0.99, p4 * len(R))),
                 T1_fails=[{"v": r["v"][i], "R_minus_K": float(R[i] - r["K"]), "sigma": float(sg[i]),
                            "t_over_M2": r["v"][i] * float(k.split("@")[1]) ** 2 / (MZ if "az" in k else MW) ** 2}
                           for i in np.flatnonzero(np.abs(pull) > 4)])
        print(f"{k:28s} K {r['K']:.3f} max|R-K| {r['max_dev']:.4f} beyond4 {n4} (exp {p4 * len(R):.3f}) T1 {r['T1']}")
    json.dump(A, open(f, "w"), indent=1)


def wgscan(rs=10000.0, n=10, rep=32):
    """design step 27 rev 12 (B): X alone (no truth off the placed grid: the MG5 evaluator runs on the sites) at 32
    replicas on n points log-spaced over v in [1e-5, 3e-4] at 10 TeV, W gamma t and u and Z gamma u at the same |t|/M^2,
    plus X at v (1 +- 0.01) around the u-side outlier v = 3.98e-5; R - K on the placed points of that range comes from
    wg32 -> data/a4_wgscan.json"""
    global REP
    REP = rep
    vs = np.geomspace(1e-5, 3e-4, n)
    v0 = 3.98e-5
    pts = [("Wg_u", v) for v in vs] + [("Wg_t", v) for v in vs] + [("Vg", v * MZ ** 2 / MW ** 2) for v in vs] + \
          [("Wg_u", v0 * f) for f in (0.99, 1.0, 1.01)]
    jobs = [(ev, rs, float(v * rs ** 2), (MZ,) if ev == "Vg" else (MW,), 2 * 10 ** 8 + 1000 * i) for i, (ev, v) in enumerate(pts)]
    with Pool() as P:
        X = P.map(X_point, jobs)
    out = [{"ev": ev, "v": float(v), "t_over_M2": float(v * rs ** 2 / (MZ if ev == "Vg" else MW) ** 2),
            "X": x[0], "dX": x[1]} for (ev, v), x in zip(pts, X)]
    json.dump(out, open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_wgscan.json"), "w"), indent=1)
    for o in out:
        print(f"{o['ev']:5s} v {o['v']:.3e} |t|/M^2 {o['t_over_M2']:.3f} X {o['X']:.4f} +- {o['dX']:.4f}")
    # rev 12 (B) bars, 4 sigma each
    def loo(v, y, e):   # max over points of |y_i - weighted quadratic fit in ln v of the others| / hypot(e_i, fit's own error at z_i)
        z = np.log(v)
        worst = 0.0
        for i in range(len(v)):
            c, C = np.polyfit(np.delete(z, i), np.delete(y, i), 2, w=1 / np.delete(e, i), cov="unscaled")
            J = z[i] ** np.arange(2, -1, -1)
            worst = max(worst, abs(y[i] - np.polyval(c, z[i])) / np.hypot(e[i], np.sqrt(J @ C @ J)))
        return float(worst)
    bars = {}
    for ev in ("Wg_u", "Wg_t", "Vg"):
        o = [x for x in out[:3 * n] if x["ev"] == ev]
        bars[f"X_smooth.{ev}"] = loo(np.array([x["v"] for x in o]), np.array([x["X"] for x in o]), np.array([x["dX"] for x in o]))
    lo, mid, hi = out[3 * n:]
    bars["X_jump_v0"] = abs(mid["X"] - (lo["X"] + hi["X"]) / 2) / np.hypot(mid["dX"], (lo["dX"] + hi["dX"]) / 2)
    W = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_dks_wg32.json")))
    offsets = {}
    # R - K on the placed points over the same |t|/M^2 window: W gamma at 10 TeV; the Z gamma u control at every energy,
    # v scaled by (10 TeV / sqrt s)^2 M_Z^2/M_W^2
    for key, e in [(k, rs) for k in WG] + [("v4_bbx_az_nlo:u", e) for e in (1000.0, 10000.0, 100000.0)]:
        r = W[f"{key}@{int(e)}"]
        v, R, sg = (np.array(r[k]) for k in ("v", "R", "sigma"))
        f = (rs / e) ** 2 * (MZ ** 2 / MW ** 2 if "az" in key else 1.0)
        m = (v >= 1e-5 * f * 0.9999) & (v <= 3e-4 * f * 1.0001)
        bars[f"RK_smooth.{key}@{int(e)}"] = loo(v[m], R[m] - r["K"], sg[m])
        w = 1 / sg[m] ** 2   # rev 13: the offset branch is read on the window's weighted mean of R - K
        offsets[f"{key}@{int(e)}"] = {"n": int(m.sum()), "mean": float((w * (R[m] - r["K"])).sum() / w.sum()),
                                      "err": float(w.sum() ** -0.5)}
    for k, x in bars.items():
        print(f"{k:28s} {x:6.2f} sigma -> {'beyond 4' if x > 4 else 'within 4'}")
    for k, o in offsets.items():
        print(f"RK_offset.{k:28s} n {o['n']} weighted mean {o['mean']:+.4f} +- {o['err']:.4f}")
    json.dump({"points": out, "bars_sigma": bars, "RK_offsets": offsets}, open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_wgscan.json"), "w"), indent=1)


def facts():
    """the W sides' numbers par:loopr_forward_amp states (rev 11 and rev 12 reads), last line JSON"""
    D = lambda f: json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", f)))
    J, A, G = D("a4_pools_judged.json"), D("a4_dks.json"), D("a4_dks_wg32.json")
    WS = [k for k in SIDES if SIDES[k][0] in W_EV and not SIDES[k][0].startswith("Wg")]
    K = [A[k]["K"] for k in A if k.split("@")[0] in WS]
    f = {"w_n": J["w_n"], "w_pass": J["w_pass"], "w_abs_a_R_max": round(J["w_abs_a_R_max"], 4),
         "wz_t_b_R": round(J["sides"]["v4_udx_wpz_nlo:t"]["b_R"], 2), "wz_t_sig_b_R": round(J["sides"]["v4_udx_wpz_nlo:t"]["sig_b_R"], 2),
         "wz_u_b_R": round(J["sides"]["v4_udx_wpz_nlo:u"]["b_R"], 2), "wz_u_sig_b_R": round(J["sides"]["v4_udx_wpz_nlo:u"]["sig_b_R"], 2),
         "K_W_min": round(min(K), 2), "K_W_max": round(max(K), 2),
         "wg_max_dev": round(max(G[k]["max_dev"] for k in G if k.split("@")[0] in WG), 3),
         "wg_beyond4": sum(G[k]["T1_n_beyond4"] for k in G if k.split("@")[0] in WG),
         "wg_n": sum(len(G[k]["v"]) for k in G if k.split("@")[0] in WG)}
    print(json.dumps(f))


if __name__ == "__main__":
    W = [k for k, v in SIDES.items() if v[0] in W_EV]
    {"rev7": rev7, "facts": facts, "wg32": wg32, "wgscan": wgscan, "pools": lambda: pools(only=W if sys.argv[2:3] == ["W"] else None), "judge": judge}.get(
        (sys.argv[1:] or [""])[0], lambda: main("--built" in sys.argv))()

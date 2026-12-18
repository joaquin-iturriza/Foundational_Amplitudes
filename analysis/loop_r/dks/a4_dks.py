"""loop_r step 27 design rev 6, A4 (massive finals) tested against the paper point by point. On every placed point
(data/forward_synth_all.json) of the q q~ -> V V' and q q~ -> V gamma sides with a light-quark exchange:
  R = (c0 - U_dl) - 2 C_F X,
X the finite remainder of Dixon-Kunszt-Signer hep-ph/9803250 at the point's |t| and masses (dkshp.py, 60 digits; the
primitive-a V V' form for Z Z, W Z, W+W-; eqs. 4.4-4.7 for Z gamma, W gamma), decay-angle averaged by Monte Carlo
(REP independent replicas of N events; sigma = their standard error). The test: R is one constant K per side and
energy (the scheme constant: DKS's pole part depends on s only), max|R - median R| within 4 sigma of the point (about 1200 points);
then U_amp (rev 5) leaves exactly c_DKS = 2 C_F (X - g) + K, g = (L^2 - sum l_i^2)/2 - 3/2 (L - sum l_i), whose range
over the points is listed against the pool's IQR(V/B) (data/cat_spread_step27.json, test rows). Written so that
c0 - U_amp is taken from the a4_check emulation of rev 5 (pre-build) or from loop_factor (--built).
    python analysis/loop_r/dks/a4_dks.py [--built]   -> data/a4_dks.json and one line per side and energy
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
# side -> (evaluator, masses near the t of DKS, then the other); W Z / W gamma use the Z Z / Z gamma primitive with W
# masses (DKS's extra s-channel primitive not coded): said in the design, checked by R itself
SIDES = {"uubar_ZZ_nlo:t": ("VV", MZ, MZ), "uubar_ZZ_nlo:u": ("VV", MZ, MZ),
         "v4_bbx_zz_nlo:t": ("VV", MZ, MZ), "v4_bbx_zz_nlo:u": ("VV", MZ, MZ),
         "v4_udx_wpz_nlo:t": ("VV", MW, MZ), "v4_udx_wpz_nlo:u": ("VV", MZ, MW),
         "v4_uux_wpwm_nlo:t": ("VV", MW, MW), "v4_ddx_wpwm_nlo:u": ("VV", MW, MW),
         "v4_bbx_az_nlo:t": ("Vg", MZ), "v4_bbx_az_nlo:u": ("Vg", MZ),
         "v4_udx_awp_nlo:t": ("Vg", MW), "v4_udx_awp_nlo:u": ("Vg", MW)}
IQR_POOL = {"v4_bbx_az_nlo", "v4_udx_wpz_nlo", "v4_udx_awp_nlo", "v4_ddx_wpwm_nlo", "v4_bbx_wpwm_nlo"}


def X_point(arg):
    ev, rs, t, masses, seed = arg
    import dkshp
    import vgam
    import zzhp
    dkshp.rng = np.random.default_rng(seed)   # each replica its own decay angles
    xs = []
    for _ in range(REP):
        r = zzhp.X_s(rs, -t, *masses, N=N) if ev == "VV" else vgam.X_Vg(rs, -t, masses[0], N=N)
        xs.append(sum(r.values()))
    return float(np.mean(xs)), float(np.std(xs, ddof=1) / np.sqrt(REP))


def u_amp(e, key, rs, built):
    from analysis.loop_r import a4_check
    v, ydl, y5, _, _ = a4_check.side(e, key, rs)
    if built:
        raise SystemExit("--built: take c0 - U_amp from loop_factor once A4 is in it (step 27 rev 6, after the build)")
    return v, ydl, y5


def main(built=False):
    d = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "forward_synth_all.json")))
    spread = json.load(open(os.path.join(ROOT, "analysis", "loop_r", "data", "cat_spread_step27.json")))
    jobs, rows = [], {}
    for key, (ev, *masses) in SIDES.items():
        for rs in [k for k in d[key] if k.isdigit()]:
            v, ydl, y5 = u_amp(d[key], key, rs, built)
            s = float(rs) ** 2
            rows[(key, rs)] = (v, ydl, y5, masses)
            jobs += [(key, rs, i, (ev, float(rs), float(v[i] * s), masses, 1000 * len(jobs) + i))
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
            "iqr_vb": iqr, "verdict": "pass" if pull.max() <= 4 else "fail"}   # ~1200 points: one 4 sigma by chance ~8%
    json.dump(res, open(os.path.join(ROOT, "analysis", "loop_r", "data", "a4_dks.json"), "w"), indent=1)
    for k, r in res.items():
        print(f"{k:28s} K {r['K']:6.3f} max|R-K| {r['max_dev']:.3f} max pull {r['max_pull']:.1f} {r['verdict']}"
              f" | range c_DKS {r['c_dks_range']:.2f} (|t|>=M^2: {r['c_dks_range_above_M2']})"
              f" max|c0-U_amp-c_DKS| {np.abs(r['residual_amp_minus_dks']).max():.3f} IQR(V/B) {r['iqr_vb']}")


if __name__ == "__main__":
    main("--built" in sys.argv)

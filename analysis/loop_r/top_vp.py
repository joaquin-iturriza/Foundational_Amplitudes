"""loop_r step 29: the 100 TeV energy dependence par:loopr_forward_single sets aside. Per placed side
(data/forward_synth_all.json), D(v) = c0(100 TeV) - c0(1 TeV) at equal v = |t_side|/s, fitted as
D = c x [P(v s_100/m_t^2) - P(v s_1/m_t^2)] + k, P(x) = int_0^1 z(1-z) ln(1 + z(1-z) x) dz the subtracted top-quark
vacuum polarisation at spacelike |t| (a top loop in a t-channel gluon gives c = -8 T_F = -4 in V/B's units).
The s-channel check (step 28 rev 4): on q q~ -> q' q~' with a pure-QCD Born the only top loop at one loop is the
s-channel gluon's, so D is constant in v; it is set against +-4 [Re P_T(s_100/m_t^2) - Re P_T(s_1/m_t^2)], P_T(x) =
int_0^1 z(1-z) ln|1 - z(1-z) x| dz the time-like real part, and against the space-like P at s. Excluded from it: the
legacy uubar_ddbar_qcdborn_nlo (not catalog_v4, default param card), whose constant 12.414 is neither 4 dRe P_T
(6.274) nor twice it (12.548); listed open (step 28 rev 5).
    python3 analysis/loop_r/top_vp.py   -> data/top_vp.json, one line per side whose D varies by more than 0.01
"""
import json
import os

import sys

import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from mg5_pipeline_final import V4_MT as MT   # noqa: E402  (172.5, every catalog_v4 entry's MT, internal tops too)
S_CHANNEL = ["v4_bbx_ccx_qcdborn_nlo", "v4_ddx_bbx_qcdborn_nlo", "v4_ddx_ccx_qcdborn_nlo"]


def P(x):
    return quad(lambda z: z * (1 - z) * np.log1p(z * (1 - z) * x), 0, 1)[0]


def P_T(x):
    """the time-like real part of P at q^2 = x m^2 (the cut at z(1-z) x = 1 split out for quad)"""
    f = lambda z: z * (1 - z) * np.log(abs(1 - z * (1 - z) * x))
    pts = [(1 - np.sqrt(1 - 4 / x)) / 2, (1 + np.sqrt(1 - 4 / x)) / 2] if x > 4 else None
    return quad(f, 0, 1, points=pts, limit=200)[0]


def a_bound(sqrts, lam=None, c_range=(0.05, 0.9)):
    """the largest |a| (L^2 coefficient over synth5's fit window, the last two decades, forward_synth.coeffs) that
    4 P or 4 Re P_T of one gluon propagator at q^2 = c lambda^e s (e = 1, 2; c over synth5's C_RANGE) adds along a
    direction at sqrt s: the d term an unmeasured top VP adds at 10 TeV (step 28 rev 5, 0.0032 there)"""
    from analysis.loop_r.forward_synth import coeffs, settle
    if lam is None:
        lam = np.concatenate([[1e-1, 1e-2], 10.0 ** -np.arange(3, 6.0001, 0.2)])   # synth5.LAM
    worst = 0.0
    for c in np.exp(np.linspace(np.log(c_range[0]), np.log(c_range[1]), 9)):
        for e in (1, 2):
            for f in (P, P_T):
                dec = coeffs(lam, np.array([4 * f(c * x ** e * sqrts ** 2 / MT ** 2) for x in lam]), full=True)
                worst = max(worst, abs(settle(dec, 0)[0]))
    return worst


def s_channel(out):
    """the constant D of the pure-QCD-Born s-channel sides against 4 dP_T(s) (time-like) and 4 dP(s) (space-like)"""
    dT = P_T(1e10 / MT ** 2) - P_T(1e6 / MT ** 2)
    dS = P(1e10 / MT ** 2) - P(1e6 / MT ** 2)
    rec = {"m_t": MT, "4dP_T": 4 * dT, "4dP_spacelike": 4 * dS, "sides": {}}
    for k, r in out.items():
        if k.split(":")[0] in S_CHANNEL:
            rec["sides"][k] = {"const": r["const"], "D_spread": r["D_spread"], "const - 4dP_T": r["const"] - 4 * dT,
                               "const + 4dP_T": r["const"] + 4 * dT}
    return rec


def main():
    d = json.load(open(os.path.join(HERE, "data", "forward_synth_all.json")))
    out = {}
    for k, e in d.items():
        if "1000" not in e or "100000" not in e:
            continue
        c = [dict(zip(np.round(np.log10(e[rs]["v"]), 2), np.asarray(e[rs]["c0"], float))) for rs in ("1000", "100000")]
        lv = np.array([x for x in sorted(set(c[0]) & set(c[1])) if np.isfinite(c[0][x]) and np.isfinite(c[1][x])])
        if len(lv) < 4:
            continue
        D = np.array([c[1][x] - c[0][x] for x in lv])
        F = np.array([P(10 ** x * 1e10 / MT ** 2) - P(10 ** x * 1e6 / MT ** 2) for x in lv])
        A = np.vstack([F, np.ones_like(F)]).T
        (cf, k0) = np.linalg.lstsq(A, D, rcond=None)[0]
        out[k] = {"pdg": e.get("pdg"), "D_spread": float(np.ptp(D)), "coef": float(cf), "const": float(k0),
                  "max_resid": float(np.abs(A @ [cf, k0] - D).max()), "n": len(lv)}
    out["s_channel_check"] = sc = s_channel(out)
    json.dump(out, open(os.path.join(HERE, "data", "top_vp.json"), "w"), indent=1)
    print(f"s channel: 4 dP_T = {sc['4dP_T']:.6f}, 4 dP(spacelike) = {sc['4dP_spacelike']:.6f}, m_t {MT}")
    for k, r in sc["sides"].items():
        print(f"  {k:28s} const {r['const']:+.6f}  const - 4dP_T {r['const - 4dP_T']:+.2e}  "
              f"const + 4dP_T {r['const + 4dP_T']:+.4f}")
    for k, r in out.items():
        if k != "s_channel_check" and r["D_spread"] > 0.01:
            print(f"{k:28s} spread {r['D_spread']:7.3f} coef {r['coef']:+8.3f} const {r['const']:+8.3f} "
                  f"max resid {r['max_resid']:.4f}")


if __name__ == "__main__":
    assert abs(P(1e8) - (np.log(1e8) / 6 - 5 / 18)) < 1e-6   # large-x limit of P
    assert abs(P_T(1e8) - (np.log(1e8) / 6 - 5 / 18)) < 1e-6   # the same limit time-like (Re ln(-x) = ln x)
    main()

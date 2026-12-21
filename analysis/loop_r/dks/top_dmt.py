"""loop_r step 27 rev 15 / 15b (design_step27.txt): the m_t dependence of b b~ -> W+W-'s top side read pointwise.
Dc0 = c0(m_t = 300) - c0(m_t = 172.5) on the same momenta (data/top_heldout.json) cancels every m_t-independent term
(U_dl is identical on both builds), so no window fit is needed. Printed per sqrt s: the local slope
c_loc = (dDc0/dL) / ln(300^2/172.5^2), L = ln(s/|u|), on adjacent points with v <= 1e-2 and |u| >= 3 m_t(300)^2,
and the plateau: the median and range of c_loc over v <= 1e-3, |u| >= 1e3 m_t(300)^2. Then the apparent c that each
single-log hypothesis predicts for a pair of masses: H1 C_F ln(m_t^2 + M_W^2) L, H2 C_F ln(m_t^2) L, H3 (C_F/2) ln m_t^2 L.
    python3 analysis/loop_r/dks/top_dmt.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "top_heldout.json")
CF, MW2 = 4 / 3, 80.419 ** 2
M1, M2 = 172.5, 300.0


def local_slopes(v, dc, s, m1, m2):
    """(v midpoints, |u| midpoints, c_loc) on adjacent finite points"""
    ok = np.isfinite(dc)
    v, dc = v[ok], dc[ok]
    L = np.log(1 / v)
    return (np.sqrt(v[1:] * v[:-1]), np.sqrt(v[1:] * v[:-1]) * s,
            np.diff(dc) / np.diff(L) / np.log(m2 ** 2 / m1 ** 2))


def plateau(vm, um, c, m2, vmax=1e-3, rmin=1e3):
    m = (vm <= vmax * 1.0001) & (um >= rmin * m2 ** 2)
    return (float(np.median(c[m])), float(c[m].min()), float(c[m].max()), int(m.sum())) if m.any() else None


def apparent(m1, m2):
    """apparent c = (coefficient of L in Dc0) / ln(m2^2/m1^2) under each hypothesis"""
    d = np.log(m2 ** 2 / m1 ** 2)
    return {"H1 CF ln(mt^2+MW^2)": CF * np.log((m2 ** 2 + MW2) / (m1 ** 2 + MW2)) / d, "H2 CF ln mt^2": CF,
            "H3 CF/2 ln mt^2": CF / 2}


def s_slope(A, B, lo, hi, vmax=1e-3):
    """rev 15b: B(u) = d Dc0 / d ln s at fixed |u|, from sqrt s lo and hi (Dc0 at hi interpolated in ln|u|).
    Dc0 is mu-independent (the Born has no alpha_s, the poles do not depend on m_t), so at a fixed mu the top graphs
    other than the box depend on u only and B is the box's (Ellis-Zanderighi 0712.1851 Box 8) ln s coefficient.
    Returns [(|u|, B_data, B_fwd_top = -2 C_F Dln(m_t^2 + |u|), B_eik = -C_F D f)], f = 2 ln(m_t^2 + |u|) - ln m_t^2 the
    Box 8 / KLPV eq. (1.3) coefficient of ln s, its normalization -C_F fixed by the massless -2 C_F ln s ln|u|"""
    out = []
    s1, s2 = float(lo) ** 2, float(hi) ** 2
    v1, v2 = np.array(A[lo]["v"]), np.array(A[hi]["v"])
    d1 = np.array(B[lo]["c0"], float) - np.array(A[lo]["c0"], float)
    d2 = np.array(B[hi]["c0"], float) - np.array(A[hi]["c0"], float)
    ok = np.isfinite(d2)
    if not ok.any():   # no finite point at the higher energy: no slope to read
        return out
    x = np.log(v2[ok] * s2)
    o = np.argsort(x)
    xs, ys, ix = x[o], d2[ok][o], np.flatnonzero(ok)[o]   # ix: each finite point's index in the stored grid
    f = lambda u, m: 2 * np.log(m ** 2 + u) - np.log(m ** 2)
    for vv, dd in zip(v1, d1):
        u = vv * s1
        lu = np.log(u)
        if vv > vmax * 1.0001 or not np.isfinite(dd) or not xs[0] <= lu <= xs[-1]:
            continue
        j = min(max(int(np.searchsorted(xs, lu)), 1), len(xs) - 1)
        # rev 15e: never interpolate across a failed (NaN) high-energy point: the bracket must be grid neighbours
        if min(abs(xs[j - 1] - lu), abs(xs[j] - lu)) > 1e-9 and abs(int(ix[j]) - int(ix[j - 1])) != 1:
            continue
        bd = (np.interp(lu, xs, ys) - dd) / np.log(s2 / s1)
        out.append((u, bd, -2 * CF * np.log((M2 ** 2 + u) / (M1 ** 2 + u)), -CF * (f(u, M2) - f(u, M1))))
    return out


def selftest():
    v = 10.0 ** -np.arange(1, 11.0001, 0.2)
    s = 1e12
    dc = 0.77 * np.log(M2 ** 2 / M1 ** 2) * np.log(1 / v) + 3.0   # a pure c = 0.77 single log plus a constant
    vm, um, c = local_slopes(v, dc, s, M1, M2)
    assert np.allclose(c, 0.77), c
    assert abs(plateau(vm, um, c, M2)[0] - 0.77) < 1e-12
    # s_slope reads back a Dc0 = beta(u) ln s + alpha(u) exactly
    beta = lambda u: -2 * CF * np.log((M2 ** 2 + u) / (M1 ** 2 + u))
    fake = lambda rs: {"v": v.tolist(), "c0": (beta(v * float(rs) ** 2) * 2 * np.log(float(rs)) + np.log(v * float(rs) ** 2)).tolist()}
    A0 = {rs: {"v": v.tolist(), "c0": [0.0] * len(v)} for rs in ("100000", "1000000")}
    B0 = {rs: fake(rs) for rs in ("100000", "1000000")}
    r = s_slope(A0, B0, "100000", "1000000")
    assert r and max(abs(b - f) for _, b, f, _ in r) < 2e-2, max(abs(b - f) for _, b, f, _ in r)
    # a NaN gap at the high energy: every |u| on a failed point or between two finite points it separates is skipped,
    # the rest read as before (1000 TeV: u = v s1 lands on the grid; 300 TeV: between grid points)
    for hi in ("1000000", "300000"):
        A1 = {rs: {"v": v.tolist(), "c0": [0.0] * len(v)} for rs in ("100000", hi)}
        B1 = {rs: fake(rs) for rs in ("100000", hi)}
        c = np.array(B1[hi]["c0"])
        c[20:23] = np.nan
        B1[hi]["c0"] = c.tolist()
        r1 = s_slope(A1, B1, "100000", hi)
        lo_u, hi_u = v[23] * float(hi) ** 2 * 1.0001, v[19] * float(hi) ** 2 / 1.0001   # inside the bracketing finite points
        assert r1 and not any(lo_u < u < hi_u for u, *_ in r1), [u for u, *_ in r1 if lo_u < u < hi_u]
        full = {round(u, 6): b for u, b, *_ in s_slope(A1, {rs: fake(rs) for rs in ("100000", hi)}, "100000", hi)}
        assert {round(u, 6): b for u, b, *_ in r1} == {x: b for x, b in full.items() if not lo_u < x < hi_u}


def main():
    d = json.load(open(DATA))
    A, B = d["v4_bbx_wpwm_nlo:u"], d["v4_bbx_wpwm_mt300_nlo:u"]
    for rs in ("100000", "300000", "1000000"):
        s = float(rs) ** 2
        v = np.array(A[rs]["v"])
        assert np.allclose(v, B[rs]["v"])
        assert np.allclose(np.array(A[rs]["Urun.dl"], float), np.array(B[rs]["Urun.dl"], float), equal_nan=True)
        dc = np.array(B[rs]["c0"], float) - np.array(A[rs]["c0"], float)
        vm, um, c = local_slopes(v, dc, s, M1, M2)
        sel = (vm <= 1.2e-2) & (um >= 3 * M2 ** 2)
        print(f"sqrt s {rs} GeV, c_loc at v : |u|/m_t(300)^2 :")
        print("  " + " ".join(f"{a:.0e}:{b / M2 ** 2:.0e}:{x:+.2f}" for a, b, x in zip(vm[sel], um[sel], c[sel])))
        p = plateau(vm, um, c, M2)
        print("  plateau (v <= 1e-3, |u| >= 1e3 m_t^2):",
              "none" if p is None else f"median {p[0]:.3f}, range {p[1]:.3f}..{p[2]:.3f} over {p[3]} slopes")
    for lo, hi in (("100000", "1000000"), ("100000", "300000"), ("300000", "1000000")):
        print(f"B(u) = d Dc0 / d ln s at fixed |u|, sqrt s {lo} -> {hi}: |u|/m_t(172.5)^2 : data / fwd_top / eikonal box")
        r = s_slope(A, B, lo, hi)
        print("  " + " ".join(f"{u / M1 ** 2:.1e}:{b:+.2f}/{f:+.2f}/{e:+.2f}" for u, b, f, e in r))
    for pair in ((M1, M2), (100.0, M1), (M1, 500.0)):
        print(f"apparent c for m_t {pair[0]:g} -> {pair[1]:g}:",
              ", ".join(f"{k} {x:.3f}" for k, x in apparent(*pair).items()))


if __name__ == "__main__":
    selftest()
    main()

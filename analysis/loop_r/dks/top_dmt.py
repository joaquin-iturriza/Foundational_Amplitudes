"""loop_r step 27 rev 15 (design_step27.txt): the m_t dependence of b b~ -> W+W-'s top side read pointwise.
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


def selftest():
    v = 10.0 ** -np.arange(1, 11.0001, 0.2)
    s = 1e12
    dc = 0.77 * np.log(M2 ** 2 / M1 ** 2) * np.log(1 / v) + 3.0   # a pure c = 0.77 single log plus a constant
    vm, um, c = local_slopes(v, dc, s, M1, M2)
    assert np.allclose(c, 0.77), c
    assert abs(plateau(vm, um, c, M2)[0] - 0.77) < 1e-12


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
    for pair in ((M1, M2), (100.0, M1), (M1, 500.0)):
        print(f"apparent c for m_t {pair[0]:g} -> {pair[1]:g}:",
              ", ".join(f"{k} {x:.3f}" for k, x in apparent(*pair).items()))


if __name__ == "__main__":
    selftest()
    main()

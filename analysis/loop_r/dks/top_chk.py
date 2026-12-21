"""loop_r step 27 rev 14b: the top-exchange side of b b~ -> W+W- (design_step27.txt rev 14 / 14b).
Per window k of |u|/s in [10^-(k+1), 10^-(k-1)] (forward_synth.coeffs) the L^2 and L coefficients of c0 - U_dl - F,
F one of: none, U_amp (the massless term the top gate keeps), the hard switch (U_amp's term for |u| > m_t^2, nothing
below), fwd_top (the ansatz C_F L_m^2 - 3 C_F L_m, L_m = ln(s/(|u| + m_t^2))) and fwd_top with the W-mass logs.
Each window is labelled by its |u| bounds: deep (|u|max <= m_t^2/30), light (|u|min >= 30 m_t^2 and v max <= 10^-2),
wide (v max > 10^-2), transition (the rest). Bar (rev 14b): |a| <= max(3 d, 0.05).
    python3 analysis/loop_r/dks/top_chk.py [data.json key m_t]   # default: forward_synth_all.json, the u side, V4_MT
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from analysis.loop_r.forward_synth import coeffs   # noqa: E402

CF, MW, FLOOR = 4 / 3, 80.419, 0.05


def eps_check(m2=172.5 ** 2):
    """the eps-expansion of KLPV hep-ph/0207169 eq. (1.3)'s x integral, (m^2 - u) int_0^1 [(1-x)(m^2 - x u)]^(-1+eps)
    dx = 1/eps + ln[(m^2 - u)^2/m^2] + O(eps) (mu = 1 GeV), checked numerically: the finite part from eps = 1e-5 and
    2e-5 by Richardson against the closed form, at |u| << m^2, ~ m^2, >> m^2"""
    from scipy.integrate import quad
    for u in (-1.0, -m2, -1e4 * m2):
        def I(e):   # (1-x)^(-1+eps) split out exactly: int (1-x)^(-1+e) g(x) = g(1)/e + int (g(x) - g(1))/(1-x)^(1-e)
            g = lambda x: (m2 - u) * (m2 - x * u) ** (-1 + e)
            return g(1) / e + quad(lambda x: (g(x) - g(1)) * (1 - x) ** (-1 + e), 0, 1, limit=200)[0]
        f1, f2 = I(1e-5) - 1e5, I(2e-5) - 5e4
        fin = 2 * f1 - f2   # O(eps) removed
        ref = np.log((m2 - u) ** 2 / m2)
        assert abs(fin - ref) < 1e-4 * max(1, abs(ref)), (u, fin, ref)
        print(f"eq. (1.3) at u/m^2 = {u / m2:.1e}: finite part {fin:.6f}, ln[(m^2-u)^2/m^2] {ref:.6f}")


def regime(v, s, mt2, k):
    m = (v <= 10.0 ** -(k - 1) * 1.0001) & (v >= 10.0 ** -(k + 1) / 1.0001)
    umin, umax, vmax = v[m].min() * s, v[m].max() * s, v[m].max()
    if vmax > 1e-2 * 1.0001:
        return "wide"
    if umax <= mt2 / 30:
        return "deep"
    if umin >= 30 * mt2:
        return "light"
    return "transition"


def main(path, key, mt):
    e = json.load(open(path))[key]
    mt2 = mt ** 2
    out = {}
    for rs in sorted((k for k in e if k.isdigit()), key=int):
        r = e[rs]
        v = np.array(r["v"])
        s = float(rs) ** 2
        u = v * s
        y = np.array(r["c0"], float) - np.array(r["Urun.dl"], float)
        L, Lm = np.log(1 / v), np.log(s / (u + mt2))
        lwm = np.log1p(MW ** 2 / (u + mt2))
        F = {"none": 0 * L,
             "U_amp": CF * L ** 2 - 3 * CF * L,   # the top gate: massless L, no W-mass logs
             "switch": np.where(u > mt2, CF * L ** 2 - 3 * CF * L, 0.0),
             "fwd_top": CF * Lm ** 2 - 3 * CF * Lm,
             "fwd_top_W": CF * (Lm ** 2 - 2 * lwm ** 2) - 3 * CF * (Lm - 2 * lwm)}
        C = {n: coeffs(v, y - f, full=True) for n, f in F.items()}
        print(f"sqrt s {rs} GeV, m_t {mt}: m_t^2/s = {mt2 / s:.1e}")
        for k in C["none"]:
            reg = regime(v, s, mt2, k)
            cells = []
            for n, c in C.items():
                a, da, b, db = c[k]
                ok = "ok" if abs(a) <= max(3 * da, FLOOR) else "--"
                cells.append(f"{n} a{a:+.2f}({da:.2f}){ok} b{b:+.1f}")
                out.setdefault(rs, {}).setdefault(str(k), {"regime": reg})[n] = [a, da, b, db]
            print(f"  k{k} {reg:10s} " + " | ".join(cells))
    return out


if __name__ == "__main__":
    eps_check()
    a = sys.argv[1:]
    main(a[0] if a else os.path.join(ROOT, "analysis/loop_r/data/forward_synth_all.json"),
         a[1] if len(a) > 1 else "v4_bbx_wpwm_nlo:u",
         float(a[2]) if len(a) > 2 else __import__("mg5_pipeline_final").V4_MT)

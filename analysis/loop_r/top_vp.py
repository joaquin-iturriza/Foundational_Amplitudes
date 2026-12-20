"""loop_r step 29: the 100 TeV energy dependence par:loopr_forward_single sets aside. Per placed side
(data/forward_synth_all.json), D(v) = c0(100 TeV) - c0(1 TeV) at equal v = |t_side|/s, fitted as
D = c x [P(v s_100/m_t^2) - P(v s_1/m_t^2)] + k, P(x) = int_0^1 z(1-z) ln(1 + z(1-z) x) dz the subtracted top-quark
vacuum polarisation at spacelike |t| (a top loop in a t-channel gluon gives c = -8 T_F = -4 in V/B's units).
    python3 analysis/loop_r/top_vp.py   -> data/top_vp.json, one line per side whose D varies by more than 0.01
"""
import json
import os

import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
MT = 173.0   # shortcut: m_t of the MG5 param card assumed, not read; read it if the residual matters at 1e-2


def P(x):
    return quad(lambda z: z * (1 - z) * np.log1p(z * (1 - z) * x), 0, 1)[0]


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
    json.dump(out, open(os.path.join(HERE, "data", "top_vp.json"), "w"), indent=1)
    for k, r in out.items():
        if r["D_spread"] > 0.01:
            print(f"{k:28s} spread {r['D_spread']:7.3f} coef {r['coef']:+8.3f} const {r['const']:+8.3f} "
                  f"max resid {r['max_resid']:.4f}")


if __name__ == "__main__":
    assert abs(P(1e8) - (np.log(1e8) / 6 - 5 / 18)) < 1e-6   # large-x limit of P
    main()

# step 27 rev 14 arithmetic check: per-decade L^2, L coefficients of c0 - U_dl - F on b b~ -> W+W- u side, F candidate forward terms
import json, sys, numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__file__, "../../../..")))
from analysis.loop_r.forward_synth import coeffs
CF, MT, MW = 4/3, 172.5, 80.419
e = json.load(open(__import__("os").path.join(sys.path[0], "analysis/loop_r/data/forward_synth_all.json")))["v4_bbx_wpwm_nlo:u"]
for rs in ("1000", "10000", "100000"):
    r = e[rs]; v = np.array(r["v"]); s = float(rs) ** 2; u = v * s
    y = np.array(r["c0"]) - np.array(r["Urun.dl"])
    L = np.log(1 / v); Lm = np.log(s / (u + MT**2))
    lw = np.log1p(MW**2 / u); lwm = np.log1p(MW**2 / (u + MT**2))
    F = {"c0-Udl": 0 * L,
         "light (U_amp)": CF * (L**2 - 2*lw**2) * 0 + CF * L**2 - 3 * CF * L,   # top gate: massless L, no l_i
         "Lm: CF Lm^2 - 3CF Lm": CF * Lm**2 - 3 * CF * Lm,
         "Lm, W terms": CF * (Lm**2 - 2*lwm**2) - 3 * CF * (Lm - 2*lwm)}
    print(f"sqrt s {rs}: m_t^2/s = {MT**2/s:.1e}")
    for k, f in F.items():
        c = coeffs(v, y - f, full=True)
        print(f"  {k:24s}" + " ".join(f"k{j}:a{x[0]:+.2f}({x[1]:.2f}) b{x[2]:+.1f}" for j, x in c.items()))
    ym = y - F["Lm: CF Lm^2 - 3CF Lm"]
    print("   spread over v of c0-Udl-F(Lm):", round(float(np.ptp(ym)), 2), " of c0-Udl:", round(float(np.ptp(y)), 2))

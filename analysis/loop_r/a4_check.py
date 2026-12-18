"""loop_r step 27 design rev 5, A4 (massive finals): the rev-5 forward term on the placed points of every side with a
massive final (data/forward_synth_all.json), before it is built into loop_factor, so the judged decades and the
expected outcome are fixed before the test. Per side and sqrt s:
  - a(k), b(k) +- their fit errors (forward_synth.coeffs full) of c0 - U_dl and of c0 - U_rev5, U_rev5 = U_amp with its
    forward term a_side L^2 + b_side L replaced by a_side (L^2 - sum_i l_i^2) + b_side (L - sum_i l_i),
    l_i = ln(1 + M_i^2/|t|), M_i^2 = p_i^2 of the point's own momenta (a_side, b_side read off U_amp's forward part, which
    is exactly a L^2 + b L on a 2 -> 2 side);
  - the transition: the decades k where c0 - U_dl's a(k) differs from both its plateaus (above M^2: the median of
    a(2), a(3); below: a(k_max)) by more than 3 d (d = hypot of the two errors); judged k: k >= 2, and k < k_lo - 1 or
    k > k_hi + 1 with [k_lo, k_hi] the transition (one full decade of margin each way); a side whose a(k) never
    leaves its plateaus has no transition and every k >= 2 is judged.
    python analysis/loop_r/a4_check.py   -> data/a4_check.json, and the expected verdicts printed
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from analysis.loop_r.forward_synth import OUT_ALL, SQRTS, V, V_MASSIVE, coeffs, events  # noqa: E402
from loop_factor import _dot, loop_factor  # noqa: E402


def side(e, key, rs):
    m2, m3 = e["masses"]
    r = e[rs]
    sd = key.split(":")[1]
    p, v = events(float(rs), sd, m2, m3, V_MASSIVE if int(rs) == int(SQRTS[-1]) else V)
    assert np.allclose(v, r["v"])
    n = len(p)
    parts = {}
    cc = np.asarray(r["cc"]) if "cc" in r else None
    loop_factor(p.reshape(n, -1), np.broadcast_to(np.asarray(e["pdg"]), (n, 4)), soft_x0=0.7, forward="amplitude",
                cc=cc, cc_legs=r.get("cc_legs"), parts=parts)
    bc = lambda x: np.broadcast_to(np.asarray(x, np.float64), (n,))
    fwd = bc(parts.get("fwd", 0.0))
    Ua = sum(bc(x) for x in parts.values())
    s = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    t = v * s
    L = np.log(1 / v)
    a_side, b_side, c_side = np.polyfit(L, fwd, 2)
    assert np.abs(np.polyval([a_side, b_side, c_side], L) - fwd).max() < 1e-6 * max(1, abs(fwd).max()) and abs(c_side) < 1e-4 * max(1, abs(fwd).max()), (key, "forward part not a L^2 + b L")
    m2s = [float(np.median(_dot(p[:, i], p[:, i]))) for i in (2, 3)]
    l = [np.log(1 + M2 / t) for M2 in m2s if M2 > 1.0]
    new = a_side * (L ** 2 - sum(x ** 2 for x in l)) + b_side * (L - sum(l))
    c0, dl = np.array(r["c0"], float), np.array(r["Urun.dl"], float)
    return v, c0 - dl, c0 - (Ua - fwd + new), float(a_side), float(b_side)


def transition(cd):
    ks = sorted(cd)
    if len(ks) < 4:
        return None
    up = np.median([cd[k][0] for k in ks[1:3]])
    lo = cd[ks[-1]][0]
    out = [k for k in ks[1:] if all(abs(cd[k][0] - P) > 3 * np.hypot(cd[k][1], cd[ref][1])
                                    for P, ref in ((up, ks[1]), (lo, ks[-1])))]
    return (min(out), max(out)) if out else None


def main():
    d = json.load(open(OUT_ALL))
    res = {}
    for key, e in d.items():
        if "error" in e or "skip" in e or max(e["masses"]) < 1.0:
            continue
        for rs in [k for k in e if k.isdigit()]:
            v, ydl, y5, a_s, b_s = side(e, key, rs)
            cd, c5 = coeffs(v, ydl, full=True), coeffs(v, y5, full=True)
            tr = transition(cd)
            judged = [k for k in c5 if k >= 2 and (tr is None or k < tr[0] - 1 or k > tr[1] + 1)]
            row = {"a_side": a_s, "b_side": b_s, "transition": tr, "judged": judged,
                   "dl": {str(k): x for k, x in cd.items()}, "rev5": {str(k): x for k, x in c5.items()}}
            if a_s == 0 and b_s == 0:
                row["verdict"] = "untouched (a_side = 0), listed"
            else:
                fa = [k for k in judged if abs(c5[k][0]) > max(3 * c5[k][1], 0.05)]
                single = b_s != 0   # U carries the single log on this side
                fb = [k for k in judged if single and abs(c5[k][2]) > 3 * c5[k][3]]
                row.update(fail_a=fa, fail_b=fb, verdict="pass" if not fa and not fb else "fail")
            res[f"{key}@{rs}"] = row
    json.dump(res, open(os.path.join(HERE, "data", "a4_check.json"), "w"), indent=1)
    for k, r in res.items():
        f = lambda ks, i: " ".join(f"{j}:{r['rev5'][str(j)][i]:.2f}+-{r['rev5'][str(j)][i + 1]:.2f}" for j in ks)
        print(f"{k:34s} tr {r['transition']} judged {r['judged']} {r['verdict']}"
              + (f" | fail a {f(r['fail_a'], 0)} | fail b {f(r['fail_b'], 2)}" if r.get("verdict") == "fail" else ""))


if __name__ == "__main__":
    main()

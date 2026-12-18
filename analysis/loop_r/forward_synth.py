"""loop_r step 26 (design analysis/loop_r/design_step26.txt rev 3): c0's own asymptotic L^2 coefficient against U's on
the 2 -> 2 sides whose Born exchanges nothing, on synthetic points labelled by the truth's own evaluator.

Per side: 2 -> 2 events placed at |t_side|/s = 10^-1 ... 10^-6 (5 per decade, fixed azimuth; t side |(p0-p2)^2|,
u side |(p0-p3)^2|) at sqrt s = 1, 10, 100 TeV, the final masses the pool's own; labelled with
mg5_pipeline_final.lhe_label_virt (the catalog's evaluator at its settings), c0 = value/born, ok False listed and left
out. U on the same points: loop_factor forward='channel' with soft_x0 0.7 and with the soft term off, and U_dl alone,
the colour-correlated Borns by tools/colour_born (setup + colour_correlations), checked against the pool's sidecar on 5
pool events (max abs difference < 1e-9, else the side is not read). Per side and sqrt s: a(k), the L^2 coefficient of
a L^2 + b L + c over decades k, k+1 (k = 1..4), for c0, U_dl, U_ch, U_ch without soft; a_inf = a(4), d = |a(4) - a(3)|.
The control t side of b b~ -> gamma gamma is also compared with qqv_closed.py point by point.
    python3 analysis/loop_r/forward_synth.py collect   # CC CPU job -> data/forward_synth.json
    python3 analysis/loop_r/forward_synth.py summary   # per side: a_inf and d of c0, of each U, and of c0 - U
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "forward_synth.json")
SQRTS = (1e3, 1e4, 1e5)
V = 10.0 ** -np.arange(1, 6.0001, 0.2)          # |t_side|/s, 5 per decade
V_MASSIVE = 10.0 ** -np.arange(1, 10.0001, 0.2)  # a massive final at 100 TeV: |t| down to 1 GeV^2 << M_V^2 << s
SIDES = [  # the 16 no-exchange sides (forward_cat facts none_sides @b4ad6c969) and 3 controls
    "v4_bbx_bbx_nlo:u", "v4_bbx_ccx_qcdborn_nlo:u", "v4_bg_ab_nlo:u", "v4_bg_bz_nlo:t", "v4_db_bd_nlo:t",
    "v4_ddx_bbx_qcdborn_nlo:u", "v4_ddx_ccx_qcdborn_nlo:u", "v4_ddx_ddx_nlo:u", "v4_ddx_wpwm_nlo:t", "v4_dg_ad_nlo:u",
    "v4_dg_dz_nlo:t", "v4_dg_uwm_nlo:t", "v4_ds_ds_nlo:u", "v4_dsx_cxu_nlo:t", "v4_us_cd_nlo:t", "v4_uux_wpwm_nlo:u",
    "v4_bbx_bbx_nlo:t", "v4_bg_bg_nlo:t", "v4_bbx_aa_nlo:t"]


def events(sqrts, side, m2, m3, V=V):
    """(n, 4, 4) momenta, p0 = +z, p1 = -z, the final X (leg 2 on the t side, 3 on the u side) at |(p0 - p_X)^2| = v s
    for each v in V that the masses allow; returns (momenta, v kept)"""
    s, E = sqrts ** 2, sqrts / 2
    mX, mY = (m2, m3) if side == "t" else (m3, m2)
    EX = (s + mX ** 2 - mY ** 2) / (2 * sqrts)
    P = np.sqrt(max(EX ** 2 - mX ** 2, 0.0))
    c = (EX - (mX ** 2 + V * s) / (2 * E)) / P          # t = mX^2 - 2E(EX - P cos) = -v s
    keep = np.abs(c) <= 1
    c, v = c[keep], V[keep]
    sn = np.sqrt(1 - c ** 2)
    n = len(c)
    p = np.zeros((n, 4, 4))
    p[:, 0] = [E, 0, 0, E]
    p[:, 1] = [E, 0, 0, -E]
    X, Y = (2, 3) if side == "t" else (3, 2)
    p[:, X] = np.stack([np.full(n, EX), P * sn, np.zeros(n), P * c], 1)
    p[:, Y] = np.stack([np.full(n, sqrts - EX), -P * sn, np.zeros(n), -P * c], 1)
    return p, v


def coeffs(v, y):
    """{k: (a, its error from the fit's residuals)}: the L^2 coefficient of a L^2 + b L + c over |t|/s in
    [10^-(k+1), 10^-(k-1)], L = ln(1/v), for every k the points cover"""
    L = np.log(1 / v)
    out = {}
    for k in range(1, int(round(-np.log10(v.min())))):
        m = (v <= 10.0 ** -(k - 1) * 1.0001) & (v >= 10.0 ** -(k + 1) / 1.0001) & np.isfinite(y)
        if m.sum() >= 6:
            c, cov = np.polyfit(L[m], y[m], 2, cov="unscaled")
            res = y[m] - np.polyval(c, L[m])
            s2 = float(res @ res) / max(m.sum() - 3, 1)
            out[k] = (float(c[0]), float(np.sqrt(max(cov[0, 0] * s2, 0.0))))
    return out


def a_inf(v, y):
    """(a_inf, d): a of the most forward window, d = max(its shift from the window one decade wider, its fit error)"""
    a = coeffs(v, y)
    if len(a) < 2:
        return None
    k = max(a)
    return a[k][0], max(abs(a[k][0] - a[k - 1][0]), a[k][1]), {str(j): x[0] for j, x in a.items()}


def read_side(key):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import mg5_pipeline_final as mg
    import colour_born as CB
    from analysis.common.readers import find_pool
    from experiment import AmplitudeExperiment as E
    from loop_factor import loop_factor
    import datagen
    name, side = key.split(":")
    f = find_pool(name, None, role="test", data_dir=datagen.frozen_dir(), any_window=True)
    a = np.asarray(np.load(f, mmap_mode="r")[:200], np.float64)
    pdg = [int(x) for x in a[0, 16:20]]
    pp = a[:, :16].reshape(-1, 4, 4)
    m2 = lambda q: float(np.sqrt(max(np.median(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)), 0.0)))
    m_2, m_3 = m2(pp[:, 2]), m2(pp[:, 3])
    m_2, m_3 = (0.0 if x < 1e-3 else x for x in (m_2, m_3))
    legs, ccp = E._cc_born_of_pool(f, 5)
    prep = None
    out = {"pdg": pdg, "masses": [m_2, m_3]}
    if ccp is not None:   # the cc route on 5 pool events against the pool's sidecar
        prep = CB.setup(name)
        diff = max(float(np.abs(CB.colour_correlations(*prep[:3], pp[i])[0] - ccp[i]).max()) for i in range(5))
        out["cc_check_max"] = diff
        if not diff < 1e-9:
            out["skip"] = "cc check"
            return out
    for rs in SQRTS:
        p, v = events(rs, side, m_2, m_3, V_MASSIVE if (rs == SQRTS[-1] and max(m_2, m_3) > 0) else V)
        if len(v) < 10:
            continue
        val, ok, born, _ = mg.lhe_label_virt(name, p)
        c0 = np.where(ok, val / born, np.nan)
        cc = np.stack([CB.colour_correlations(*prep[:3], q)[0] for q in p]) if prep else None
        Us = {}
        bc = lambda x: np.broadcast_to(np.asarray(x, np.float64), (len(p),))
        # the U of the finished V/B - U runs (forward=True, soft on), the proposed forward='channel' with the soft term on
        # and off; each U's parts (dl, soft, fwd, ...) kept so the term that is off is named
        for tag, kw in (("Urun", dict(soft_x0=0.7, forward=True)), ("Uch", dict(soft_x0=0.7, forward="channel")),
                        ("Uch_nosoft", dict(forward="channel"))):
            parts = {}
            loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(p), 4)), cc=cc, cc_legs=legs, parts=parts, **kw)
            Us[tag] = sum(bc(x) for x in parts.values()) if parts else np.zeros(len(p))
            for k, x in parts.items():
                Us[f"{tag}.{k}"] = bc(x)
        r = {"v": v.tolist(), "c0": c0.tolist(), "n_bad": int((~ok).sum()), **{k: u.tolist() for k, u in Us.items()}}
        if name == "v4_bbx_aa_nlo":
            from analysis.loop_r import qqv_closed as Q
            proc, s, t, u, mu2 = Q.agt_invariants(p, pdg)
            r["closed"] = Q.c_coeffs(proc, s, t, u, mu2)[2].tolist()
        out[str(int(rs))] = r
    return out


def summary(d):
    out = {}
    for key, e in d.items():
        if "error" in e or "skip" in e:
            out[key] = {k: e[k] for k in ("error", "skip", "cc_check_max") if k in e}
            continue
        o = out[key] = {"cc_check_max": e.get("cc_check_max")}
        for rs in [k for k in e if k.isdigit()]:
            r = e[rs]
            v, c0 = np.array(r["v"]), np.array(r["c0"], float)
            row = {"n_bad": r["n_bad"]}
            Uk = [k for k in r if k.startswith("U")]
            for tag, y in [("c0", c0)] + [(k, np.array(r[k])) for k in Uk] + \
                          [("c0-" + k, c0 - np.array(r[k])) for k in ("Urun", "Uch", "Uch_nosoft")]:
                q = a_inf(v, y)
                if q:
                    row[tag] = {"a_inf": q[0], "d": q[1], "a": q[2]}
            # the outcome (design rev 4), per U: Delta = a_inf(c0 - U); (ii) |Delta| <= 3 d; (iv) Delta present with the
            # sign opposite to U's own a_inf (U over-subtracts); (i) otherwise (a term c0 has that U lacks)
            for U in ("Urun", "Uch", "Uch_nosoft"):
                D, Uo = row.get("c0-" + U), row.get(U)
                if D and Uo:
                    row["outcome_" + U] = ("ii" if abs(D["a_inf"]) <= 3 * D["d"] else
                                           "iv" if abs(Uo["a_inf"]) > 3 * Uo["d"] and np.sign(D["a_inf"]) != np.sign(Uo["a_inf"])
                                           else "i")
            if "closed" in r:
                res = c0 - np.array(r["closed"])
                row["closed_spread_rel"] = float(np.nanstd(res) / np.nanstd(c0))
            o[rs] = row
    return out


SITE = r'''
import json, traceback
from analysis.loop_r.forward_synth import SIDES, read_side
out = {}
for key in SIDES:
    try:
        out[key] = read_side(key)
    except Exception:
        out[key] = {"error": traceback.format_exc()[-1500:]}
print("FWDSYNTH " + json.dumps(out))
'''


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "collect":
        sys.path.insert(0, ROOT)
        from analysis.common.readers import site_python
        d = site_python(SITE, ["v1"], "FWDSYNTH", job=True, timeout=600, job_timeout=10800)
        json.dump(d, open(OUT, "w"), indent=1)
        print(json.dumps(summary(d)))
    elif cmd == "summary":
        print(json.dumps(summary(json.load(open(OUT)))))
    elif cmd == "selftest":
        # placed kinematics: |(p0 - p_X)^2|/s = v on each side, momentum conserved, masses on shell
        for side, (m2, m3) in (("t", (0, 0)), ("u", (91.19, 0)), ("t", (80.4, 80.4))):
            p, v = events(1e4, side, m2, m3)
            X = 2 if side == "t" else 3
            q = p[:, 0] - p[:, X]
            assert np.allclose(-(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)) / 1e8, v, rtol=1e-6)
            assert np.allclose(p[:, 0] + p[:, 1], p[:, 2] + p[:, 3])
            assert np.allclose(p[:, 2, 0] ** 2 - (p[:, 2, 1:] ** 2).sum(1), m2 ** 2, atol=1e-3)
        L = np.log(1 / V)
        q = a_inf(V, 0.4 * L ** 2 - 2 * L + 1)
        assert abs(q[0] - 0.4) < 1e-9 and q[1] < 1e-8, q
        print("SELFTEST DONE")
    else:
        sys.exit(__doc__)

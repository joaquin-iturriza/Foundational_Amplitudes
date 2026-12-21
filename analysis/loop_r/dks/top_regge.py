"""loop_r step 27 rev 15d (i) (design_step27.txt): the forward (Regge) expansion of b b~ -> W+W-'s top-exchange side,
Dc0 = c0(m_t = m2) - c0(m_t = m1) = DA(u) + DB(u) ln s at fixed u, |u| << s, derived, then checked on dks/top_pv.py.

Derivation (ours; the inputs are Bogdan-Grabovsky hep-ph/0701144 eq. (5), given/bogdan_grabovsky_hep-ph_0701144.txt):
 1. The one-loop massive-quark trajectory is a Dirac matrix, delta(q) ~ g^2 C_F (m - q/) int d^(D-2)r / ((m - r/)(q-r)^2)
    (q, r transverse). With Feynman parameters, int (m + r/) / ((m^2 + r^2)(q - r)^2) = m I0 + q/ I1,
    I_n = int_0^1 dx x^n [(1-x)(x|u| + m^2)]^(-1-eps), so delta = a + b q/ with a = m^2 I0 + |u| I1, b = m (I1 - I0).
 2. The Reggeon sits between (q/ + m)/(u - m^2) and the two b-W-t vertices: (q/ + m)(a + b q/) = (a + b m) q/ + (a m - b |u|).
    With massless b and left-handed W couplings, a gauge vertex keeps the top's chirality and a Goldstone (longitudinal
    W, Yukawa ~ m_t) vertex flips it. So TT and LL (both W's transverse, or both longitudinal) pick the q/ part and TL /
    LT pick the scalar part; the projections are omega_V = (m^2 + |u|) I1 and omega_S = (m^2 + |u|) I0. Their finite parts
    (the 1/eps pole is m-independent and cancels in Dc0):
      omega_V = ln(m^2 + |u|) - (m^2/|u|) ln(1 + |u|/m^2),      omega_S = 2 ln(m^2 + |u|) - ln m^2   (KLPV eq. (1.3)).
 3. Born weights per W-helicity class at leading power (r = m^2/M_W^2, x = |u|/m^2):  TT : LL : TL+LT = 1 : r^2/4 : r/x
    (checked against top_pv's tree: equal to 8 digits at every |u|). So f_S = (r/x)/(1 + r^2/4 + r/x), f_V = 1 - f_S.
 4. The ln s coefficient is -2 C_F times the trajectory (normalised by the massless cross term -2 C_F ln s ln|u| of C_F L^2):
      DB(u) = -2 C_F D[f_V omega_V + f_S omega_S],     D = (value at m2) - (value at m1).
 5. DA in the light regime |u| >> m^2: TT decouples (D A_TT -> 0); LL is a Yukawa process whose coupling runs from
    m_t to |u|: A_LL - A_TT -> -6 C_F ln(|u|/m^2) + kappa (kappa = 2 C_F read from top_pv, not derived), so
      DA -> D[f_LL (-6 C_F ln(|u|/m^2) + kappa)],  f_LL -> r^2/(4 + r^2),
    and the single log's m_t dependence at fixed s, c = (dDc0/dL)/ln(m2^2/m1^2) -> 6 C_F D[r^2/(4 + r^2)] / ln(m2^2/m1^2).
Not in the closed form: DA at |u| <~ m^2 (the b-W-t impact factors), and the build's tree top width (MadGraph's
Breit-Wigner in a spacelike propagator), which breaks the universality of the poles at O((Gamma/m)^2 |u|/(|u| + m^2))
and so puts extra ln s and ln^2 s terms into c0 at mu^2 = s (MadLoop's convention).
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py selftest
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py check      # closed form vs top_pv -> data/top_regge_check.txt
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py scanpred   # rev 16: top_pv on the m_t 100/500 scan's points
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py deep       # rev 14e's deep windows on top_pv's c0
"""
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CF, MW2 = 4 / 3, 80.419 ** 2
CLS = {"TT": ((0, 0), (0, 1), (1, 0), (1, 1)), "LL": ((2, 2),), "S": ((0, 2), (1, 2), (2, 0), (2, 1))}


# ---------------------------------------------------------------- the closed form
def omega_v(u, m2):
    return math.log(m2 + u) - (m2 / u) * math.log1p(u / m2)


def omega_s(u, m2):
    return 2 * math.log(m2 + u) - math.log(m2)


def weights(u, m2):
    """leading-power Born fractions (TT, LL, S = TL + LT), r = m^2/M_W^2, x = |u|/m^2"""
    r, x = m2 / MW2, u / m2
    w = np.array([1.0, r * r / 4, r / x])
    return w / w.sum()


def B_of(u, m2):
    """-2 C_F (f_V omega_V + f_S omega_S): the m-dependent part of the ln s coefficient at one mass"""
    f = weights(u, m2)
    return -2 * CF * ((f[0] + f[1]) * omega_v(u, m2) + f[2] * omega_s(u, m2))


def DB(u, m1, m2):
    """|u| in GeV^2, m1, m2 top masses in GeV"""
    return B_of(u, m2 ** 2) - B_of(u, m1 ** 2)


def DA_light(u, m1, m2, kappa=2 * CF):
    g = lambda m: weights(u, m * m)[1] * (-6 * CF * math.log(u / (m * m)) + kappa)
    return g(m2) - g(m1)


def c_inf(m1, m2):
    f = lambda m: (m ** 2 / MW2) ** 2 / (4 + (m ** 2 / MW2) ** 2)
    return 6 * CF * (f(m2) - f(m1)) / math.log(m2 ** 2 / m1 ** 2)


# ---------------------------------------------------------------- top_pv per W-helicity class
def _tp():
    sys.path.insert(0, HERE)
    import top_pv
    return top_pv


def classes(mt, rs, v, width=None, mu2=1.0):
    """{class: (|M0|^2, 2 Re(M1 M0*) eps^0 in HV, in c0 units x |M0|^2)} from top_pv's amplitudes; the HV rational term
    C_F (-2 R_s - 3 R_t) = C_F (R_s - 3) is taken per class"""
    T = _tp()
    import mpmath as mp
    pt = T.Point(rs, v, mt, width_tree=T.width(mt) if width is None else width, mu2=mu2)
    p1s, p2s = T.slash(pt.p1), T.slash(pt.p2)
    per = {}
    for i, e1 in enumerate(T.polvecs(pt.k1)):
        for j, e2 in enumerate(T.polvecs(pt.k2)):
            M0, M1, pc = pt.amplitudes(e1, e2, parts=True)
            B = T.bar(M0)
            tr = lambda X: np.trace(X.dot(p1s).dot(B).dot(p2s))
            den = mp.re(tr(M0))
            per[(i, j)] = (float(den), float(mp.re(2 * tr(M1[2])) * 8 * mp.pi ** 2 + T.CF * (mp.re(tr(pc["Xs"])) - 3 * den)))
    out = {c: tuple(sum(per[k][n] for k in ks) for n in (0, 1)) for c, ks in CLS.items()}
    out["all"] = tuple(sum(x[n] for x in per.values()) for n in (0, 1))
    return out


def _cj(a):
    return classes(*a)


def read_AB(us, mts, width, sq=(1e8, 1e9), workers=None):
    """{(class, m_t, |u|): (A, B)}: c_class = A + B ln(s/GeV^2) at mu^2 = 1 from two energies"""
    tasks = [(mt, rs, u / rs ** 2, width) for u in us for mt in mts for rs in sq]
    _tp().width(mts[0])
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        res = dict(zip(tasks, ex.map(_cj, tasks, chunksize=1)))
    L = [math.log(rs ** 2) for rs in sq]
    out = {}
    for u in us:
        for mt in mts:
            for c in ("TT", "LL", "S", "all"):
                y = [res[(mt, rs, u / rs ** 2, width)][c][1] / res[(mt, rs, u / rs ** 2, width)][c][0] for rs in sq]
                b = (y[1] - y[0]) / (L[1] - L[0])
                out[(c, mt, u)] = (y[0] - b * L[0], b)
    return out


def check(m1=172.5, m2=300.0):
    """the closed form against top_pv: per class at zero width; the total at the build widths (top_pv_forward.json, mu^2 =
    1); the light-regime DA; the zero-width c_loc at 1000 TeV against c_inf"""
    lines = []
    fw = json.load(open(os.path.join(DATA, "top_pv_forward.json")))
    xs = [r["u"] / m1 ** 2 for r in fw]
    us = [r["u"] for r in fw]
    z = read_AB(us, (m1, m2), 0.0)
    lines.append(f"DB(u), m_t {m1:g} -> {m2:g}, |u|/m1^2 : closed form | top_pv zero width: TT LL S all (residual all) | "
                 "build width (top_pv_forward.json, mu^2 = 1): DB (residual)")
    worst0 = 0.0
    for x, u, r in zip(xs, us, fw):
        p = DB(u, m1, m2)
        f = lambda c: z[(c, m2, u)][1] - z[(c, m1, u)][1]
        pv = {c: -2 * CF * ((omega_v if c in ("TT", "LL") else omega_s)(u, m2 ** 2)
                            - (omega_v if c in ("TT", "LL") else omega_s)(u, m1 ** 2)) for c in ("TT", "LL", "S")}
        worst0 = max(worst0, abs(f("all") - p), *(abs(f(c) - pv[c]) for c in pv))
        lines.append(f"  {x:9.3e}: {p:+.5f} | {f('TT'):+.5f} {f('LL'):+.5f} {f('S'):+.5f} {f('all'):+.5f} "
                     f"({f('all') - p:+.1e}) | {r['DB']:+.5f} ({r['DB'] - p:+.4f})")
    lines.append(f"  max |closed form - top_pv zero width| over classes and rows: {worst0:.1e}")
    # light regime: DA against its asymptote (zero width)
    ul = [x * m1 ** 2 for x in (1e2, 1e3, 1e4, 1e5)]
    zl = read_AB(ul, (m1, m2), 0.0, sq=(1e9, 3e9))
    lines.append("light regime, zero width, |u|/m1^2 : DA top_pv / D[f_LL(-6 C_F ln(|u|/m^2) + 2 C_F)] ; "
                 "A_LL - A_TT + 6 C_F ln(|u|/m1^2) at m1 (-> kappa)")
    for u in ul:
        da = zl[("all", m2, u)][0] - zl[("all", m1, u)][0]
        kap = zl[("LL", m1, u)][0] - zl[("TT", m1, u)][0] + 6 * CF * math.log(u / m1 ** 2)
        lines.append(f"  {u / m1 ** 2:7.0e}: {da:+.4f} / {DA_light(u, m1, m2):+.4f} ; kappa {kap:.4f}")
    # c_loc at 1000 TeV, zero width, top_pv's (mu^2 = s) c0 on the stored points
    T = _tp()
    sys.path.insert(0, HERE)
    import top_dmt as D
    P = json.load(open(os.path.join(DATA, "top_pv.json")))
    v = np.array(P["172.5:1000000"]["v"])
    vv = v[(v <= 5e-3) & (v >= 5e-5)]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        r = list(ex.map(_comp, [(mt, 1e6, float(x), 0.0) for mt in (m1, m2) for x in vv]))
    dc = np.array(r[len(vv):]) - np.array(r[:len(vv)])
    vm, um, c = D.local_slopes(vv, dc, 1e12, m1, m2)
    lines.append(f"c_loc at 1000 TeV, zero width, v : c (c_inf = 6 C_F D[r^2/(4+r^2)]/ln(m2^2/m1^2) = {c_inf(m1, m2):.4f}):")
    lines.append("  " + " ".join(f"{a:.1e}:{b:+.3f}" for a, b in zip(vm, c)))
    return "\n".join(lines)


def _comp(a):
    return _tp().compute(*a)[0]


# ---------------------------------------------------------------- rev 16: top_pv's prediction on the scan's points
SCAN_MT, SCAN_SQ = (100.0, 172.5, 500.0), (1e6, 3e6)


def scan_points():
    for d in (ROOT, os.path.join(ROOT, "tools")):
        sys.path.insert(0, d)
    from analysis.loop_r.forward_synth import events
    from analysis.loop_r.top_heldout import V, MW
    return {rs: events(rs, "u", MW, MW, V) for rs in SCAN_SQ}


def scanpred(out=os.path.join(DATA, "top_scan_pred.json")):
    """top_pv's c0 (HV, mu^2 = s, build widths) on top_heldout.collect --mt 100,500 --sqrts 1e6,3e6's momenta, laid
    out as top_heldout.json (c0, Urun.dl) so dks/top_chk.py and dks/top_dmt.py read it unchanged"""
    pts = scan_points()   # puts the repo root and tools/ on the path
    from loop_factor import loop_factor
    from analysis.loop_r.forward_synth import US_STEP26
    from analysis.loop_r.top_heldout import name, OLD_NLO
    T = _tp()
    [T.width(mt) for mt in SCAN_MT]
    tasks = [(mt, rs, float(x)) for mt in SCAN_MT for rs in SCAN_SQ for x in pts[rs][1]]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = dict(zip(tasks, ex.map(_comp, tasks, chunksize=1)))
    rec = {}
    for mt in SCAN_MT:
        key = OLD_NLO + ":u" if mt == 172.5 else name(mt) + "_nlo:u"
        e = rec[key] = {"m_t": mt, "width": T.width(mt), "source": "dks/top_pv.compute"}
        for rs in SCAN_SQ:
            p, v = pts[rs]
            r = {"v": v.tolist(), "c0": [res[(mt, rs, float(x))] for x in v]}
            for tag, kw in US_STEP26[:1]:
                parts = {}
                loop_factor(p, np.broadcast_to(np.asarray([5, -5, 24, -24]), (len(p), 4)), parts=parts, **kw)
                r[f"{tag}.dl"] = np.broadcast_to(np.asarray(parts["dl"], float), (len(p),)).tolist()
            e[str(int(rs))] = r
    json.dump(rec, open(out, "w"), indent=1)
    return rec


def scan_read(path=os.path.join(DATA, "top_scan_pred.json")):
    """per build and window: fwd_top's a (rev 14e's reader, dks/top_chk.main); per pair 100 -> 172.5, 172.5 -> 500:
    DB(u) from 1000 -> 3000 TeV (top_dmt.s_slope) beside the zero-width closed form, and c_loc's plateau"""
    import contextlib
    for p in (HERE, ROOT, os.path.join(ROOT, "tools")):
        sys.path.insert(0, p)
    import top_dmt as D
    from analysis.loop_r.dks.top_chk import main as chk
    d = json.load(open(path))
    lines = []
    keys = {e["m_t"]: k for k, e in d.items()}
    for mt in SCAN_MT:
        with contextlib.redirect_stdout(io.StringIO()):
            o = chk(path, keys[mt], mt)
        cells = [f"{rs[:-3]}TeV k{k} {w['regime'][:5]} a{w['fwd_top'][0]:+.3f}({w['fwd_top'][1]:.3f})"
                 for rs, ws in o.items() for k, w in ws.items() if w["regime"] != "wide"]
        lines.append(f"m_t {mt:g}: fwd_top a per window (top_pv): " + "; ".join(cells))
    for m1, m2 in ((100.0, 172.5), (172.5, 500.0)):
        A, B = d[keys[m1]], d[keys[m2]]
        r = D.s_slope(A, B, "1000000", "3000000")
        lines.append(f"pair {m1:g} -> {m2:g}: DB(u) 1000 -> 3000 TeV, |u|/m1^2 : top_pv / closed form (zero width, mu^2 = 1)")
        lines.append("  " + " ".join(f"{u / m1 ** 2:.1e}:{b:+.3f}/{DB(u, m1, m2):+.3f}" for u, b, *_ in r))
        for rs in ("1000000", "3000000"):
            v = np.array(A[rs]["v"])
            dc = np.array(B[rs]["c0"]) - np.array(A[rs]["c0"])
            vm, um, c = D.local_slopes(v, dc, float(rs) ** 2, m1, m2)
            p = D.plateau(vm, um, c, m2)
            sel = (vm <= 1.2e-2) & (um >= 3 * m2 ** 2)
            lines.append(f"  c_loc {rs[:-3]} TeV v:c " + " ".join(f"{a:.0e}:{x:+.3f}" for a, x in zip(vm[sel], c[sel]))
                         + f"; plateau (v <= 1e-3, |u| >= 1e3 m2^2) {'none' if p is None else '%.3f (%.3f..%.3f, %d)' % p}"
                         f"; c_inf {c_inf(m1, m2):.3f}")
    return "\n".join(lines)


def deep_pv():
    """rev 15d (ii): rev 14e's deep-window rule (fwd_top |a| <= max(3 d, 0.05), no verdict at 3 d >= 7/12) read by
    dks/top_chk.main on top_heldout.json as stored (MadLoop) and with c0 replaced by top_pv's c0 on the same points"""
    import contextlib
    import tempfile
    for d in (ROOT, os.path.join(ROOT, "tools")):
        sys.path.insert(0, d)
    from analysis.loop_r.dks.top_chk import main as chk
    from analysis.loop_r.top_heldout import NOV, FLOOR
    src = os.path.join(DATA, "top_heldout.json")
    H, P = json.load(open(src)), json.load(open(os.path.join(DATA, "top_pv.json")))
    keys = (("v4_bbx_wpwm_nlo:u", 172.5, "172.5"), ("v4_bbx_wpwm_mt300_nlo:u", 300.0, "300"))
    for key, _, tag in keys:
        for rs in (k for k in H[key] if k.isdigit()):
            p = P[f"{tag}:{rs}"]
            assert np.allclose(p["v"], H[key][rs]["v"], rtol=1e-12)
            H[key][rs]["c0"] = p["c0_pv"]
    lines = []
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(H, f)
    try:
        for nm, path in (("MadLoop", src), ("top_pv", f.name)):
            for key, mt, _ in keys:
                with contextlib.redirect_stdout(io.StringIO()):
                    o = chk(path, key, mt)
                for rs, ws in o.items():
                    for k, w in ws.items():
                        if w["regime"] == "deep":
                            a, d = w["fwd_top"][:2]
                            v = "no verdict" if 3 * d >= NOV else ("ok" if abs(a) <= max(3 * d, FLOOR) else "FAIL")
                            lines.append(f"{nm:7s} m_t {mt:5g} {int(rs) // 1000:4d} TeV k{k}: a {a:+.4f} d {d:.4f} {v}")
    finally:
        os.unlink(f.name)
    return "\n".join(lines)


# ---------------------------------------------------------------- checks
def selftest():
    from scipy.integrate import quad
    # 1. the two projections' eps-expansions: (m^2+|u|) int x^n [(1-x)(x|u|+m^2)]^(-1-eps) = -1/eps + omega + O(eps)
    #    (mu = 1 GeV), by Richardson at eps = 1e-5, 2e-5, at |u| << m^2, ~ m^2, >> m^2
    m2 = 172.5 ** 2
    for u in (1e-3 * m2, m2, 1e3 * m2):
        for n, om in ((1, omega_v), (0, omega_s)):
            def I(e):
                g = lambda x: (m2 + u) * x ** n * (x * u + m2) ** (-1 - e)
                return -g(1) / e + quad(lambda x: (g(x) - g(1)) * (1 - x) ** (-1 - e), 0, 1, limit=200)[0]
            fin = 2 * (I(1e-5) + 1e5) - (I(2e-5) + 5e4)
            assert abs(fin - om(u, m2)) < 1e-4 * max(1, abs(om(u, m2))), (u, n, fin, om(u, m2))
    # 2. the projection algebra: (q/ + m)(a + b q/) with q/^2 = -|u| has q/ part a + b m = (m^2 + |u|) I1 and scalar
    #    part a m - b |u| = m (m^2 + |u|) I0, for numbers I0, I1
    m, uu, I0, I1 = 1.7, 0.9, 0.31, 0.47
    a, b = m * m * I0 + uu * I1, m * (I1 - I0)
    assert abs(a + b * m - (m * m + uu) * I1) < 1e-12 and abs(a * m - b * uu - m * (m * m + uu) * I0) < 1e-12
    # 3. the Born weights against top_pv's tree (sqrt s 1e9 GeV, two |u|, two masses)
    T = _tp()
    import mpmath as mp
    for mt in (172.5, 500.0):
        for x in (1e-2, 30.0):
            pt = T.Point(1e9, x * mt ** 2 / 1e18, mt)
            p1s, p2s = T.slash(pt.p1), T.slash(pt.p2)
            W = {}
            for i, e1 in enumerate(T.polvecs(pt.k1)):
                for j, e2 in enumerate(T.polvecs(pt.k2)):
                    M0 = pt.tree(e1, e2)[0]
                    W[(i, j)] = float(mp.re(np.trace(M0.dot(p1s).dot(T.bar(M0)).dot(p2s))))
            tot = sum(W.values())
            got = np.array([sum(W[k] for k in CLS[c]) / tot for c in ("TT", "LL", "S")])
            assert np.allclose(got, weights(x * mt ** 2, mt ** 2), rtol=1e-6), (mt, x, got)
    # 4. limits: deep DB -> -2 C_F ln(m2^2/m1^2); DB -> 0 and DA_light's L-slope -> c_inf at |u| >> m^2
    assert abs(DB(1e-6, 172.5, 300.0) + 2 * CF * math.log(300 ** 2 / 172.5 ** 2)) < 1e-5
    assert abs(DB(1e14, 172.5, 300.0)) < 1e-6
    ua, ub = 1e14, 1e15
    sl = -(DA_light(ub, 172.5, 300.0) - DA_light(ua, 172.5, 300.0)) / math.log(ub / ua) / math.log(300 ** 2 / 172.5 ** 2)
    assert abs(sl - c_inf(172.5, 300.0)) < 1e-6, sl
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "check":
        txt = check()
        open(os.path.join(DATA, "top_regge_check.txt"), "w").write(txt + "\n")
        print(txt)
    elif cmd == "scanpred":
        scanpred()
        txt = scan_read()
        open(os.path.join(DATA, "top_scan_pred_read.txt"), "w").write(txt + "\n")
        print(txt)
    elif cmd == "scanread":
        print(scan_read())
    elif cmd == "deep":
        txt = deep_pv()
        open(os.path.join(DATA, "top_regge_deep.txt"), "w").write(txt + "\n")
        print(txt)

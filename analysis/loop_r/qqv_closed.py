"""The published one-loop finite parts of massless q q~ -> gamma gamma and q q~ -> g gamma (and their crossings, q g -> q
gamma) on our momenta (plan loop_r step 21's next step for a failing class: the quark class fails on these 6 sides,
a(0.01) = 1.31-1.37 against C_F = 4/3 with sigma <= 0.003). Truth against the closed form, event by event, then the
same nested-window fit a L^2 + b L + c on the closed form at the same events: if the closed form reproduces the truth and
its own a(w) is the truth's, the 2-3% offset is the window's subleading terms, not the data.

Source: Anastasiou, Glover, Tejeda-Yeomans, hep-ph/0201274 (Nucl. Phys. B629 (2002) 255): <M0|M1> of Eqs. (49)-(50)
with f1, f2 of Eqs. (52)-(53), the masters Bub (Eq. 117) and Box6 (Eqs. 115-116), the Born T of Eq. (37), the UV
counterterm -beta0/(2 eps) <M0|M0> of Eq. (49), I^(1) of Eqs. (46)-(47) (pole check only). All momenta incoming,
p1 = q, p2 = q~, p3 = g (or the first photon), p4 = photon; s = (p1+p2)^2, t = (p2+p3)^2, u = (p1+p3)^2. The
expansion in eps is done numerically per event on truncated Laurent series (no symbolic algebra), every invariant
continued with +i0, so any crossing is the same code. c0 as our pools store it (docs/results.tex eq:loop_laurent): the
eps^0 coefficient of 2 Re <M0|M1> / <M0|M0> in units of alpha_s/2pi with (4pi)^eps/Gamma(1-eps) taken out, poles
dropped, mu^2 = s_hat of the incoming pair; AGT's S_eps = (4pi)^eps e^{-eps gamma}, so the series is multiplied by
e^{-eps gamma} Gamma(1-eps) = 1 + (pi^2/12) eps^2. Two Born conventions are kept: the D-dimensional Born (CDR) and the
4-dimensional one; the read says which reproduces the truth (up to a constant, the scheme's).
    python3 analysis/loop_r/qqv_closed.py selftest   # poles = I^(1) Born (also on the crossed q g channel), c2, t <-> u, forward C_F(L^2 - 3L), crossed U_dl
    python3 analysis/loop_r/qqv_closed.py collect    # CC CPU job on the pools (site_python) -> data/qqv_closed.json
    python3 analysis/loop_r/qqv_closed.py facts      # the numbers the write-up quotes (one JSON line)
    python3 analysis/loop_r/qqv_closed.py plot       # figs/qqv_closed.{png,pdf}: a(w) of the closed form to w = 1e-6
                                                     # against the truth's on the pools' events
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "qqv_closed.json")
K = 7          # Laurent orders eps^-3 .. eps^3
O = 3          # index of eps^0
NC, CF, CA, NF = 3.0, 4.0 / 3.0, 3.0, 5
B0 = (11 * CA - 2 * NF) / 6.0
POOLS = ("v4_bbx_aa_nlo", "v4_ddx_aa_nlo", "v4_bbx_ag_nlo", "v4_ddx_ag_nlo", "v4_bg_ab_nlo", "v4_dg_ad_nlo")


def S(*c, lo=0):
    """a series with coefficients c starting at eps^lo, broadcast over events"""
    out = [0j] * K
    for i, v in enumerate(c):
        out[O + lo + i] = v
    return np.array([np.asarray(v, complex) for v in np.broadcast_arrays(*out)])


def mul(a, b):
    out = np.zeros((K,) + np.broadcast_shapes(a.shape[1:], b.shape[1:]), complex)
    for i in range(K):
        for j in range(K):
            k = i + j - O
            if 0 <= k < K:
                out[k] = out[k] + a[i] * b[j]
    return out


def M(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = mul(out, x)
    return out


EPS = S(1.0, lo=1)
ONE = S(1.0)


def expo(L):
    """exp(eps L) to eps^3"""
    return S(1.0, L, L ** 2 / 2, L ** 3 / 6)


def logm(q, mu2):
    """ln(-q/mu^2 - i0): real for q < 0, ln(q/mu^2) - i pi for q > 0"""
    return np.log(np.abs(q) / mu2) - 1j * np.pi * (q > 0)


def bub(q, mu2):
    """Eq. 117: e^{eps gamma} G(1+eps) G(1-eps)^2 / (G(2-2eps) eps) (-mu^2/q)^eps; the Gamma ratio
    e^{eps gamma} G(1+eps) G(1-eps)^2 / G(1-2eps) = 1 - (pi^2/12) eps^2 - (zeta3/3)... : only its eps^2 term reaches eps^0
    through the 1/eps^2 of the coefficient times Bub's own 1/eps (an eps^3 term would reach eps^1)"""
    g = S(1.0, 0.0, -np.pi ** 2 / 12)
    inv12 = S(1.0, 2.0, 4.0, 8.0)                      # 1/(1-2eps)
    return M(g, inv12, S(1.0, lo=-1), expo(-logm(q, mu2)))


def box6(a, b, mu2):
    """Eqs. 115-116 at eps^0 (no box coefficient has a pole): [(ln(-a) - ln(-b))^2 + pi^2] / (2c), c = -a-b; eps^0 of
    Box6(s,t) is (X^2 + 2 i pi X)/(2u), of Box6(t,u) ((X-Y)^2 + pi^2)/(2s) (selftest checks both)"""
    c = -a - b
    return S(((logm(a, mu2) - logm(b, mu2)) ** 2 + np.pi ** 2) / (2 * c))


def f1(s, t, u, mu2):
    e = EPS
    p = lambda *c: S(*c)                              # a polynomial in eps
    A = M(p(1.0, -2.0), p(s ** 2 + t ** 2, -(s ** 2 + t ** 2 + u ** 2), t ** 2 + s ** 2 - s * t, -s * t), S(-8.0 / t),
          box6(s, t, mu2))
    B = M(p(1.0, -2.0), p(t ** 2 + u ** 2, -2 * s ** 2, s ** 2), S(4.0 / (u * t), lo=-1), bub(s, mu2))
    C = M(p(1.0, -1.0), p(3 * s + t, 5 * t + 2 * u, -3 * s), S(-4.0 / t), bub(t, mu2))
    del e
    return A + B + C


def f2(s, t, u, mu2):
    p = lambda *c: S(*c)
    A = M(p(1.0, -2.0), p(t ** 2 + u ** 2, u * t - 2 * t ** 2 - 2 * u ** 2, s ** 2 + t * u), S(4.0 * s / (u * t)),
          box6(t, u, mu2))
    B = M(p(1.0, -2.0, 1.0), p(2 * (t ** 2 + u ** 2), -(t - s) ** 2, -u * s), S(-4.0 / (t * u), lo=-1), bub(t, mu2))
    return A + B


def born(s, t, u):
    """Eq. 37: T = 8 (1-eps) (u/t + t/u - eps s^2/(t u))"""
    return M(S(1.0, -1.0), S(8 * (u / t + t / u), -8 * s ** 2 / (t * u)))


def m01(proc, s, t, u, mu2):
    """<M0|M1> over N (Eqs. 49-50); the Born <M0|M0> over N. The masters as transcribed (Bub, Box6) carry the opposite
    overall sign to AGT's integral measure: with f1, f2 negated, and the UV counterterm as printed, the poles of
    <M0|M1> are I^(1) <M0|M0> at eps^-2 and eps^-1 on both processes (selftest); with the masters as printed they are
    -I^(1) <M0|M0> on q q~ -> gamma gamma and match on neither order of the counterterm sign on q q~ -> g gamma"""
    if proc == "aa":
        return -CF * (f1(s, t, u, mu2) + f1(s, u, t, mu2)), born(s, t, u)
    g = lambda tt, uu: CF * f1(s, tt, uu, mu2) - CA / 2 * (f1(s, tt, uu, mu2) + f2(s, tt, uu, mu2))
    LO = CF * born(s, t, u)
    return -CF * (g(t, u) + g(u, t)) - M(S(B0 / 2, lo=-1), LO), LO


def inv(a):
    """1/a for a series with a nonzero eps^0 term and none below"""
    a0 = a[O]
    r = a / a0
    one = ONE.reshape((K,) + (1,) * (a.ndim - 1)) * np.ones_like(a0)
    x = one - r          # r = 1 - x, x = O(eps)
    out, xp = one.copy(), one.copy()
    for _ in range(K - O):
        xp = mul(xp, x)
        out = out + xp
    return out / a0


def c_coeffs(proc, s, t, u, mu2, born4=False):
    """(c2, c1, c0) of 2 Re<M0|M1>/<M0|M0> in units alpha_s/2pi, (4pi)^eps/Gamma(1-eps) out (BLHA), CDR Born or 4D"""
    N1, LO = m01(proc, s, t, u, mu2)
    den = S(LO[O]) if born4 else LO
    r = M(S(1.0, 0.0, np.pi ** 2 / 12), N1, inv(den))
    return tuple(2 * r[O + k].real for k in (-2, -1, 0))


def i1(proc, s, t, u, mu2):
    """Eqs. 46-47 (pole check); e^{eps gamma}/Gamma(1-eps) = 1 - (pi^2/12) eps^2"""
    g = S(1.0, 0.0, -np.pi ** 2 / 12)
    if proc == "aa":
        return M(S(-CF), g, S(1.0, 1.5, lo=-2), expo(-logm(s, mu2)))
    q = M(S(-NC), S(1.0, 0.75 + B0 / (2 * NC), lo=-2), expo(-logm(t, mu2)) + expo(-logm(u, mu2)))
    return M(S(0.5), g, q + M(S(1 / NC), S(1.0, 1.5, lo=-2), expo(-logm(s, mu2))))


def agt_invariants(p, pdg):
    """(s, t, u) of AGT's all-incoming slots from our 2 -> 2 event (p: n x 4 x 4, legs 0, 1 incoming, 2, 3 outgoing):
    p1 the quark (an incoming quark or an outgoing antiquark), p2 the antiquark, p3 the gluon (or the first photon),
    p4 the photon; mu^2 = (p_0 + p_1)^2, the incoming pair's s_hat"""
    k = np.array(p, float)
    k[:, 2:] *= -1
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    quark = [i for i in range(4) if 1 <= abs(pdg[i]) <= 6]
    assert len(quark) == 2, pdg
    # a quark is a particle entering (incoming quark) or leaving as its antiparticle
    q1 = next(i for i in quark if (pdg[i] > 0) == (i < 2))
    q2 = next(i for i in quark if i != q1)
    rest = [i for i in range(4) if i not in quark]
    g3 = next((i for i in rest if pdg[i] == 21), rest[0])
    q, qb, g = k[:, q1], k[:, q2], k[:, g3]
    s, t, u = dot(q + qb, q + qb), dot(qb + g, qb + g), dot(q + g, q + g)
    mu2 = dot(k[:, 0] + k[:, 1], k[:, 0] + k[:, 1])
    proc = "ag" if 21 in pdg else "aa"
    return proc, s, t, u, mu2


def selftest():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.01, 0.99, 50)
    s, t, u = np.ones_like(x), -x, -(1 - x)
    X, Y = np.log(x), np.log(1 - x)
    # the masters at eps^0 as AGT print them (Eqs. 115-116)
    assert np.allclose(box6(s, t, 1.0)[O], (X ** 2 + 2j * np.pi * X) / (2 * u))
    assert np.allclose(box6(t, u, 1.0)[O], ((X - Y) ** 2 + np.pi ** 2) / (2 * s))
    for proc in ("aa", "ag"):
        N1, LO = m01(proc, s, t, u, 1.0)
        I = i1(proc, s, t, u, 1.0)
        res = N1 - mul(I, LO)
        assert np.abs(res[O - 2]).max() < 1e-9 and np.abs(res[O - 1]).max() < 1e-9, (proc, "poles")
        # c2 = -sum_i C_i over the massless coloured legs (docs/results.tex: checked on every event of the pools)
        assert np.allclose(c_coeffs(proc, s, t, u, 1.0)[0], -(2 * CF + (CA if proc == "ag" else 0)))
        # t <-> u symmetry of c0
        assert np.allclose(c_coeffs(proc, s, t, u, 1.0)[2], c_coeffs(proc, s, u, t, 1.0)[2])
    # our event layout: q(p0) q~(p1) -> gamma(p2) g(p3) at sqrt s = 100, and its crossing b(p0) g(p1) -> gamma(p2) b(p3)
    E, c, sn = 50.0, 0.3, np.sqrt(1 - 0.09)
    p = np.array([[[E, 0, 0, E], [E, 0, 0, -E], [E, E * sn, 0, E * c], [E, -E * sn, 0, -E * c]]])
    proc, s1, t1, u1, mu2 = agt_invariants(p, [1, -1, 22, 21])
    assert proc == "ag" and np.isclose(s1[0], mu2[0]) and np.isclose(s1[0] + t1[0] + u1[0], 0, atol=1e-9)
    pc = p[:, [0, 3, 2, 1]]                     # b(p0) g(p1) -> gamma(p2) b(p3): the quark line crosses into the t channel
    proc, s2, t2, u2, mu2 = agt_invariants(pc, [5, 21, 22, 5])
    assert s2[0] < 0 and u2[0] > 0 and np.isclose(u2[0], mu2[0]), (s2, t2, u2)
    assert np.isfinite(c_coeffs(proc, s2, t2, u2, mu2)[2]).all()
    # the crossing: on q g -> gamma q (AGT s < 0, every invariant at +i0) the poles are still I^(1) Born
    xc = np.logspace(-7, -1, 20)
    N1, LO = m01("ag", -xc, -(1 - xc), np.ones_like(xc), 1.0)
    res = N1 - mul(i1("ag", -xc, -(1 - xc), np.ones_like(xc), 1.0), LO)
    assert np.abs(res[O - 2]).max() < 1e-9 * np.abs(LO[O]).max() and np.abs(res[O - 1]).max() < 1e-9 * np.abs(LO[O]).max()
    # the forward limit of q q~ -> gamma gamma: c0 -> C_F (L^2 - 3L) + const, |t|/s from 1e-7 to 1e-5
    xf = np.logspace(-7, -5, 50)
    af, bf, _ = np.polyfit(np.log(1 / xf), c_coeffs("aa", np.ones_like(xf), -xf, -(1 - xf), 1.0)[2], 2)
    assert abs(af - CF) < 1e-3 and abs(bf + 3 * CF) < 2e-2, (af, bf)
    # synth_cross's U_dl is loop_factor's on the same points: c0 - U_dl -> -1/6 on q g -> gamma q's u side
    assert abs(synth_cross(1e-6) + 1 / 6) < 1e-2, synth_cross(1e-6)
    # synth_a's U_dl on g gamma is loop_factor's on the same massless points
    import importlib
    sys.path.insert(0, ROOT)
    LF = importlib.import_module("loop_factor")
    x = np.array([0.003, 0.2, 0.6])
    E_ = 50.0
    c = 1 - 2 * x
    sn = np.sqrt(1 - c ** 2)
    pp = np.zeros((3, 4, 4)); pp[:, 0] = [E_, 0, 0, E_]; pp[:, 1] = [E_, 0, 0, -E_]
    pp[:, 3] = np.stack([np.full(3, E_), E_ * sn, 0 * x, E_ * c], 1); pp[:, 2] = np.stack([np.full(3, E_), -E_ * sn, 0 * x, -E_ * c], 1)
    parts = {}
    LF.loop_factor(pp, np.broadcast_to(np.array([1, -1, 22, 21]), (3, 4)), parts=parts)
    assert np.allclose(parts["dl"], -CA / 2 * (np.log(1 / x) ** 2 + np.log(1 / (1 - x)) ** 2)), parts["dl"]
    print("SELFTEST DONE")


def read_one(name):
    """truth c0 = V/B of one pool (every role found, as forward_cat.read_one) against the closed form per event, and the
    nested-window fits of c0 - U_dl (truth and closed form on the same events, U_dl as forward_cat's)"""
    sys.path.insert(0, ROOT)
    import datagen
    from analysis.common.readers import find_pool
    from analysis.loop_r.limits import _dot, _fit
    from experiment import AmplitudeExperiment as E
    from loop_factor import loop_factor
    from analysis.loop_r.forward_cat import WINDOWS
    c0s, ps, dls, roles = [], [], [], []
    for role, d in (("train", datagen.train_cache_dir()), ("val", datagen.frozen_dir()), ("test", datagen.frozen_dir())):
        f = find_pool(name, None, role=role, data_dir=d, any_window=True)
        if f is None:
            continue
        a = np.asarray(np.load(f, mmap_mode="r"), np.float64)
        b = E._born_of_pool(f, len(a)).reshape(-1)
        legs, cc = E._cc_born_of_pool(f, len(a))
        p = a[:, :16].reshape(-1, 4, 4)
        pdg = [int(v) for v in a[0, 16:20]]
        parts = {}
        loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(a), 4)), soft_x0=0.7, forward=True, cc=cc, cc_legs=legs,
                    parts=parts)
        dls.append(np.broadcast_to(np.asarray(parts.get("dl", 0.0), np.float64), (len(a),)))
        c0s.append(a[:, -1] / b); ps.append(p); roles.append(role)
    if not c0s:
        return {"skip": "no pool"}
    c0, p, Udl = np.concatenate(c0s), np.concatenate(ps), np.concatenate(dls)
    proc, s, t, u, mu2 = agt_invariants(p, pdg)
    out = {"pdg": pdg, "roles": roles, "n": int(len(c0)), "proc": proc}
    for tag, b4 in (("cdr", False), ("b4", True)):
        cl = c_coeffs(proc, s, t, u, mu2, born4=b4)[2]
        r = c0 - cl
        out[tag] = {"res_median": float(np.median(r)), "res_std": float(np.std(r)),
                    "res_maxdev": float(np.max(np.abs(r - np.median(r)))), "c0_std": float(np.std(c0))}
        out[tag + "_cl"] = cl
    best = min(("cdr", "b4"), key=lambda k: out[k]["res_std"])
    cl = out.pop(best + "_cl"); out.pop(("b4" if best == "cdr" else "cdr") + "_cl")
    out["best"] = best
    P = p[:, 0] + p[:, 1]
    sh = _dot(P, P)
    tt = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
    uu = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    for side, v, m0 in (("t", tt, tt < uu), ("u", uu, uu <= tt)):
        L = np.log(sh / v)
        o = out[side] = {}
        for w in WINDOWS:
            m = m0 & (v / sh < w)
            o[f"n_w{w}"] = int(m.sum())
            if m.sum() > 50:
                for k, y in (("truth", c0 - Udl), ("closed", cl - Udl)):
                    o[f"{k}_w{w}"], o[f"{k}_w{w}_err"] = _fit(L[m], y[m])
    return out


SITE = r'''
import json, sys, traceback
from analysis.loop_r.qqv_closed import POOLS, read_one
out = {}
for name in POOLS:
    try:
        out[name] = read_one(name)
    except Exception:
        out[name] = {"error": traceback.format_exc()[-1500:]}
print("QQVCLOSED " + json.dumps(out))
'''


WS = 10.0 ** -np.arange(0.7, 6.01, 0.05)   # windows of the synthetic read, w = 0.2 down to 1e-6


def synth_a(proc, w, n=4000):
    """a(w) of the closed form's c0 - U_dl on a side (|t|/s < w), events flat in |t|/s (massless: c0 depends on
    |t|/s alone), U_dl's L^2 on that side from loop_factor's colour matrix: 0 on gamma gamma; on g gamma the q-g pair
    logs (loop_factor's colour matrix), checked against loop_factor in selftest"""
    x = np.linspace(w / n, w, n)
    s, t, u = np.ones_like(x), -x, -(1 - x)
    c0 = c_coeffs(proc, s, t, u, 1.0)[2]
    L = np.log(1 / x)
    if proc == "ag":   # U_dl = sum over ordered pairs T_I.T_J ln^2(s/|s_IJ|)/2: the q q~ pair's log is 0 at mu^2 = s, the
        # two q-g pairs carry T_q.T_g = -C_A/2 with |s_IJ| = |t| and |u|
        c0 = c0 + CA / 2 * (L ** 2 + np.log(1 / (1 - x)) ** 2)
    return float(np.polyfit(L, c0, 2)[0])


def synth_cross(w, n=400):
    """a(w) of the closed form's c0 - U_dl on q g -> gamma q's u side (|u|/s < w, u = (p_q,in - p_q,out)^2), events
    flat in log |u|/s (the crossing of q q~ -> g gamma: AGT s = u_ours < 0, u = s_hat), U_dl from loop_factor on the
    same massless momenta (b(p0) g(p1) -> gamma(p2) b(p3))"""
    sys.path.insert(0, ROOT)
    from loop_factor import loop_factor
    x = np.logspace(np.log10(w) - 3, np.log10(w), n)
    c0 = c_coeffs("ag", -x, -(1 - x), np.ones_like(x), 1.0)[2]
    E_, c = 50.0, 1 - 2 * x
    sn = np.sqrt(np.clip(1 - c ** 2, 0, None))
    p = np.zeros((n, 4, 4)); p[:, 0] = [E_, 0, 0, E_]; p[:, 1] = [E_, 0, 0, -E_]
    p[:, 3] = np.stack([np.full(n, E_), E_ * sn, 0 * x, E_ * c], 1)
    p[:, 2] = np.stack([np.full(n, E_), -E_ * sn, 0 * x, -E_ * c], 1)
    parts = {}
    loop_factor(p, np.broadcast_to(np.array([5, 21, 22, 5]), (n, 4)), soft_x0=0.7, forward=True, parts=parts)
    dl = np.broadcast_to(np.asarray(parts.get("dl", 0.0), float), (n,))
    return float(np.polyfit(np.log(1 / x), c0 - dl, 2)[0])


def facts():
    d = json.load(open(OUT))
    sides = [(k, s, w) for k, v in d.items() for s in "tu" for w in (0.2, 0.05, 0.01) if f"truth_w{w}" in v[s]]
    return {"n_pools": len(d), "best": sorted({v["best"] for v in d.values()}),
            "res_rel_max": max(v["cdr"]["res_std"] / v["cdr"]["c0_std"] for v in d.values()),
            "fit_diff_max": max(abs(d[k][s][f"truth_w{w}"][0] - d[k][s][f"closed_w{w}"][0]) for k, s, w in sides),
            "aa_a01": [min(d[k][s]["truth_w0.01"][0] for k in d for s in "tu" if d[k]["proc"] == "aa"),
                       max(d[k][s]["truth_w0.01"][0] for k in d for s in "tu" if d[k]["proc"] == "aa")],
            # events below 0.01 over those below 0.05 on each q q~ side (0.2 for events spread evenly in |t|/s)
            "n01_over_n05": [f(d[k][s]["n_w0.01"] / d[k][s]["n_w0.05"] for k in d if k.startswith(("v4_bbx", "v4_ddx"))
                               and d[k]["proc"] in ("aa", "ag") for s in "tu" if d[k][s]["n_w0.05"]) for f in (min, max)],
            "cross_u": {f"{w:.0e}": synth_cross(w) for w in (1e-2, 1e-4, 1e-7)},   # q g -> gamma q, u side
            "synth": {p: {f"{w:.0e}": synth_a(p, w) for w in (1e-2, 1e-4, 1e-6)} for p in ("aa", "ag")}}


def plot():
    import subprocess
    d = json.load(open(OUT))
    recs = []
    for p, arm in (("aa", "cl_aa"), ("ag", "cl_ag")):
        recs += [{"arm": arm, "x": float(w), "y": synth_a(p, w)} for w in WS]
    for k, v in d.items():
        if v["proc"] not in ("aa", "ag") or not k.startswith(("v4_bbx", "v4_ddx")):
            continue
        q = k.split("_")[1][0]   # b or d
        for s, jit in (("t", 0.8), ("u", 1.25)):   # the t side drawn just left of w, the u side just right
            for w in (0.2, 0.05, 0.01):
                if f"truth_w{w}" in v[s]:
                    recs.append({"arm": f"tr_{v['proc']}_{q}", "x": w * jit, "y": v[s][f"truth_w{w}"][0]})
                    recs.append({"arm": "pe_" + v["proc"], "x": w * jit, "y": v[s][f"closed_w{w}"][0]})
    spec = {"kind": "metric", "out": "analysis/loop_r/figs/qqv_closed", "records": recs, "xscale": "log",
            "xlabel": r"$w$, the window $|t_{\rm side}|/\hat s<w$", "legend_cell": True,
            "ylabel": r"$a$, the coefficient of $L^2$",
            "hline": {"y": CF, "label": r"$C_F=4/3$"},
            "arms": {"cl_aa": {"label": r"published, $q\bar q\to\gamma\gamma$, spread evenly", "color": "blue", "marker": None},
                     "cl_ag": {"label": r"published, $q\bar q\to g\gamma$, spread evenly", "color": "red", "marker": None},
                     "tr_aa_b": {"label": r"truth, $b\bar b\to\gamma\gamma$", "color": "blue", "marker": "o", "line": "", "ms": 4},
                     "tr_aa_d": {"label": r"truth, $d\bar d\to\gamma\gamma$", "color": "blue", "marker": "D", "line": "", "ms": 4},
                     "tr_ag_b": {"label": r"truth, $b\bar b\to g\gamma$", "color": "red", "marker": "o", "line": "", "ms": 4},
                     "tr_ag_d": {"label": r"truth, $d\bar d\to g\gamma$", "color": "red", "marker": "D", "line": "", "ms": 4},
                     "pe_aa": {"label": r"published, $q\bar q\to\gamma\gamma$, pool events", "color": "blue", "marker": "o",
                               "line": "", "open": True, "ms": 9},
                     "pe_ag": {"label": r"published, $q\bar q\to g\gamma$, pool events", "color": "red", "marker": "o",
                               "line": "", "open": True, "ms": 9}}}
    os.makedirs(os.path.join(HERE, "data", "curve_specs"), exist_ok=True)
    f = os.path.join(HERE, "data", "curve_specs", "qqv_closed.json")
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
    elif cmd == "facts":
        print(json.dumps(facts()))
    elif cmd == "plot":
        plot()
    elif cmd == "collect":
        sys.path.insert(0, ROOT)
        from analysis.common.readers import site_python
        d = site_python(SITE, ["v1"], "QQVCLOSED", job=True, timeout=600, job_timeout=3600)
        json.dump(d, open(OUT, "w"), indent=1)
        print(json.dumps({k: {t: v.get(t) for t in ("best", "cdr", "b4", "error", "skip")} for k, v in d.items()}))
    else:
        sys.exit(__doc__)

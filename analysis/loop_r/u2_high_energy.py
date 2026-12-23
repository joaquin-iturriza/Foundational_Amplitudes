"""Derives the high-energy tables of twoloop_constants.u2v2_tt from the ancillary files of Broggio-Ferroglia-Pecjak-Zhang
arXiv:1409.5294 (massless one- and two-loop hard functions, MSbar subtraction, two-loop x tree kept apart from
one-loop x one-loop), or checks the written ones against them. Published formulas only, no KIT data.

    python3 analysis/loop_r/u2_high_energy.py <dir of the unpacked math_package> [check]
    python3 analysis/loop_r/u2_high_energy.py <dir of the unpacked arXiv:1312.6279 source> bcf    an independent check: the powers
        of ln(m_t^2/s) in that paper's own closed-form high-energy files, the target's IR scheme, n_l = 5, n_h = 1

|M> massive = f |M> massless at mu = m_t (m_t^2 << s, |t|, |u|), n_f = 6 massless flavours: with l = ln(mu^2/s) = -L,
2Re<M0|M2> = sum_k [t_k + f1 o_k] l^k over the Born, o_k and t_k the l^k coefficients of the one- and two-loop files, f1 = C_F
(4 + pi^2/6) (Ferroglia-Pecjak-Yang arXiv:1205.3662 C_D^(1) at mu = m_t); forward logs: the l^0 term as x -> 0 and x -> 1."""
import os
import re
import sys

import sympy as sp

x, l, X, Y, z3 = sp.symbols("x l X Y z3")   # x = -t/s, X = ln x, Y = ln(1 - x)
NAMES = {"PolyLog[2,x]": "L2", "PolyLog[3,x]": "L3", "PolyLog[4,x]": "L4", "PolyLog[4,1-x]": "L4y",
         "PolyLog[4,-x*(1-x)^-1]": "L4z", "PolyLog[1,2,x]": "S12", "Log[x]": "X", "Log[1-x]": "Y", "Log[s^-1*mu2]": "l"}
P = {n: sp.Symbol(n) for n in ("L2", "L3", "L4", "L4y", "L4z", "S12")}
F1 = sp.Rational(4, 3) * (4 + sp.pi ** 2 / 6)
S0 = {"qqbQQb": (9, 2), "ggqqb": (3, sp.Rational(3, 2), sp.Rational(5, 6))}   # the colour metric, up to a factor


def safe(t):
    """The paper's formula t, refused unless it is only names, numbers and arithmetic (it goes to eval)."""
    assert re.fullmatch(r"[\w\s+\-*/().,]*", t) and "__" not in t and not re.search(r"\.\s*[A-Za-z_]", t), t[:200]
    return t


def traces(root, proc):
    d = {}
    for s in open(os.path.join(root, f"HF{proc}.m")).read().replace("\n", "").replace(" ", "").split(";"):
        if "=" in s:
            k, v = s.split("=")
            for a, b in NAMES.items():
                v = v.replace(a, b)
            d[k] = re.sub(r"(?<![\w.])(\d+)/(\d+)", r"R(\1,\2)", v.replace("^", "**"))
    ns = dict(P, x=x, l=l, X=X, Y=Y, R=sp.Rational, Nc=sp.Integer(3), Nf=sp.Integer(6), Pi=sp.pi, I=sp.I, z3=z3,
              z2=sp.pi ** 2 / 6, hLZ=-1, hLX=1)
    return [sp.expand(sum(c * eval(safe(d[f"{proc}{tag}{i}{i}"]), {"__builtins__": {}}, ns)
                          for i, c in enumerate(S0[proc], 1))) for tag in ("TL", "1L", "2LXTL")]


def tables(root, proc):
    """(Born, [numerator-over-Born of L^1..L^4], forward coefficients at x -> 0, at x -> 1), exact."""
    T, o, t = traces(root, proc)
    c = sp.Poly(t + F1 * o, l).all_coeffs()[::-1]
    logs = [(-1) ** k * c[k] for k in range(1, 5)]
    fwd = []
    for lg, pt, lim in ((X, 0, {Y: 0, P["L2"]: 0, P["L3"]: 0, P["L4"]: 0, P["L4z"]: 0, P["S12"]: 0, P["L4y"]: sp.pi ** 4 / 90}),
                        (Y, 1, {X: 0, P["L2"]: sp.pi ** 2 / 6, P["L3"]: z3, P["L4"]: sp.pi ** 4 / 90, P["L4y"]: 0, P["S12"]: z3,
                                P["L4z"]: -Y ** 4 / 24 - sp.pi ** 2 / 12 * Y ** 2 - 7 * sp.pi ** 4 / 360})):
        a = sp.Poly(sp.expand(c[0].subs(lim)), lg).all_coeffs()[::-1]
        fwd.append([sp.simplify(sp.limit(sp.cancel(sp.together(v / T)), x, pt)) for v in a[1:5]])
    return T, logs, fwd


def code(proc, T, logs, fwd):
    D = 1 if proc == "qqbQQb" else x * (1 - x)
    f = lambda e: re.sub(r"(?<![\w.])(\d+)/(\d+)(?![\w.])", r"\1 / \2", str(e).replace("pi**2", "P2"))
    out = [f"{proc}: Born * D = {f(sp.factor(T * D))}, D = {D}"]
    for k, e in enumerate(logs, 1):
        p = sp.Poly(sp.expand(sp.cancel(sp.together(sp.expand(e * D)))), X, Y)
        out += [f"L^{k}"] + [f"    ({i}, {j}): {f(sp.horner(v, x))}," for (i, j), v in p.terms()]
    return "\n".join(out + [f"forward x->0 {[f(v) for v in fwd[0]]}", f"forward x->1 {[f(v) for v in fwd[1]]}"])


def born0(u, ini):
    return (1 - 2 * u + 2 * u * u) * (1 if ini == "qq" else (9 * u * u - 9 * u + 4) / (u * (1 - u)))


def bcf(root):
    import mpmath as mp
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    import twoloop_constants as tc
    v, lm, ms = np.array([0.05, 0.2, 0.5, 0.7, 0.93]), sp.Symbol("lm"), sp.Symbol("ms")
    for f, ini, cas in (("QQ", "qq", 4 * tc.CF), ("GG", "gg", 2 * tc.CF + 2 * tc.CA)):
        t = re.sub(r"\(\*.*?\*\)", "", open(os.path.join(root, f"HighEnergyFiniteRemainder{f}.m")).read(), flags=re.S)
        t = t.split("=", 1)[1].strip().rstrip(";").replace("\n", " ").replace("Log[ms]", "lm").replace("^", "**")
        t = re.sub(r"(Log|Sqrt|PolyLog|Zeta)\[", r"\1(", t).replace("]", ")")
        # PolyLog[2,2,x] is in the L^0 term only, compared below at the two ends
        ns = dict(lm=lm, ms=ms, Pi=np.pi, nl=5, nh=1, Log=lambda a: float(np.log(a)), Sqrt=sp.sqrt, Zeta=lambda n: tc.Z3,
                  PolyLog=lambda *a: tc._polylog(a[0], np.array([float(a[1])]))[0] if len(a) == 2 else 0.0)
        got = np.array([sp.Poly(sp.expand(sp.expand(eval(safe(t), {"__builtins__": {}}, dict(ns, x=float(u)))).subs(ms, 0)), lm)
                        .all_coeffs()[::-1][1:5] for u in v], float).T
        ours = tc._he_logs(v, ini)
        ours[0] -= 56 / 27 * cas          # the top-loop rapidity logarithm, as in u2v2_tt
        norm = got[3] / ours[3]           # their Born: L^4 fixes it, L^1..L^3 are the test
        for k in range(3):
            assert np.allclose((-1) ** (k + 1) * got[k] / norm, ours[k], rtol=1e-10), (ini, k + 1)
        mp.mp.dps = 60
        def l0(u):   # the L^0 term over the Born, in 60 digits (S_{2,2} by its integral)
            S22 = lambda q: mp.quad(lambda y: mp.log(y) * mp.log(1 - q * y) ** 2 / y, [0, 1e-9, 0.5, 1]) * -mp.mpf(1) / 2
            n = dict(lm=0, ms=0, Pi=mp.pi, nl=5, nh=1, Log=mp.log, Sqrt=mp.sqrt, Zeta=mp.zeta, x=u,
                     PolyLog=lambda *b: S22(b[2]) if len(b) == 3 else mp.re(mp.polylog(b[0], b[1])))
            t2 = re.sub(r"(?<![\w.])(\d+)(?![\w.])", r"mpf(\1)", t)
            return eval(safe(t2), {"__builtins__": {}}, dict(n, mpf=mp.mpf)) / born0(u, ini) / (norm[0] / float(born0(v[0], ini)))
        for end in (0, 1):
            # five points deep in the limit give the constant and ln^1..ln^4 of the L^0 term
            e = [mp.mpf(10) ** -k for k in (18, 20, 22, 24, 26)]
            M = mp.matrix([[mp.log(q) ** k for k in range(5)] for q in e])
            got0 = mp.lu_solve(M, mp.matrix([l0(q if end == 0 else 1 - q) for q in e]))
            want = [float(q) for q in tc._FWD[ini][end]]
            want[0] -= 112 / 27 * tc._FWD_NH[ini][end]
            assert np.allclose([float(got0[k]) for k in range(1, 5)], want, rtol=1e-8), (ini, end, got0, want)
        print(ini, "forward and backward logarithms agree; L^1..L^3 agree with arXiv:1312.6279's high-energy file")


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit(__doc__)
    if sys.argv[2:] == ["bcf"]:
        bcf(sys.argv[1])
    elif sys.argv[2:] == ["check"]:
        import numpy as np
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        import twoloop_constants as tc
        v = np.array([0.003, 0.2, 0.5, 0.71, 0.99])
        num = {X: np.log(v), Y: np.log(1 - v), x: v, z3: tc.Z3}
        for proc, ini in (("qqbQQb", "qq"), ("ggqqb", "gg")):
            T, logs, fwd = tables(sys.argv[1], proc)
            ev = lambda e: np.real(np.broadcast_to(sp.lambdify(list(num), e, "numpy")(*num.values()), v.shape))
            for k in range(4):
                assert np.allclose(tc._he_logs(v, ini)[k], ev(logs[k] / T), rtol=1e-12), (proc, k + 1)
            for s in (0, 1):
                assert np.allclose(tc._FWD[ini][s], [float(q.subs(z3, tc.Z3)) for q in fwd[s]], rtol=1e-12), (proc, "forward", s)
            print(proc, "agrees with arXiv:1409.5294's files")
    else:
        for proc in S0:
            print(code(proc, *tables(sys.argv[1], proc)))

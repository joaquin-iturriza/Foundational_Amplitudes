"""loop_r: the forward single logarithm L = ln(s_hat/|t_side|) that V/B - U_amp keeps on massless 2 -> 2 one-loop
sides, in closed form from published one-loop amplitudes and their high-energy limits, against the measured L
coefficient b of the placed points (forward_synth.py amp_read, data/forward_amp_read.json).

c0 as our pools store it (qqv_closed.py): the eps^0 coefficient of 2 Re<M0|M1>/<M0|M0> (CDR Born), alpha_s/2pi,
(4pi)^eps/Gamma(1-eps) taken out, mu^2 = s_hat. On a massless 2 -> 2, U_dl = sum <T_I.T_J>/B ln^2(s/|s_IJ|)/2 has
|s_IJ| = |t| or ~s, so it carries no single L; U_amp's only single L is loop_factor's -3 C_F L on q q~ -> colourless
vectors (b_U below: b(c0 - U_dl) - b(c0 - U_amp) of the placed points' last-decade fits). So b(V/B - U_amp) = b(c0) - b_U, with b(c0) per class:

  regge   one particle exchanged (loop_factor.exchange_casimir C_x > 0, a gluon or a quark): the bare one-loop amplitude
          is (mu^2/|t|)^eps [alpha^(1) L + C_a(t) + C_b(t)] with alpha^(1) = 2 C_x/eps exactly (Del Duca-Glover
          hep-ph/0109028 eqs. 5, 11, 13 by count, labels alph, rescal, exp1loop; quark: Bogdan-Del Duca-Fadin-Glover
          hep-ph/0201240 eqs. 8, 14, labels delt, oneloopback, their d = 4 + 2 eps), so at mu^2 = s
          the L coefficient of c0 is the single pole of C_a + C_b, which Catani's I^(1) fixes:
              b(c0) = -sum_I gamma_I + n_g beta_0,
          gamma_q = 3/2 C_F, gamma_g = beta_0 = (11 C_A - 2 n_f)/6, n_g the power of g_s in the Born amplitude (the UV
          counterterm has no L). Published directly: DDG App. A, the 1/eps terms of B10^gg, B10^qg, B10^qq (unrenormalised):
          g g -2 beta_0, q g -3 C_F, q q' -6 C_F + 2 beta_0; BDFG eq. 14 (q g -> g q backward, the 3 C_F/eps of their sign of eps) -3 C_F; AGT
          hep-ph/0201274 (q q~ -> gamma gamma, the anchor) -3 C_F.
  w       a W exchanged between two quark lines (loop_factor._w_side): the gluon boxes between the lines vanish in the
          colour sum (Tr T^a = 0), each line is the quark form factor at q^2 = t: b(c0) = -sum_I gamma_I = -6 C_F (the
          same law at n_g = 0; the form factor C_F(-2/eps^2 - 3/eps - 8) is the C_F part of DDG's B10^qg).
  flavour no particle exchanged (C_x = 0, not a W side): from the full one-loop amplitudes, Anastasiou-Glover-Oleari-
          Tejeda-Yeomans hep-ph/0010212 (q q~ -> q' q~' and crossings: <M0|M1> = F_1 + <M0|I^(1)|M0>, F_1 and f(s,t,u)
          as printed just after their eq. (I1M1), Results section, IR-poles subsection; coded in agot_m01) and AGT hep-ph/0201274 (q g -> gamma q crossed, qqv_closed.py),
          expanded forward here:
              b(c0) = 2 <T_1.T_X>/B,   a(c0) = <T_1.T_X>/B  (legs 1 and X the beam and final of the side),
          zero where the side's legs share no colour (leptons, a W's other side, an s-channel W). No paper states it
          as such; it is this expansion of theirs (selftest: in SU(N) at n_f = 0, 5 it is exact in N).
  mixed   four-quark sides of a pool whose Born mixes QCD and electroweak orders (no 'qcdborn' in the name, C_x = 0):
          the truth differs from the pure-QCD amplitude (AGOT) by more than a constant on the same points (compare
          prints the spread), so no published closed form covers them; 'closed' there is the flavour law with the
          pool's own <T_1.T_X>/B (which carries the EW Born), and the pure-QCD AGOT b where the flavours differ, for
          reference only.

    python3 analysis/loop_r/single_closed.py selftest
    python3 analysis/loop_r/single_closed.py compare   # per side: class, closed b, measured b and error, pull
    python3 analysis/loop_r/single_closed.py facts     # the numbers par:loopr_forward_single quotes (JSON, last line)
    python3 analysis/loop_r/single_closed.py plot      # figs/forward_single (tools/plot.py)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from analysis.loop_r import forward_synth as FS  # noqa: E402
from analysis.loop_r import qqv_closed as Q  # noqa: E402
from analysis.loop_r.qqv_closed import CA, CF, NC, NF, B0, O, S, M, mul, inv, bub, box6  # noqa: E402
import loop_factor as LF  # noqa: E402

GAM = {"q": 1.5 * CF, "g": B0}


# ---- AGOT hep-ph/0010212: massless distinct quarks, all incoming q(p1) q~(p2) q'(p3) q~'(p4), s = s12, t = s23, u = s13
def _f(s, t, u, mu2):
    """AGOT's f(s,t,u) (as printed just after eq. (I1M1), Results section, IR-poles subsection): masters as printed (selftest: the poles then match I^(1))"""
    A = M(S(4 * (u ** 2 + t ** 2), -2 * (3 * u * t + 6 * t ** 2 + 5 * u ** 2), -s * (7 * t + 5 * u)), S(1 / s ** 2),
          bub(s, mu2) - bub(t, mu2), S(1.0, lo=-1))
    B = M(S(1.0, -2.0), S(6 * t ** 2 + 2 * u ** 2, -3 * s ** 2), S(u / s ** 2), box6(s, t, mu2))
    return A + B


def _ibracket(s, t, u, mu2):
    """e^{eps gamma}/Gamma(1-eps) (1/eps^2 + 3/(2 eps)) [fs/N - 2 fu/N - (N^2-2) ft/N], f_x = (-mu^2/x)^eps"""
    e = lambda q: Q.expo(-Q.logm(q, mu2))
    return M(S(1.0, 0.0, -np.pi ** 2 / 12), S(1.0, 1.5, lo=-2), e(s) / NC - 2 * e(u) / NC - (NC ** 2 - 2) / NC * e(t))


def agot_m01(s, t, u, mu2, sign=1.0):
    """(<M0|M1>, <M0|I^(1)|M0>, <M0|M0>) per event as eps series: <M0|M1> = F_1 + <M0|I^(1)|M0>, F_1 as printed
    (renormalised, MSbar at mu^2); <M0|M0> = 2(N^2-1)((t^2+u^2)/s^2 - eps); sign multiplies the masters (selftest)"""
    Bn = S(2 * (NC ** 2 - 1) * (t ** 2 + u ** 2) / s ** 2, -2 * (NC ** 2 - 1) * np.ones_like(s))
    c = (NC ** 2 - 1) / NC
    bl = M(S(1.0, lo=-1), inv(S(3.0, -2.0)), S(-0.5), S(6 * c, -7 * c, -2 * c - 10 / NC, 4 / NC), bub(s, mu2))
    beta = B0 * (S(np.ones_like(s), lo=-1) - M(S(3.0, -3.0), inv(S(3.0, -2.0)), bub(s, mu2)))
    m1 = sign * (NC ** 2 - 1) / (2 * NC) * ((NC ** 2 - 2) * _f(s, t, u, mu2) + 2 * _f(s, u, t, mu2)) \
        + mul(bl, Bn) - mul(beta, Bn)
    return m1, mul(_ibracket(s, t, u, mu2), Bn), Bn


def agot_invariants(p, pdg):
    """AGOT's (s, t, u) and mu^2 = s_hat from a 2 -> 2 of four quarks of two distinct flavours (legs 0, 1 incoming);
    slots: p1, p2 the quark and antiquark (incoming quark or outgoing antiquark = quark slot) of leg 0's flavour, p3, p4
    the other's; None for identical flavours (AGOT's identical-quark paper is not coded)"""
    k = np.array(p, float)
    k[:, 2:] *= -1
    sg = [int(x) if i < 2 else -int(x) for i, x in enumerate(pdg)]   # the incoming particle of each all-incoming slot
    a = [i for i in range(4) if abs(sg[i]) == abs(sg[0])]
    b = [i for i in range(4) if i not in a]
    if len(a) != 2:
        return None
    P = [k[:, next(i for i in g if (sg[i] > 0) == q)] for g in (a, b) for q in (True, False)]
    d = lambda x: x[..., 0] ** 2 - (x[..., 1:] ** 2).sum(-1)
    return d(P[0] + P[1]), d(P[1] + P[2]), d(P[0] + P[2]), d(k[:, 0] + k[:, 1])


def _c0(V, Bn):
    """c0 (and c2) from <M0|M1> and the CDR Born, (4pi)^eps/Gamma(1-eps) out (qqv_closed.c_coeffs's convention)"""
    r = M(S(1.0, 0.0, np.pi ** 2 / 12), V, inv(Bn))
    return 2 * r[O].real, 2 * r[O - 2].real


def closed_c0(p, pdg, name="", pure_qcd=False):
    """the published closed-form c0 on these momenta, or None: AGT (q q~ -> gamma gamma, g gamma and crossings) via
    qqv_closed, AGOT for four quarks of two flavours with a pure-QCD Born (the 'qcdborn' pools; pure_qcd: on any
    four-quark pool, as the pure-QCD reference of a mixed-order one)"""
    ty = [LF._massless_type(x) for x in pdg]
    if ty.count("q") == 2 and all(t == "q" or int(x) in (21, 22) for t, x in zip(ty, pdg)) and 22 in pdg:
        proc, s, t, u, mu2 = Q.agt_invariants(p, pdg)
        return Q.c_coeffs(proc, s, t, u, mu2)[2]
    if ty == ["q"] * 4 and ("qcdborn" in name or pure_qcd):
        inv_ = agot_invariants(p, pdg)
        if inv_ is not None:
            m1, _, Bn = agot_m01(*inv_)
            return _c0(m1, Bn)[0]
    return None


# ---- the closed forms per side
def b_U(amp_side, rs="1000"):
    """U_amp's own L coefficient on a side, read off the placed points: b(c0 - U_dl) - b(c0 - U_amp) in the last decade
    (U_dl carries no single L on a massless 2 -> 2, so this is the forward term's)"""
    k = max(amp_side[rs]["decades_c0-Uamp"], key=int)
    return amp_side[rs]["decades_c0-Udl"][k][2] - amp_side[rs]["decades_c0-Uamp"][k][2]


def closed_b(name, pdg, side, cc=None, legs=None):
    """(class, b(c0) closed, source) for a massless side"""
    X = 2 if side == "t" else 3
    cl = FS.side_class(name, pdg, side, cc=cc, legs=legs)
    ty = [LF._massless_type(x) for x in pdg]
    if cl in ("gluon", "quark"):
        ng = 2 - sum(t is None for t in ty)   # g_s power of the Born amplitude (colourless finals carry none)
        b = -sum(GAM[t] for t in ty if t) + ng * B0
        return cl, b, "DDG hep-ph/0109028 App. A B10 / BDFG hep-ph/0201240 eq. 14 / AGT hep-ph/0201274"
    if cl == "w":
        return cl, -sum(GAM[t] for t in ty if t), "quark form factor (C_F part of DDG B10^qg)"
    b = 2 * FS.t1x(pdg, X, cc, legs)
    return cl, b, {"mixed": "none (the flavour law with the pool's colour, for reference)",
                   "flavour": "AGOT hep-ph/0010212 / AGT hep-ph/0201274 expanded", "none": "no colour shared at |t|"}[cl]


# ---- selftest
def _fitb(L, y):
    return np.polyfit(L, y, 2)


def selftest():
    V = 10.0 ** -np.arange(6, 9.001, 0.1)
    L = np.log(1 / V)
    # the anchor: AGT q q~ -> gamma gamma forward C_F(L^2 - 3L); the Regge law gives the same -3 C_F
    a, b, _ = _fitb(L, Q.c_coeffs("aa", np.ones_like(V), -V, -(1 - V), 1.0)[2])
    assert abs(a - CF) < 1e-3 and abs(b + 3 * CF) < 1e-2, (a, b)
    assert np.isclose(closed_b("x", [5, -5, 22, 22], "t")[1], -3 * CF)
    # AGT q q~ -> g gamma quark sides and q g -> gamma q's quark side: -3 C_F, as the law (n_g = 1)
    a, b, _ = _fitb(L, Q.c_coeffs("ag", np.ones_like(V), -V, -(1 - V), 1.0)[2])
    assert abs(b + 3 * CF) < 1e-2 and np.isclose(closed_b("x", [5, -5, 22, 21], "t")[1], -3 * CF), b
    # the law against DDG App. A's 1/eps terms of B10 (unrenormalised, mu^2 = |t|): gg -2 beta0, qg -3 C_F, qq' -6 C_F + 2 beta0
    for pdg, ddg in (([21, 21, 21, 21], -2 * B0), ([5, 21, 5, 21], -3 * CF), ([1, 3, 1, 3], -6 * CF + 2 * B0)):
        cl, bb, _ = closed_b("x", pdg, "t")
        assert cl == "gluon" and np.isclose(bb, ddg), (pdg, bb, ddg)
    # AGOT: the masters as printed give <M0|M1>'s poles = <M0|I^(1)|M0> (negated they do not), on u, t < 0 and crossed
    x = np.random.default_rng(0).uniform(0.01, 0.99, 20)
    for s, t, u in ((np.ones_like(x), -x, -(1 - x)), (-x, np.ones_like(x), -(1 - x)), (-x, -(1 - x), np.ones_like(x))):
        for sg, ok in ((1.0, True), (-1.0, False)):
            m1, I, Bn = agot_m01(s, t, u, 1.0, sg)
            r = np.abs(m1 - I)[O - 2:O].max() / np.abs(Bn[O]).max()
            assert (r < 1e-9) == ok, (sg, r)
        assert np.allclose(_c0(m1, Bn)[1], -4 * CF)
    # AGOT crossed to q q' -> q q' reproduces DDG's quark-quark law on the gluon side; the flavour law on the others
    for pdg, side, want in (([1, 3, 1, 3], "t", -6 * CF + 2 * B0), ([1, -1, 4, -4], "t", None), ([1, -1, 4, -4], "u", None),
                            ([1, 3, 1, 3], "u", None)):
        p, v = FS.events(1e3, side, 0.0, 0.0, V)
        m1, _, Bn = agot_m01(*agot_invariants(p, pdg))
        a, b, _ = _fitb(np.log(1 / v), _c0(m1, Bn)[0])
        X = 2 if side == "t" else 3
        if want is None:   # flavour exchange: a = <T_1.T_X>, b = 2 a; colour matrix of q q~ -> q' q~' (loop_factor's _UUDD)
            t1x = LF._UUDD[0, X] if pdg[1] < 0 else {"u": -7 / 6}[side]   # q q' u side = q q~ t side by crossing
            assert abs(a - t1x) < 1e-4 and abs(b - 2 * t1x) < 1e-3, (pdg, side, a, b, t1x)
        else:
            assert abs(b - want) < 1e-3, (pdg, side, b, want)
    # AGT q g -> gamma q's u side (no exchange): -1/6 L^2 in c0 - U_dl (qqv_closed's selftest), b = 2 <T_q.T_q'> = 1/3
    xc = np.logspace(-9, -6, 30)
    a, b, _ = _fitb(np.log(1 / xc), Q.c_coeffs("ag", -xc, -(1 - xc), np.ones_like(xc), 1.0)[2])
    assert abs(b - 2 * (CA / 2 - CF)) < 1e-3 and np.isclose(closed_b("x", [5, 21, 22, 5], "u")[1], 2 * (CA / 2 - CF)), b
    # the W side: -6 C_F; U_amp's single log on the placed points: -3 C_F on q q~ -> gamma gamma, none on q q~ -> g gamma
    assert closed_b("x", [2, 3, 4, 1], "u")[:2] == ("w", -6 * CF)
    amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
    assert abs(b_U(amp["v4_bbx_aa_nlo:t"]) + 3 * CF) < 1e-6 and abs(b_U(amp["v4_bbx_ag_nlo:t"])) < 1e-6
    print("SELFTEST DONE")


# ---- compare against the placed points
def _meas(dec):
    """(b, err, a) of the last decade, err as a_inf's d (forward_synth.settle)"""
    return FS.settle(dec, 1) + (dec[max(dec, key=int)][0],)


def rows():
    """per massless side: class, closed b, measured b at 1 and 100 TeV with error and pull, the published amplitude's
    b and truth - closed spread on the same points where coded, and c0(100 TeV) - c0(1 TeV)'s spread"""
    amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
    syn = json.load(open(FS.OUT_ALL))
    rows = []
    for key, e in sorted(amp.items()):
        if "skip" in e or max(syn[key]["masses"]) > 0:
            continue
        name, side = key.split(":")
        pdg = syn[key]["pdg"]
        r1 = syn[key]["1000"]
        cl, bc0, src = closed_b(name, pdg, side, r1.get("cc"), r1.get("cc_legs"))
        bU = b_U(e)
        row = {"side": key, "cls": cl, "b_c0": round(bc0, 4), "b_U": round(bU, 4), "closed": round(bc0 - bU, 4),
               "src": src}
        for rs in ("1000", "100000"):
            b, eb, a = _meas(e[rs]["decades_c0-Uamp"])
            row[rs] = {"b": round(b, 3), "err": round(eb, 3), "a": round(a, 3),
                       "pull": round((b - (bc0 - bU)) / eb, 1) if eb > 0 else None}
        # the published amplitude on the same placed points and window: truth - closed spread, and its own b
        p, v = FS.events(1000.0, side, 0.0, 0.0)
        c = closed_c0(p, pdg, name, pure_qcd=(cl == "mixed"))
        # a massless amplitude at mu^2 = s depends on |t|/s only: c0 at 100 TeV - c0 at 1 TeV on the same |t|/s of
        # the last decade (|t|/s <= 1e-4) is a constant unless a mass scale (m_t, M_Z) enters; its spread
        r5 = syn[key]["100000"]
        v5 = np.round(np.log10(r5["v"]), 3)
        m = np.isin(v5, np.round(np.log10(r1["v"]), 3)) & (v5 <= -4 + 1e-6)
        row["c0_100TeV_minus_1TeV_spread"] = float(np.ptp(np.asarray(r5["c0"])[m] - np.asarray(r1["c0"])[np.round(
            np.log10(r1["v"]), 3) <= -4 + 1e-6]))
        if c is not None:
            res = np.asarray(r1["c0"]) - c
            row["truth_minus_closed_spread"] = float(np.ptp(res))
            dc = FS.coeffs(v, c, full=True)
            row["closed_window_b"] = round(dc[max(dc)][2] - bU, 3)   # same decade as the measured b
        rows.append(row)
    return rows


def compare():
    rows_ = rows()
    by = {}
    for r in rows_:
        by.setdefault(r["cls"], []).append(r)
    for r in rows_:
        m1, m5 = r["1000"], r["100000"]
        extra = (f"  {'pure-QCD ' if r['cls'] == 'mixed' else ''}closed amp on the points: b "
                 f"{r['closed_window_b']:+.3f}, truth-closed spread {r['truth_minus_closed_spread']:.1e}") \
            if "closed_window_b" in r else ""
        extra += f"  | c0(100) - c0(1 TeV) spread {r['c0_100TeV_minus_1TeV_spread']:.2g}"
        print(f"{r['side']:28s} {r['cls']:8s} closed {r['closed']:+.4f} | 1 TeV b {m1['b']:+.3f} +- {m1['err']:.3f} "
              f"pull {m1['pull']} | 100 TeV b {m5['b']:+.3f} +- {m5['err']:.3f} pull {m5['pull']}{extra}")
    summ = {c: {"n": len(v), "closed": sorted({r["closed"] for r in v}),
                "b_1TeV": [min(r["1000"]["b"] for r in v), max(r["1000"]["b"] for r in v)],
                "absdev_1TeV_max": round(max(abs(r["1000"]["b"] - r["closed"]) for r in v), 3),
                "b_100TeV": [min(r["100000"]["b"] for r in v), max(r["100000"]["b"] for r in v)],
                "absdev_100TeV_max": round(max(abs(r["100000"]["b"] - r["closed"]) for r in v), 3)}
            for c, v in by.items()}
    print(json.dumps(summ))


ORDER = {"gluon": ("gluon exchange", "blue", "o", False), "quark": ("quark exchange", "green", "s", False),
         "w": (r"$W$ between two quark lines", "orange", "D", False),
         "flavour": ("flavour exchange, no particle", "purple", "v", False),
         "none": ("no colour shared", "grey", "^", False),
         "mixed": ("four-quark, Born mixing QCD\nand electroweak orders", "black", "o", True)}
FOUR_Q_GLUON = lambda r: r["cls"] == "gluon" and abs(r["closed"] + 1 / 3) < 1e-3   # q q' -> q q': -6 C_F + 2 beta_0


def facts():
    """the numbers of figs/forward_single and par:loopr_forward_single, at sqrt s = 1 TeV (the placed points' last
    decade): per class the count, closed values and largest |b - closed|; over the sourced sides (all but 'mixed') the
    largest |b - closed| and |pull|; the mixed sides' b, pure-QCD AGOT b and truth - AGOT spread; at 100 TeV the
    four-quark gluon-exchange and g g -> g g values and their c0(100 TeV) - c0(1 TeV) spread, against the largest spread
    on every other side"""
    R = rows()
    src = [r for r in R if r["cls"] != "mixed"]
    dev = lambda r: abs(r["1000"]["b"] - r["closed"])
    out = {"n_sides": len(R), "sourced": {"n": len(src), "absdev_max": round(max(map(dev, src)), 3),
                                          "pull_abs_max": max(abs(r["1000"]["pull"]) for r in src),
                                          "closed_min": round(min(r["closed"] for r in src), 2),
                                          "closed_max": round(max(r["closed"] for r in src), 2)}}
    out["by_class"] = {c: {"n": len(v), "closed": sorted({round(r["closed"], 3) for r in v}),
                           "absdev_max": round(max(map(dev, v)), 3),
                           "res_min": round(min(r["1000"]["b"] - r["closed"] for r in v), 3),
                           "res_max": round(max(r["1000"]["b"] - r["closed"] for r in v), 3)}
                       for c in ORDER for v in [[r for r in R if r["cls"] == c]]}
    out["mixed"] = {r["side"]: {"b": r["1000"]["b"], "err": r["1000"]["err"], "closed": round(r["closed"], 3),
                                "absdev": round(dev(r), 3), "pull": r["1000"]["pull"], "pure_qcd_b": r.get("closed_window_b"),
                                "truth_minus_pure_qcd_spread": round(r["truth_minus_closed_spread"], 1)
                                if "truth_minus_closed_spread" in r else None} for r in R if r["cls"] == "mixed"}
    q4 = [r for r in R if FOUR_Q_GLUON(r)]
    gg = [r for r in R if r["side"].startswith("v4_gg_gg_nlo")]
    rest = [r for r in R if r not in q4 and r not in gg]
    out["four_quark_gluon"] = {"n": len(q4), "closed": round(q4[0]["closed"], 3),
                               "b_1TeV": [min(r["1000"]["b"] for r in q4), max(r["1000"]["b"] for r in q4)],
                               "b_100TeV": [min(r["100000"]["b"] for r in q4), max(r["100000"]["b"] for r in q4)],
                               "c0_spread": round(max(r["c0_100TeV_minus_1TeV_spread"] for r in q4), 1)}
    out["gg"] = {"closed": round(gg[0]["closed"], 3), "b_1TeV": gg[0]["1000"]["b"], "b_100TeV": gg[0]["100000"]["b"],
                 "c0_spread": round(gg[0]["c0_100TeV_minus_1TeV_spread"], 1)}
    # the residual's fall toward the forward limit: b - closed in the last window over that in the window one decade
    # higher (equal widths, a decade apart), on the sourced sides whose last residual exceeds three fit errors (a power correction in |t|/s falls)
    amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
    fall = []
    for r in src:
        d = amp[r["side"]]["1000"]["decades_c0-Uamp"]
        k = max(d, key=int)
        r5, r4 = d[k][2] - r["closed"], d[str(int(k) - 1)][2] - r["closed"]
        if abs(r5) > 3 * d[k][3]:
            fall.append((r4 / r5, r5))
    out["fall"] = {"n": len(fall), "ratio_min": round(min(f for f, _ in fall), 1),
                   "ratio_max": round(max(f for f, _ in fall), 1), "same_sign": all(f > 0 for f, _ in fall)}
    out["sourced"]["err_max"] = round(max(r["1000"]["err"] for r in src), 3)
    out["c0_spread_rest_max"] = float(f"{max(r['c0_100TeV_minus_1TeV_spread'] for r in rest):.2g}")
    print(json.dumps(out))
    return out


def plot():
    """figs/forward_single: per massless side at sqrt s = 1 TeV, upper panel the fitted L coefficient b of V/B - U_amp
    (markers, bars) and its closed form (black dashes), lower panel b - closed (y symlog, linear band 0.01). One x
    position per side, grouped by class in ORDER (within a class by closed b, then name; grey dotted lines between
    classes); the mixed sides (open: their closed b is the flavour law with the pool's own colour, no published
    amplitude) three apart, so the two pairs of equal values all show"""
    import subprocess
    R = rows()
    n = {c: sum(r["cls"] == c for r in R) for c in ORDER}
    arms = {c: {"label": f"{lab} ({n[c]} sides)", "color": col, "marker": m, "line": "", "open": op}
            for c, (lab, col, m, op) in ORDER.items()}
    # ms encodes: the closed form's dash wider than the markers it sits on, drawn after them
    arms["closed"] = {"label": r"closed form $b_{\rm closed}$", "color": "black", "marker": "_", "line": "", "ms": 14}
    arms["zero"] = {"label": None, "color": "black", "marker": None, "line": "--"}
    side = sorted(R, key=lambda r: (list(ORDER).index(r["cls"]), r["closed"], r["side"]))
    xs, cuts = [], []
    for i, r in enumerate(side):
        new_cls = i and r["cls"] != side[i - 1]["cls"]
        step = 3 if r["cls"] == "mixed" and not new_cls else 1
        xs.append(0 if not i else xs[-1] + step + (1 if new_cls else 0))
        if new_cls:
            cuts.append(xs[-1] - 1)
    recs = []
    for x, r in zip(xs, side):
        b, e = r["1000"]["b"], r["1000"]["err"]
        recs += [{"panel": 0, "arm": r["cls"], "x": x, "y": b, "yerr": e},
                 {"panel": 0, "arm": "closed", "x": x, "y": r["closed"]},
                 {"panel": 1, "arm": r["cls"], "x": x, "y": b - r["closed"], "yerr": e}]
    recs += [{"panel": 1, "arm": "zero", "x": x, "y": 0.0} for x in (-1, xs[-1] + 1)]
    spec = {"kind": "panels", "out": "analysis/loop_r/figs/forward_single", "records": recs, "arms": arms, "ncols": 1,
            "legend_spare": True, "sharey": False, "legend_pt": "min", "spare_h_mult": 0.62,
            "xlim": [-2, xs[-1] + 2],
            "panels": [{"label": "", "xticks": [], "vlines": cuts, "ylabel": r"$b$"},
                       {"label": "", "xticks": [], "vlines": cuts, "ylabel": r"$b_{\rm fit}-b_{\rm closed}$",
                        "yscale": "symlog", "ylinthresh": 0.01}],
            "panel_loc": "upper left"}
    f = os.path.join(HERE, "data", "curve_specs", "forward_single.json")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
    elif cmd in ("compare", "facts", "plot"):
        globals()[cmd]()
    else:
        sys.exit(__doc__)

"""The R-like one-loop factor K (plan loop_r; Joaquin 2026-12-04, D805: "we want something a la R that handles loops").

data.target_loop_factor trains a one-loop pool on T = (V/B) / K, K = sqrt(1 + U^2) per event, every coefficient closed
form (nothing learned), mu^2 = s_hat as the pools' one-loop convention (tools/nlo_conventions.py):
  U_dl = sum over pairs I != J of massless coloured legs of <T_I.T_J>/B * ln^2(s_hat/|s_IJ|) / 2, the double logs of
         Catani-Seymour's I-operator;
  U_sl = sum over the same pairs of <T_I.T_J>/B * gamma_I/C_I * ln(s_hat/|s_IJ|), its single logs (single_logs=True,
         plan loop_r step 16): the ln of (mu^2/s_IJ)^eps times gamma_I/eps at the pools' mu^2 = s_hat
         (tools/nlo_conventions.py knob 3), with the same (4 pi)^eps/Gamma(1-eps) pulled out as the I-operator's;
  U_C  = -<T_t.T_tbar> pi^2 / beta for a top pair (threshold colour fractions by the initial state);
  U_S  = C_F ln^2(s_hat/m_t^2) for a top pair.
K >= 1 everywhere, K = 1 where U = 0 (two massless coloured legs and no top pair: plain V/B), K -> |U| in every limit.
K and B are exact per event, so the log-space error of T is that of V.
"""
import itertools

import numpy as np

from twoloop_constants import CA, CF  # noqa: E402  (the one file of published constants)
CAS = {"q": CF, "g": CA}
# gamma_q = 3/2 C_F, gamma_g = (11 C_A - 4 T_F n_f)/6 at n_f = 5 (tools/nlo_conventions.py)
GAM = {"q": 1.5 * CF, "g": (11 * CA - 4 * 0.5 * 5) / 6.0}
# -<T_t.T_tbar> of the top pair's colour state at threshold by the initial state: q q~ octet, g g 2/7 singlet + 5/7
# octet, colourless beams singlet (part 1: beta V/B -> this times pi^2 on our pools, coulomb.png)
COULOMB = {"qq": -1.0 / 6, "gg": 2.0 / 7 * CF + 5.0 / 7 * (CF - CA / 2), "none": CF}
# u u~ -> d d~ through one s-channel gluon: <T_I.T_J>/B in the row order (u, u~, d, d~) (analysis/loop_r/limits.py)
_UUDD = np.array([[CF, 1 / 6, -7 / 6, -1 / 3], [1 / 6, CF, -1 / 3, -7 / 6],
                  [-7 / 6, -1 / 3, CF, 1 / 6], [-1 / 3, -7 / 6, 1 / 6, CF]])


def _dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def _massless_type(pdg):
    a = abs(int(pdg))
    return "q" if 1 <= a <= 5 or a == HEAVY else "g" if a == 21 else None


# forward='published' only: the code a top carries inside this file, a sixth quark whose invariants are 2 p_i.p_j. For
# s_hat >> m^2 a massive amplitude is the massless one times one factor per heavy leg (Mitov-Moch hep-ph/0612149, 'sud' and
# 'sud1'); the massive legs' one-loop logs are the same split of Catani-Dittmaier-Trocsanyi hep-ph/0011222: the pair (i, k) of a
# massless and a massive leg holds ln^2(s_hat/|2 p_i.p_k|)/2 - ln^2(s_hat/m^2)/4 (its eq. for V^(cc) at mu^2 = s_hat)
HEAVY = 8


def _gg_qq(p):
    """<T_I.T_J>/B of g g -> Q Q~ (rows g, g, Q, Q~), massive or not: the two colour orders of the Born stand as
    T^a T^b/(p_1.p_3) + T^b T^a/(p_1.p_4)"""
    x, y = 1 / _dot(p[:, 0], p[:, 2]), 1 / _dot(p[:, 0], p[:, 3])
    n = 16 / 3 * (x * x + y * y) - 4 / 3 * x * y
    f = 2 / 3 * (x + y) ** 2 / n             # the colour-singlet share
    a, b = (-8 * x * x + y * y + 2 * x * y) / n, (x * x - 8 * y * y + 2 * x * y) / n
    g, q, z = (CA * (1 - f)) / 2 - CA, (CA * (1 - f)) / 2 - CF, np.ones(len(p))
    return np.moveaxis(np.array([[CA * z, g, a, b], [g, CA * z, b, a], [a, b, CF * z, q], [b, a, q, CF * z]]), -1, 0)


def _heavy_matrix(pdg, p):
    """colour_matrix with the top as HEAVY: also a quark pair to another through one gluon, any flavours and colourless
    finals beside them, and g g -> Q Q~; the rest needs the pool's colour-correlated Borns, as there"""
    col = [i for i, x in enumerate(pdg) if _massless_type(x)]
    c = [int(pdg[i]) for i in col]
    if len(col) == 4 and col[:2] == [0, 1] and c[2] == -c[3]:
        if c[0] == -c[1] and abs(c[0]) != abs(c[2]) and c[0] != 21:
            o = [0, 1, 2, 3] if c[0] > 0 else [1, 0, 2, 3]
            o = o if c[2] > 0 else o[:2] + [3, 2]
            return col, _UUDD[o][:, o]
        if c[:2] == [21, 21] and len(pdg) == 4:
            m = _gg_qq(p)
            return col, m if c[2] > 0 else m[:, [0, 1, 3, 2]][:, :, [0, 1, 3, 2]]
    return colour_matrix(pdg)


def colour_matrix(pdg):
    """(indices of the massless coloured legs, <T_I.T_J>/B among them); raises when the Born has several colour
    structures (four or more massless coloured legs other than u u~ -> d d~): those need colour-correlated Borns."""
    col = [i for i, p in enumerate(pdg) if _massless_type(p)]
    ty = [_massless_type(pdg[i]) for i in col]
    if len(col) < 2:
        return col, np.zeros((len(col), len(col)))
    if len(col) == 2:
        assert ty == ["q", "q"], f"two massless coloured legs that are not a quark pair: {list(pdg)}"
        M = np.array([[CF, -CF], [-CF, CF]])
    elif len(col) == 3 and sorted(ty) == ["g", "q", "q"]:
        M = np.array([[CAS[a] if i == j else (CA / 2 - CF if a == b == "q" else -CA / 2)
                       for j, b in enumerate(ty)] for i, a in enumerate(ty)])
    elif [int(x) for x in pdg] == [2, -2, 1, -1]:
        M = _UUDD
    else:
        raise ValueError(f"data.target_loop_factor: {list(pdg)} has several colour structures; U_dl needs "
                         "the pool's colour-correlated Borns <pool>.cc_born.npy (tools/colour_born.py)")
    assert np.allclose(M.sum(1), 0), "colour conservation"
    return col, M


# colourless vector bosons: a q q~ Born into two of them exchanges a quark in the t and u channels
_VECTORS = {22, 23, 24}

# data.target_loop_factor_switch (Joaquin 2026-12-05, D838): each term times w = 1/(1 + (v/v0)^4), 1 near its own limit
# and 0 in the bulk, as the soft term; v0 = part 1's fit windows (analysis/loop_r/limits.py): pair and forward
# invariants |s_IJ|/s_hat < 0.2 (FWD_Y), Coulomb beta < 0.15 (coulomb_fit), Sudakov sqrt(s_hat) > 2 TeV, i.e.
# 4 m_t^2/s_hat < 4 * 173^2 / 2000^2 = 0.030 (sudakov_fit)
SW_Y, SW_BETA, SW_SUD = 0.2, 0.15, 4 * 173.0 ** 2 / 2000.0 ** 2
SW_TERMS = ("dl", "fwd", "coul", "sud")   # double log, forward, Coulomb, Sudakov


# electric charges in units of e, by |PDG| (antiparticles: the sign flips), for the exchange rule below
_CHARGE = {HEAVY: 2 / 3, 1: -1 / 3, 2: 2 / 3, 3: -1 / 3, 4: 2 / 3, 5: -1 / 3, 6: 2 / 3, 11: -1, 12: 0, 13: -1, 14: 0, 15: -1, 16: 0,
           21: 0, 22: 0, 23: 0, 24: 1, 25: 0}


def _charge(x):
    return _CHARGE[abs(int(x))] * (1 if int(x) > 0 else -1)


def exchange_casimir(pdg, f):
    """The Casimir of the one particle a 2->2 Born can exchange between beam 1 and final f (2: t side, 3: u side; the
    partner pair is beam 2 and the other final), plan loop_r step 22: C_A when each pair is one coloured parton going
    to itself (a gluon), C_F when each pair is a quark and a gluon or colourless vector (gamma, Z, W) whose charges
    differ by a quark's (a quark; u -> W+ yes, u -> W- no), 0 otherwise (colourless exchange only, or none). At
    leading power the one-loop Regge trajectory leaves exactly this times L^2 in V/B - U_dl (analysis/loop_r design
    of steps 21-23)."""
    g = 5 - f
    pairs = ((pdg[0], pdg[f]), (pdg[1], pdg[g]))
    if all(a == b and _massless_type(a) for a, b in pairs):
        return CA
    def quark(a, b):   # one quark and one gluon or colourless vector, their charges a quark's apart
        nq = sum(_massless_type(x) == "q" for x in (a, b))
        no = sum(_massless_type(x) == "g" or abs(int(x)) in _VECTORS for x in (a, b))
        return nq == 1 and no == 1 and round(abs(_charge(a) - _charge(b)) * 3) in (1, 2)
    if all(quark(a, b) for a, b in pairs):
        return CF
    return 0.0


def _part(parts, name, x):
    """x, also summed into parts[name] when a dict is given (loop_factor's per-term U, plan loop_r step 14)"""
    if parts is not None:
        parts[name] = parts.get(name, 0) + x
    return x


def _w(v, v0):
    return 1.0 / (1.0 + (v / v0) ** 4)


def cc_matrix(pdg, cc, cc_legs):   # pdg with HEAVY for a top: its legs kept too
    """(indices of the massless coloured legs, per-event <T_I.T_J>/B among them (N, n, n)) from a pool's
    colour-correlated Borns (tools/colour_born.py: cc (N, n_col, n_col) over the coloured legs cc_legs, massive ones
    too, in row order). Checked on input: colour conservation sum_J <T_I.T_J> = 0 and the Casimirs on the diagonal,
    per event; where loop_factor has a closed form, the sidecar must equal it."""
    cc = np.asarray(cc, np.float64)
    legs = [int(x) for x in cc_legs]
    assert legs == [i for i, p in enumerate(pdg) if abs(int(p)) in (1, 2, 3, 4, 5, 6, HEAVY, 21)], \
        f"data.target_loop_factor: cc_legs {legs} are not the coloured legs of {list(pdg)}"
    assert cc.ndim == 3 and cc.shape[1:] == (len(legs), len(legs)), f"cc of shape {cc.shape} for legs {legs}"
    cas = np.array([CA if abs(int(pdg[i])) == 21 else CF for i in legs])
    # 1e-8: the sidecar's own write bar is 1e-10 (tools/colour_born.py TOL)
    assert np.abs(cc.sum(-1)).max() < 1e-8, "data.target_loop_factor: cc_born violates colour conservation"
    assert np.abs(np.diagonal(cc, axis1=1, axis2=2) - cas).max() < 1e-8, "data.target_loop_factor: cc_born Casimirs"
    sel = [k for k, i in enumerate(legs) if _massless_type(pdg[i])]
    col = [legs[k] for k in sel]
    M = cc[:, sel][:, :, sel]
    if col != legs:   # a massive coloured leg: no closed form covers it (colour_born writes no comparison either)
        return col, M
    try:
        ccol, closed = colour_matrix(pdg)
    except (ValueError, AssertionError):   # no closed form (several colour structures, or two legs not a quark pair)
        return col, M
    assert ccol == col and np.abs(M - closed).max() < 1e-8, \
        f"data.target_loop_factor: cc_born of {list(pdg)} differs from loop_factor's closed form"
    return col, M


def _soft_never(pdg, g, p):
    """forward='amplitude' (plan loop_r step 27, A3): the q q~ g soft term is skipped where x_g = 2 p_g.P/s = 1 on every
    event by kinematics: the gluon incoming (any multiplicity), or a 2 -> 2 whose other final is massless"""
    if g < 2:
        return True
    if len(pdg) == 4:
        o = p[:, 5 - g]
        return bool(np.all(np.abs(_dot(o, o)) < 1e-6 * np.abs(_dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1]))))
    return False


def _Lside(p, s):
    """L = ln(s_hat / min(|t|, |u|)), t = (p1 - p3)^2, u = (p1 - p4)^2: the forward log of the side with the smaller one"""
    return np.log(s / np.minimum(*_tu(p)))


def _tu(p, pdg=(0,) * 4):
    """|t|, |u| of a 2 -> 2; to a heavy quark |t - m^2|, its propagator (2 p_1.p_3 on shell)"""
    m2 = [_dot(p[:, k], p[:, k]) for k in (2, 3) if abs(int(pdg[k])) == HEAVY]
    return [np.abs(_dot(p[:, 0] - p[:, k], p[:, 0] - p[:, k]) - (np.minimum(m2[0], m2[-1]) if m2 else 0.0)) for k in (2, 3)]


def _w_side(pdg, X):
    """a 2 -> 2 side whose Born is a W exchange: a W connects both pairs (each two quarks a charge unit apart) and no
    gluon Born exists (some quark flavour's net number differs in and out: u s -> c d's and d s~ -> c~ u's u side).
    Its colourless exchange leaves V/B - U_dl no forward double log (forward_synth amp_read, plan loop_r step 27 (i));
    u u~ -> d d~'s t side, which a W also connects, has the gluon Born and keeps the quark-pair term."""
    net = lambda xs: [sum(np.sign(int(x)) for x in xs if abs(int(x)) == f) for f in (*range(1, 7), HEAVY)]
    return net(pdg[:2]) != net(pdg[2:]) and all(
        _massless_type(a) == _massless_type(b) == "q" and round(abs(_charge(a) - _charge(b)) * 3) == 3
        for a, b in ((pdg[0], pdg[X]), (pdg[1], pdg[5 - X])))


def _pair_colour(pdg, X, M, col):
    """<T_1.T_X>/B of a 2 -> 2 side whose t channel carries a quark pair: read on both sides of it (the same on a Born; their mean where
    M is the colour of a Born with a parton on top); None where neither side is two quarks"""
    q = [M[:, col.index(a), col.index(b)] for a, b in ((0, X), (1, 5 - X)) if _massless_type(pdg[a]) == _massless_type(pdg[b]) == "q"]
    return sum(q) / len(q) if q else None


def _single_c0(pdg, X, C, M, col):
    """forward='published': the L coefficient of V/B on a forward side, L = ln(s_hat/|s_X|), from the published one-loop
    amplitudes (par:loopr_forward_single, analysis/loop_r/single_closed.py closed_b): a gluon or quark exchanged (C > 0),
    -sum gamma_I + n_g beta_0 (hep-ph/0109028, hep-ph/0201240; n_g = 2 less the colourless finals); a W between two quark
    lines, -sum gamma_I (the quark form factor); flavour exchange, 2 <T_1.T_X>/B (hep-ph/0010212, hep-ph/0201274)"""
    g = sum(GAM[_massless_type(x)] for x in pdg if _massless_type(x))
    if C > 0:
        return -g + (2 - sum(_massless_type(x) is None for x in pdg)) * GAM["g"]
    if _w_side(pdg, X):
        return -g
    c = _pair_colour(pdg, X, M, col)
    return 0.0 if c is None else 2 * c


def _emits_top(pdg, pair):
    """the quark a pair (a beam, a final) exchanges with the rest is a top: a b that turned into a W"""
    return sorted(abs(int(pdg[k])) for k in pair) == [5, 24]


def _yukawa(p, pdg):
    """forward='published': the logs of the top's Yukawa coupling, renormalised at the top's pole mass: an amplitude with n powers of
    it holds V/B = -3/2 C_F (d ln B/d ln y_t) ln(Q^2/m_t^2) (the on-shell mass counterterm, arXiv:1103.0621 eq. B.9: the running
    coupling at Q), d ln B/d ln y_t = 2 n where every diagram holds it. A Higgs beside t t~: one power each, Q^2 = s_hat. A b line that
    turns into a top and back through a W+ and a W-: two powers for the longitudinal pair, of the Born share r^2/4 : 1 to the transverse
    one, r = m_t^2/M_W^2 (Goldstone bosons; analysis/loop_r/design_step27.txt rev 16), Q^2 = |q^2 - m_t^2| of the top at each end of the line,
    and one more power per Higgs. None: no such coupling."""
    ids = [abs(int(x)) for x in pdg]
    if ids.count(HEAVY) == 2 and 24 not in ids:
        n = ids[2:].count(25)
        return -3 * CF * n * np.log(_dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1]) / MT_VP ** 2) if n else None
    b, w = [k for k, x in enumerate(ids) if x == 5], [k for k, x in enumerate(ids) if x == 24]
    if len(b) != 2 or len(w) != 2 or HEAVY in ids:
        return None
    P = p * np.where(np.arange(p.shape[1]) < 2, -1.0, 1.0)[None, :, None]
    ch = lambda k: _charge(pdg[k]) * (1 if k > 1 else -1)
    # as outgoing: b (-1/3) with W+ is a top line's end, b~ (+1/3) with W-
    ends = [_dot(P[:, i] + P[:, j], P[:, i] + P[:, j]) for i in b for j in w if ch(i) * ch(j) < 0]
    r = (MT_VP ** 2 / np.median(_dot(p[:, w[0]], p[:, w[0]]))) ** 2 / 4
    lq = sum(np.log(np.maximum(np.abs(q - MT_VP ** 2) / MT_VP ** 2, 1.0)) for q in ends) / 2
    return -3 / 2 * CF * (4 * r / (1 + r) + 2 * ids.count(25)) * lq


def _fwd_amplitude(p, pdg, s, col, M, singles=False):
    """forward='amplitude' (plan loop_r step 27, design rev 3, part A): on the side with the smaller |s_X| of a 2 -> 2
    (X = leg 3 on the t side, leg 4 on the u side), a_side L^2 with the amplitude's own forward coefficient of
    V/B - U_dl, closed forms only:
      a single particle exchanged (exchange_casimir C_x > 0): C_x, the one-loop Regge trajectory (C_A gluon, C_F quark),
        and -3 C_F L on q q~ -> two colourless vectors' quark-exchange side, as 'channel';
      nothing exchanged and legs 1 and X both massless quarks (the t channel carries a quark pair): C_F - <T_t^2>/2 =
        -<T_1.T_X>/B, T_t = T_1 + T_X (Kirschner-Lipatov's b_R = C_F - C_R/2 per t-channel representation, the one-loop
        remainder of the four-quark amplitudes in its operator form, arXiv:2610.40823 eqs. 10 and 62, at mu^2 = s_hat;
        on q q~ -> q' q~' it gives 7/6 and 1/3, on q g -> gamma q -1/6 as hep-ph/0201274 crossed), per event from the
        colour matrix or the pool's colour-correlated Borns;
      otherwise 0, also on a W-exchange side (_w_side).
    Massive finals (design rev 5-7, A4): every side term a L^2 + b L becomes a (L^2 - sum_i l_i^2) + b (L - sum_i l_i),
    l_i = ln(1 + M_i^2/|s_X|), M_i^2 = p_i^2 of the row's finals (0 for massless ones): Dixon-Kunszt-Signer
    hep-ph/9803250 (q q~ -> V V', V gamma) and Bern-Dixon-Kosower hep-ph/9708239 App. IV (q g -> q V quark forward);
    carried by topology to q q~ -> g V and q g -> q V's quark-exchange side. Not on a side whose exchanged quark is a
    top (b b~ -> W+ W-'s exchange side): no published form, today's massless term kept (a listed gap).
    singles (forward='published'): b of every side from _single_c0, in place of -3 C_F on two colourless vectors only."""
    t_, u_ = _tu(p, pdg)
    sX = np.minimum(t_, u_)
    Lf = np.log(s / sX)
    lm = [np.log1p((0.0 if abs(int(pdg[i])) == HEAVY else np.maximum(_dot(p[:, i], p[:, i]), 0.0)) / sX) for i in (2, 3)]
    L2, L1 = Lf ** 2 - lm[0] ** 2 - lm[1] ** 2, Lf - lm[0] - lm[1]
    top = not singles and abs(int(pdg[0])) == 5 and {abs(int(x)) for x in pdg[2:]} == {24}   # the b's SU(2) partner is exchanged
    out = np.zeros(len(p))
    vec = [_massless_type(x) for x in pdg[:2]] == ["q", "q"] and {abs(int(x)) for x in pdg[2:]} <= _VECTORS
    for X, on in ((2, t_ < u_), (3, ~(t_ < u_))):
        C = exchange_casimir(pdg, X)
        sq, ln = (Lf ** 2, Lf) if (top and C > 0) else (L2, L1)
        if singles and HEAVY not in np.abs(pdg) and _emits_top(pdg, (0, X)) and _emits_top(pdg, (1, 5 - X)):
            # the exchanged quark's own mass in its propagator and trajectory (hep-ph/0207169 eq. 1.3: finite for |t| << m^2)
            Q = [t_, u_][X - 2] + MT_VP ** 2
            lq = [np.log1p(np.maximum(_dot(p[:, i], p[:, i]), 0.0) / Q) for i in (2, 3)]
            sq, ln = np.log(s / Q) ** 2 - lq[0] ** 2 - lq[1] ** 2, np.log(s / Q) - lq[0] - lq[1]
        if C > 0:
            a = C * sq + (_single_c0(pdg, X, C, M, col) * ln if singles else
                          -3 * CF * ln if (vec and C == CF) else 0.0)
        elif (_pair_colour(pdg, X, M, col) is not None if singles else _massless_type(pdg[0]) == "q" and _massless_type(pdg[X]) == "q"
              and 0 in col and X in col) and not _w_side(pdg, X):
            a = -(_pair_colour(pdg, X, M, col) if singles else M[:, col.index(0), col.index(X)]) * sq + (_single_c0(pdg, X, C, M, col) * ln if singles else 0.0)
        elif singles:   # a W between two quark lines (no L^2), or no colour shared (0)
            a = _single_c0(pdg, X, C, M, col) * ln
        else:
            continue
        out = out + np.where(on, a, 0.0)
    return out


# m_t of the generated one-loop pools (param_card MT), the top loop's scale in _heavy_loop
MT_VP = 172.5
SOFT_X0 = 0.7      # forward='published': x_g's fade-out scale of a soft gluon (data.target_loop_factor_soft_x0's value in use)
# fade-out scales of the 2 -> 3 limits in units of the event's other invariants (limit_terms): where the coefficient of the
# published log in V/B has fallen to a half (design_step30.txt, draft 3), one number for every pair, one for every soft gluon
COLL_Y, SOFT_Y = 0.5, 4.0
GAP_PAIR = 0.3     # on step 28's placed 2 -> 3 high-energy points (design_step30.txt, draft 3)


def _vp(q2, m):
    """4 Re P(q^2/m^2), P(x) = int_0^1 z(1-z) ln|1 - z(1-z) x| dz: a quark of mass m's vacuum polarisation of one gluon of
    virtuality q^2 (time- or spacelike), subtracted at zero momentum (decoupling scheme), in V/B's units; 0 for
    |q^2| << m^2, (2/3) ln(|q^2|/m^2) - 10/9 for |q^2| >> m^2. Closed form of the standard one-loop function."""
    x = np.asarray(q2, np.float64) / m ** 2
    x = np.where(np.abs(x) < 1e-3, 1e-3, x)            # P(x) = -x/30 below: 1e-4 at most, the closed form cancels there
    a = 4.0 / x                                        # int = -5/18 - a/6 + (1 + a/2)/6 * r * ln|(1+r)/(1-r)|, r = sqrt(1-a)
    r = np.sqrt(np.abs(1 - a))
    g = np.where(a < 1, r * np.log(np.abs((1 + r) / np.where(r == 1, np.nan, 1 - r))), 2 * r * np.arctan(1 / np.maximum(r, 1e-300)))
    return 4 * (-5.0 / 18 - a / 6 + (1 + a / 2) / 6 * g)


def _octet(M, a, b):
    """the colour-octet share of the quark pair of columns a, b: (T_a + T_b)^2 = 2 C_F + 2 <T_a.T_b>/B is C_A for an
    octet, 0 for a singlet"""
    return np.clip((CF + M[:, a, b]) / (CA / 2), 0.0, 1.0)


def _heavy_loop(p, pdg, s, col, M, mb):
    """forward='published': the loop of every quark the pools' coupling decouples, at every scale: (n_g - n_ext)/2 times
    the vacuum polarisation of the exchanged gluon, n_g the power of g_s in the Born amplitude, n_ext its external gluons
    (each internal gluon propagator carries one, an external gluon's vertex takes one back: |q^2| >> m^2: n_g/3 ln from
    the coupling's decoupling less 1/3 ln per external gluon, hep-ph/0612149, arXiv:0704.3582). So +1 for two quark lines
    joined by a gluon, 0 with as many external gluons as couplings (q g, g g -> q q~, q q~ g ...), -1 for g g -> g g.
    q^2: the invariant mass of either quark line, over every pairing of the four quarks into two lines of conserved
    flavour, and t, u, s of g g -> g g, averaged with the propagators' 1/q^4; a pair that is a colour singlet has no gluon.
    The top always (_vp at MT_VP); mb > 0: a pool whose internal b is massive (loop_sm), 4 P(q^2/m_b^2) less the massless
    b's (2/3) ln(|q^2|/s) that the five-flavour single logs hold. None: no such gluon."""
    ty = [_massless_type(x) for x in pdg]
    qs, n_ext = [i for i, a in enumerate(ty) if a == "q"], ty.count("g")
    P = p * np.where(np.arange(p.shape[1]) < 2, -1.0, 1.0)[None, :, None]    # all outgoing
    q2 = lambda *k: _dot(P[:, list(k)].sum(1), P[:, list(k)].sum(1))
    props, n = [], 1.0        # n_g - n_ext = 2: every further external gluon brings its own coupling
    if len(qs) == 4:
        out = lambda i: int(pdg[i]) * (1 if i > 1 else -1)
        a, rest = qs[0], qs[1:]
        one = np.ones(len(p))
        octet = lambda i, j: _octet(M, col.index(i), col.index(j)) if i in col and j in col else one
        for b in rest:
            c, d = [k for k in rest if k != b]
            if out(a) == -out(b) and out(c) == -out(d):
                props += [(q2(a, b), octet(a, b)), (q2(c, d), octet(c, d))]
    elif n_ext == len(pdg):       # gluons only, any number: n_g = n_ext - 2
        props, n = [(q2(*k), 1.0) for k in itertools.combinations(range(n_ext), 2)], -1.0
    if not props:
        return None

    def loop(v):
        v = np.where(np.abs(v) < 1e-12 * s, 1e-12 * s, v)
        return _vp(v, MT_VP) + (_vp(v, mb) - 2.0 / 3 * np.log(np.abs(v) / s) if mb else 0.0)
    w = [1.0 / np.maximum(np.abs(v), 1e-12 * s) ** 2 for v, _ in props]
    return n * sum(k * o * loop(v) for k, (v, o) in zip(w, props)) / sum(w)


def _reduced_colour(C, e, f):
    """<T_i.T_j>/B of the Born without its soft gluon, per event, from the pool's own colour-correlated Born: C the hard
    legs' Casimirs, e (N, k, k) the eikonal factors s_ij/(s_iq s_jq), f (N, k) the share of the emission the dipoles of
    leg i carry, -2 <T_q.T_i>/(C_A B). Two and three legs: colour conservation fixes it. Four legs: colour conservation
    leaves two numbers, solved from sum_j <T_i.T_j> e_ij = f_i sum_(i<j) <T_i.T_j> e_ij (exact in the soft limit)."""
    n, k = len(e), len(C)

    def four(a, b):
        m, c = np.zeros((n, 4, 4)), -C[0] - a - b
        for (i, j), v in {(0, 1): a, (0, 2): b, (0, 3): c, (2, 3): a + (C[0] + C[1] - C[2] - C[3]) / 2,
                          (1, 3): b + (C[0] + C[2] - C[1] - C[3]) / 2, (1, 2): c + (C[0] + C[3] - C[1] - C[2]) / 2}.items():
            m[:, i, j] = m[:, j, i] = v
        return m
    if k == 4:
        e = e / e.max((1, 2), keepdims=True)

        def res(m):
            w = m * e
            return w.sum(2) - f * w.sum((1, 2))[:, None] / 2
        z, o = np.zeros(n), np.ones(n)
        r0 = res(four(z, z))
        A = np.stack([res(four(o, z)) - r0, res(four(z, o)) - r0], -1)
        ab = -np.einsum("nij,nj->ni", np.linalg.pinv(A, rcond=1e-6), r0)
        return four(ab[:, 0], ab[:, 1])
    m = np.zeros((n, k, k))
    for i in range(k):
        for j in range(k):
            if i != j:
                m[:, i, j] = -C[0] if k == 2 else (C[3 - i - j] - C[i] - C[j]) / 2
    return m


def _forward_red(p, pdg, col, M):
    """the forward term of the 2 -> 2 Born a soft or collinear limit of a 2 -> 3 leaves (legs p, not exactly on shell), at
    its own s_hat; 0 without a coloured leg"""
    P, p = p[:, 2] + p[:, 3], p.copy()
    # a soft leg left out leaves t read at beam 0 and at beam 1 apart: read at their mean, the same for both beams
    p[:, 0] -= (p[:, 0] + p[:, 1] - P) / 2
    p[:, 1] = P - p[:, 0]
    return _fwd_amplitude(p, pdg, np.maximum(np.abs(_dot(P, P)), 1e-300), col, M, singles=True) if len(col) else 0.0


def _soft_limit(p, pdg, s, col, M, g):
    """the logs V/B - U_dl keeps where the outgoing gluon g is soft, any Born (one-loop soft current, Catani-Grazzini
    hep-ph/0007142): -C_A/2 sum_(i<j) W_ij ln^2(s_hat s_ij/(s_iq s_jq)) / sum W_ij, W_ij = <T_i.T_j> s_ij/(s_iq s_jq) of the
    Born without g (_reduced_colour), less what U_dl already holds of it, plus the forward term of a 2 -> 2 Born left.
    On a q q~ g Born it is the 'soft' term of the older U's."""
    q, hard = col.index(g), [k for k in range(len(col)) if col[k] != g]
    inv = lambda i, j: np.abs(2 * _dot(p[:, col[i]], p[:, col[j]]))
    l2 = lambda i, j: np.log(inv(i, j) / s) ** 2
    e = np.zeros((len(p), len(hard), len(hard)))
    for a, i in enumerate(hard):
        for b, j in enumerate(hard):
            if a != b:
                e[:, a, b] = s * inv(i, j) / (inv(i, q) * inv(j, q))
    R = _reduced_colour([CAS[_massless_type(pdg[col[k]])] for k in hard], e, -2 * M[:, hard, q] / CA)
    W, le = R * e, np.log(np.where(e > 0, e, 1.0)) ** 2
    # sum W < 0 in the soft limit; away from it the solved colour can bring it to 0: the mean stays within the logs' range
    t = -CA / 2 * np.clip((W * le).sum((1, 2)) / np.minimum(W.sum((1, 2)), -1e-300), 0.0, le.max((1, 2)))
    for a, i in enumerate(hard):
        t = t - M[:, i, q] * l2(i, q)
        for b, j in enumerate(hard):
            if a < b:
                t = t - (M[:, i, j] - R[:, a, b]) * l2(i, j)
    if len(pdg) == 5:
        keep = [k for k in range(5) if k != g]
        t = t + _forward_red(p[:, keep], [pdg[k] for k in keep], [keep.index(col[k]) for k in hard], R)
    return t


def pair_v(p, pdg, i, j, s):
    """|(p_i +- p_j)^2|/s_hat of an outgoing or incoming pair, 2 p_i.p_j between massless legs"""
    d = 2 * _dot(p[:, i], p[:, j])
    m2 = sum(_dot(p[:, k], p[:, k]) * (abs(int(pdg[k])) in (23, 24)) for k in (i, j))
    return np.maximum(np.abs(d + (m2 if i > 1 else -m2)) / s, 1e-300)


def _coll_limit(p, pdg, s, col, M, i, j, E):
    """the logs V/B - U_dl keeps where the massless legs i < j are collinear, j outgoing (one-loop splitting amplitudes:
    hep-ph/9903515, hep-ph/9903516, arXiv:1112.4405), l = ln(s_hat/|s_ij|), P the parent:
    (C_P + C_i - C_j) [l ln|z_i| - ln^2|z_i|/2 where |z_i| < 1] + (i <-> j) + b l, less what U_dl holds beyond the U_dl of the Born with P in
    place of i, j ((C_P - C_i - C_j) l^2/2 is U_dl's own), plus that Born's forward term (2 -> 2). b is the bare splitting
    amplitude's single pole, gamma_P - gamma_i - gamma_j + beta_0 (the coupling's counterterm carries no s_ij): 0 except
    2 beta_0 - 3 C_F when P is a gluon and i, j are quarks. z: energy fractions; an incoming i crossed, z_i -> 1/x,
    z_j -> (1 - x)/x, x = 1 - E_j/E_i in the partonic frame, and the Born with P sits at x s_hat, whose own single logs are
    (-sum gamma + n_g beta_0) ln(1/x). On q q~ -> gamma V this is
    the published remainder's limit, C_F [L^2 - ln^2(1 + M^2/|t|)] (hep-ph/9803250). A photon is a colourless j;
    so is a Z or W far above its mass, at |s_ij| = |(p_i +- p_j)^2| and, incoming, with that paper's ln(1 + M^2/|t|). A quark pair has a gluon parent in its octet share
    (_octet) and where a Born can take the gluon in; its singlet share (a photon, Z or W parent) is the quark form
    factor at q^2 = s_ij, -3 C_F l beside U_dl. None: no such splitting."""
    ty = [_massless_type(x) or ("a" if abs(int(x)) in _VECTORS else None) for x in pdg]
    a, b = ty[i], ty[j]
    if _side_top(pdg, (i, j)):       # b -> W t: the parent is a top, no small invariant
        return None
    if None in (a, b) or (a, b) in (("a", "a"), ("a", "g"), ("g", "a")):
        return None
    ids = [abs(int(x)) for k, x in enumerate(pdg) if k not in (i, j)]
    net = lambda k: int(pdg[k]) * (1 if k > 1 else -1)     # as outgoing
    if "a" in (a, b) and 25 in ids and not ({23, 24, HEAVY} | set(range(11, 17))) & set(ids) and ty.count("q") < 4:
        return None      # the Higgs hangs on this Z or W: no Born without it
    if "a" in (a, b) and round(abs(_charge(net(i)) + _charge(net(j))) * 3) not in (1, 2):
        return None      # not a quark's charge: u -> d W+, never d~ W-
    dot = lambda q, k: np.abs(2 * _dot(q, p[:, k])) / s
    v = pair_v(p, pdg, i, j, s)
    l, oct, qq = -np.log(v), 1.0, a == b == "q"
    ch = _charge(net(i)) + _charge(net(j))
    if qq:
        if net(i) * net(j) > 0 or round(abs(ch) * 3) not in (0, 3):
            return None
        oct = _octet(M, col.index(i), col.index(j))
        # a gluon parent needs a Born to enter: another quark line, or nothing but gluons
        rest = [k for k in range(len(pdg)) if k not in (i, j)]
        if (net(i) != -net(j) or not (any(ty[k] == "q" for k in rest) or all(ty[k] == "g" for k in rest))) and oct.max() > 1e-6:
            return None
    par = "q" if "q" in (a, b) and not qq else "g"
    CP, Ci, Cj = CAS[par], CAS.get(a, 0.0), CAS.get(b, 0.0)
    if i < 2:
        x = np.maximum(1 - E[:, j] / E[:, i], v)      # |s_ij| << x s_hat in the limit; below it the weight is off
        Li = -l * np.log(x)
        lz = np.log(np.maximum(E[:, j] / E[:, i], 1e-300))          # 1 - x
        Lj = Li + l * lz - lz ** 2 / 2
        red = [par] + [ty[k] for k in range(len(pdg)) if k not in (i, j)]
        n_g = max(sum(k in ("q", "g") for k in red) - 2, 0)
        single, pP = (n_g * GAM["g"] - sum(GAM.get(k, 0.0) for k in red)) * -np.log(x), p[:, i] - p[:, j]
        if b == "a":
            lm = np.log1p(np.maximum(_dot(p[:, j], p[:, j]), 0.0) / (v * s)) if abs(int(pdg[j])) != 22 else 0.0
            single = single - CF * lm ** 2 + 3 * CF * lm
    else:
        zi, zj = np.log(E[:, i] / (E[:, i] + E[:, j])), np.log(E[:, j] / (E[:, i] + E[:, j]))
        Li, Lj, single, pP = l * zi - zi ** 2 / 2, l * zj - zj ** 2 / 2, 0.0, p[:, i] + p[:, j]
    split = (CP + Ci - Cj) * Li + (CP + Cj - Ci) * Lj + single + ((2 * GAM["g"] - 2 * GAM["q"]) * l if qq else 0.0)
    # U_dl beyond the reduced Born's: the pairs (i, k), (j, k) against (P, k)
    rest = 0.0
    for k in col:
        if k not in (i, j):
            lP = np.log(np.maximum(dot(pP, k), 1e-300)) ** 2
            for m in (i, j):
                if m in col:
                    rest = rest - M[:, col.index(m), col.index(k)] * (np.log(dot(p[:, m], k)) ** 2 - lP)
    out = rest + (oct * split - (1 - oct) * 3 * CF * l if qq else split)
    if len(pdg) != 5:
        return out
    # the 2 -> 2 Born with P in place of i, j: its colour, <T_P.T_k> = <T_i.T_k> + <T_j.T_k>, and forward term
    keep, q, kind = [k for k in range(5) if k != j], p.copy(), [int(k) for k in pdg]
    q[:, i] = pP
    kind[i] = (24 * int(round(ch)) or 22) * (1 if i > 1 else -1) if qq and oct.max() < 1e-6 else 21 if par == "g" else \
        int(pdg[i]) if a == "q" else int(pdg[j]) * (1 if i > 1 else -1)
    if 24 in (abs(int(pdg[i])), abs(int(pdg[j]))):       # u <-> d, c <-> s
        kind[i] = int(np.sign(kind[i])) * {1: 2, 2: 1, 3: 4, 4: 3}[abs(kind[i])]
    cr = [k for k in keep if _massless_type(kind[k])]
    of = lambda k: [col.index(u) for u in ((i, j) if k == i else (k,)) if u in col]
    R = np.zeros((len(p), len(cr), len(cr)))
    for x_, k in enumerate(cr):
        for y_, m in enumerate(cr):
            R[:, x_, y_] = CAS[_massless_type(kind[k])] if k == m else sum(M[:, u, w] for u in of(k) for w in of(m))
    return out + _forward_red(q[:, keep], [kind[k] for k in keep], [keep.index(k) for k in cr], R)


def _side_top(pdg, side):
    """what a side gives off is a top: a net b quark and an odd number of W's, no top leg of its own"""
    ids = [abs(int(pdg[k])) for k in side]
    return HEAVY not in ids and ids.count(5) % 2 == 1 and ids.count(24) % 2 == 1


def _gap_limits(p, pdg, s, col, M, inv):
    """the logs V/B - U_dl keeps in the high-energy limit of a 2 -> 3 (or more): one gluon or quark exchanged across a gap
    between beam 0 with the finals A and beam 1 with the rest, for every A: [(A, y, term)]. The exchanged particle
    Reggeises with a trajectory without finite part at mu^2 = |t| (Fadin-Lipatov; the quark: hep-ph/0601117), so V/B at mu^2 =
    |t| does not grow with s_hat and the poles alone carry it to mu^2 = s_hat: -1/2 sum <T_I.T_J>/B ln^2(|t|/s_IJ) over the
    pairs across the gap plus (n_g beta_0 - sum gamma) ln(s_hat/|t|). On a 2 -> 2 it is _fwd_amplitude's C_X L^2 + b L. y =
    the largest of |t|, the masses and the invariants on either side over the smallest across. A neutral exchange counts
    by the colour-octet share of the Born (sum of <T_I.T_J> across over -C_A); a side changes flavour only by its own W or
    lepton pair. Beams coloured; no gap for a W or an exchanged quark pair."""
    n, out = len(pdg), []
    if 0 not in col or 1 not in col:
        return out
    gam, of = sum(GAM[_massless_type(pdg[k])] for k in col), lambda i, j: inv[min(i, j), max(i, j)]

    def emits(side):
        """(quark number, 3 x charge) of what the side gives off, None where one gluon or quark cannot be it"""
        num = lambda ids: sum((1 if k > 1 else -1) * int(np.sign(pdg[k])) for k in side if abs(int(pdg[k])) in ids)
        fl = (*range(1, 6), HEAVY)
        quark, ch = num(fl), round(3 * sum((1 if k > 1 else -1) * _charge(pdg[k]) for k in side))
        net = sum(abs(num([f])) for f in fl)
        if any(num(f) for f in ((11, 12), (13, 14), (15, 16))):
            return None
        if not any(_massless_type(pdg[k]) == "q" for k in side) and any(_massless_type(pdg[k]) is None for k in side):
            return None      # a gluon turns into a colourless particle only through a quark
        if quark == 0 and ch == 0 and (net == 0 or net == 2 and any(abs(int(pdg[k])) in (24, 12, 14, 16) for k in side)):
            return 0, 0
        # a massless quark does not end on a Higgs alone
        return (quark, ch) if abs(quark) == net == 1 and abs(ch) in (1, 2) and any(pdg[k] != 25 for k in side[1:]) else None
    # a quark's exchange leaves the colour across the gap a triplet, up to a power of the gap: where the Born's is not, no limit
    triplet = lambda quark, C: 1 + ((C - CF) / 0.1) ** 2 if quark else 1.0
    for r in range(1, n - 2):
        for A in itertools.combinations(range(2, n), r):
            sides = (0,) + A, (1,) + tuple(k for k in range(2, n) if k not in A)
            quark = [emits(side) for side in sides]
            if None in quark or quark[0][0] != -quark[1][0]:
                continue
            quark = quark[0][0]
            cross = [(i, j) for i in sides[0] for j in sides[1]]
            c = [(i, j) for i, j in cross if i in col and j in col]
            C = -sum(M[:, col.index(i), col.index(j)] for i, j in c)
            P = p[:, 0] - p[:, list(A)].sum(1)
            top = quark and all(_side_top(pdg, side) or [abs(int(pdg[k])) for k in side].count(HEAVY) == 1 for side in sides)
            m2 = MT_VP ** 2 if top else 0.0
            t = np.maximum(np.abs(_dot(P, P) - m2) / s, 1e-300)
            y = np.max([t] + [np.abs(_dot(p[:, k], p[:, k])) / s for k in range(2, n)]
                       + [of(i, j) for side in sides for i, j in itertools.combinations(side, 2)], 0) / np.min([of(i, j) for i, j in cross], 0)
            y = y * triplet(quark, C)
            n_g = len(col) - 2 - (0 if quark else 2 * (1 - np.clip(C / CA, 0, 1)))
            term = -sum(M[:, col.index(i), col.index(j)] * np.log(t / of(i, j)) ** 2 for i, j in c)
            out.append((A, y, term - (n_g * GAM["g"] - gam) * np.log(t)))
    if n != 5:       # shortcut: two gaps on 2 -> 3 only; more finals can have more
        return out
    # two gaps, a with beam 0, b with beam 1, c alone between them: each gap's trajectory at its own t (every exchange
    # Reggeises: hep-ph/0601117, hep-ph/9810215, 1109.3581), 2 C_k ln(m_T^2/|t_k|) ln(s_k/sqrt(m_T^2 |t_k|)) at mu^2 = m_T^2 of c, and
    # the poles from there to s_hat. Logs of |t_1|/|t_2| alone, which no s-type invariant multiplies, are left out
    T = lambda i, j: M[:, col.index(i), col.index(j)] if i in col and j in col else 0.0
    for a, c, b in itertools.permutations(range(2, 5)):
        ex = emits((0, a)), emits((1, b))
        if None in ex or (ex[0][0] == ex[1][0] == 0 and _massless_type(pdg[c]) != "g"):    # two gluons meet on a gluon only
            continue
        mt2 = of(0, c) * of(1, c)
        t = [np.maximum(np.abs(_dot(q, q)) / s, 1e-300) for q in (p[:, 0] - p[:, a], p[:, 1] - p[:, b])]
        far = [list(itertools.product(x, z)) for x, z in (((0, a), (c, b, 1)), ((0, a, c), (b, 1)))]
        C = [-sum(T(i, j) for i, j in f) for f in far]
        y = np.max(t + [mt2] + [np.abs(_dot(p[:, k], p[:, k])) / s for k in (2, 3, 4)], 0) / np.minimum(of(a, c), of(b, c))
        y = y * triplet(ex[0][0], C[0]) * triplet(ex[1][0], C[1])
        n_g = len(col) - 2 - sum(0 if q[0] else 2 * (1 - np.clip(k / CA, 0, 1)) for q, k in zip(ex, C))
        term = -sum(T(i, j) * np.log(mt2 / of(i, j)) ** 2 for i, j in {*far[0], *far[1]})
        for k, v, w in zip(C, t, (of(a, c), of(b, c))):
            term = term + 2 * k * np.log(mt2 / v) * np.log(w / np.sqrt(mt2 * v))
        out.append(((a, c, b), y, term - (n_g * GAM["g"] - gam) * np.log(mt2)))
    return out


def limit_terms(p, pdg, s, col, M, x0=SOFT_X0):
    """forward='published': every soft, collinear and (2 -> 3) high-energy limit of a Born: [(name, i, j, v, v0, term)], v its variable (x_g =
    2 p_g.P/s_hat of a soft gluon, i = j = g; |s_ij|/s_hat of a pair), v0 the scale it fades out at, term unweighted
    (_soft_limit, _coll_limit; 'gap', i the finals with beam 0: _gap_limits, v = y, v0 = SW_Y). loop_factor adds each times _w(v, v0), shared between them by (v0/v)^2, so each limit takes
    its own form; the gaps share what the soft and collinear terms leave (these carry the forward log of the Born left). The published forms hold under strong ordering, so v0 is set by the event's other invariants: COLL_Y times
    the smallest other |s_kl| for a pair (a soft gluon at a wide angle has a small |s_ij| and is not collinear), SOFT_Y
    times the smallest |s_kl| of the hard legs for a soft gluon. 2 -> 2: the soft gluon only, v0 = x0 (the pairs' limits
    are the forward ones). Exact at every scale, no limit: a colour-singlet quark pair of a four-quark Born whose other
    finals are Higgses is one electroweak current's vertex, the quark form factor ('ff', v = 0)."""
    n, terms, P = len(pdg), [], p[:, 0] + p[:, 1]
    E = _dot(p, P[:, None]) / np.sqrt(s)[:, None]
    inv = {(i, j): np.maximum(np.abs(2 * _dot(p[:, i], p[:, j])) / s, 1e-300) for i in range(n) for j in range(i + 1, n)}
    low = lambda drop: np.min([v for k, v in inv.items() if not drop(k)], 0)
    for g in col:
        # shortcut: a soft gluon off at most four hard coloured legs (_reduced_colour); off more, U_dl alone
        if g > 1 and 2 < len(col) < 6 and _massless_type(pdg[g]) == "g" and not _soft_never(pdg, g, p):
            v0 = x0 if n == 4 else SOFT_Y * low(lambda k: g in k)
            terms.append(("soft", g, g, 2 * _dot(p[:, g], P) / s, v0, _soft_limit(p, pdg, s, col, M, g)))
    # a soft outgoing quark of a q q~ g Born, at any angle: the Born grows like 1/s_qg there, and the splitting's log l ln z
    # stays with z the soft quark's invariant with the other quark: (C_A - 2 C_F) ln y_qq~ ln y_qg (in the one-loop q q~ g amplitude,
    # Ellis-Ross-Terrano). shortcut: three coloured legs; with more the colour of the emitters mixes, no published form in use
    ty3 = [_massless_type(pdg[k]) for k in col]
    if n > 4 and sorted(ty3) == ["g", "q", "q"]:
        g = col[ty3.index("g")]
        for k in col:
            if k > 1 and k != g and abs(int(pdg[k])) != HEAVY:
                o = [m for m in col if m not in (k, g)][0]
                f = lambda a, b: np.log(inv[min(a, b), max(a, b)])
                t = (CA - 2 * CF) * f(k, o) * f(k, g)
                if n == 5:      # and the forward term of the q q~ Born left, the gluon turned into the quark
                    keep, q, kind = [m for m in range(5) if m != k], p.copy(), [int(m) for m in pdg]
                    q[:, g], kind[g] = p[:, g] + (p[:, k] if g > 1 else -p[:, k]), kind[k] if g > 1 else -kind[k]
                    t = t + _forward_red(q[:, keep], [kind[m] for m in keep], sorted((keep.index(o), keep.index(g))),
                                         np.broadcast_to(np.array([[CF, -CF], [-CF, CF]]), (len(p), 2, 2)))
                terms.append(("softq", k, k, 2 * _dot(p[:, k], P) / s, SOFT_Y * low(lambda m: k in m), t))
    currents = [_massless_type(x) for x in pdg].count("q") == 4 and all(_massless_type(x) == "q" or int(x) == 25 for x in pdg)
    for i, j in inv if n > 4 and len(col) else ():
        t = _coll_limit(p, pdg, s, col, M, i, j, E) if j > 1 else None
        if t is not None and currents and _octet(M, col.index(i), col.index(j)).max() < 1e-6:
            terms.append(("ff", i, j, 0.0, 1.0, -3 * CF * -np.log(inv[i, j])))
        elif t is not None:
            terms.append(("coll", i, j, pair_v(p, pdg, i, j, s), COLL_Y * low(lambda k: k == (i, j)), t))
    if n > 4:
        gaps = _gap_limits(p, pdg, s, col, M, inv)
        two = 1 - np.max([_w(y, SW_Y) for A, y, _ in gaps if len(A) == 3] or [0 * s], 0)     # two gaps hold both gaps' logs
        gaps = [("gap", A, None, y, SW_Y * (1.0 if len(A) == 3 else np.maximum(two, 1e-6)), t) for A, y, t in gaps]
        if gaps:     # inside a gap a pair takes over only when it is ordered GAP_PAIR times more strongly
            g = np.max([_w(k[3], k[4]) for k in gaps], 0)
            terms = [k[:4] + (k[4] * (1 - g + g * GAP_PAIR),) + k[5:] if k[0] != "ff" else k for k in terms] + gaps
    return terms


def published_version():
    """The identity of forward='published''s U, as amp_version's; pinned in tests/test_loop_factor.py: the formula never
    changes under this name (a new U is a new name), so every checkpoint evaluates with the U it was trained on."""
    return amp_version("published")


def amp_version(forward="amplitude"):
    """The identity of forward='amplitude''s U (stored in the frozen stats as 'amplitude@<id>', refused on mismatch by
    experiment.check_frozen_target_over_born): U_amp itself on fixed synthetic 2 -> 2 probe rows (as u2_version does for
    U2), so every function, constant and gate it reads counts and a comment edit does not. Processes: each branch of
    _fwd_amplitude (quark pair, Regge C_F / C_A, W side, massive V V, the top-exchange gate), the soft skip and the soft term kept."""
    import hashlib
    E = 250.0
    c = np.array([0.999, 0.9, 0.3, -0.5, -0.95])
    vals = []
    for pdg, m in (([2, -2, 1, -1], 0.0), ([2, 21, 22, 2], 0.0), ([2, 3, 4, 1], 0.0), ([2, -2, 23, 23], 91.19),
                   ([2, -2, 21, 23], 91.19), ([2, -2, 21, 22], 0.0), ([21, 2, 21, 2], 0.0), ([2, 21, 2, 23], 91.19),
                   ([5, -5, 24, -24], 80.4)) + ((([2, -2, 6, -6], 172.5), ([21, 21, 6, -6], 172.5))
                                                if forward == "published" else ()):   # the top-exchange gate (A4 kept off there)
        m3, m4 = (0.0, m) if 21 in pdg[2:] or 2 in pdg[2:] else (m, m)
        k3 = (4 * E * E + m3 ** 2 - m4 ** 2) / (4 * E)
        P = np.sqrt(k3 ** 2 - m3 ** 2)
        sn = np.sqrt(1 - c ** 2)
        p = np.array([[E, 0, 0, E, E, 0, 0, -E, k3, P * a, 0, P * b, 2 * E - k3, -P * a, 0, -P * b] for a, b in zip(sn, c)])
        cc, legs = None, None
        # several colour structures: a fixed matrix with the Casimirs and colour conservation as the sidecar
        M = {(2, 3, 4, 1): [[CF, 1 / 6, -7 / 6, -1 / 3], [1 / 6, CF, -1 / 3, -7 / 6], [-7 / 6, -1 / 3, CF, 1 / 6],
                            [-1 / 3, -7 / 6, 1 / 6, CF]],
             (21, 2, 21, 2): [[CA, -1, -1, -1], [-1, CF, -1, 2 / 3], [-1, -1, CA, -1], [-1, 2 / 3, -1, CF]]}.get(tuple(pdg))
        if M is not None:
            cc, legs = np.broadcast_to(np.array(M), (len(c), 4, 4)), [0, 1, 2, 3]
        parts = {}   # each signed term of U (what the targets subtract or fit), never only K = sqrt(1 + U^2)
        loop_factor(p, np.tile(pdg, (len(c), 1)), soft_x0=0.7, forward=forward, cc=cc, cc_legs=legs, parts=parts)
        for k in sorted(parts):
            vals.append(k)
            vals += [f"{v:.8g}" for v in np.broadcast_to(np.asarray(parts[k], np.float64), (len(c),))]
    if forward == "published":   # five legs: the splitting terms, final-final and initial-final, with the soft term
        r = np.random.default_rng(0)
        d = r.normal(size=(5, 3, 3))
        d[:, 2] = -d[:, 0] - d[:, 1]
        k = np.concatenate([np.linalg.norm(d, axis=-1, keepdims=True), d], -1)
        h = k[:, :, 0].sum(1) / 2
        z = np.zeros_like(h)
        p5 = np.concatenate([np.stack([np.stack([h, z, z, h], -1), np.stack([h, z, z, -h], -1)], 1), k], 1)
        one_gluon = np.array(_UUDD)[[0, 2, 1, 3]][:, [0, 2, 1, 3]]        # u d~ -> u d~ + photon through one gluon
        for pdg, mb in (([-11, 11, 2, -2, 21], 0.0), ([2, -2, 22, 22, 21], 0.0), ([2, 21, 22, 22, 2], 0.0),
                        ([2, -1, 2, -1, 22], 4.7), ([2, -2, 1, -1, 25], 0.0)):
            parts, cc, legs = {}, None, None
            if len([x for x in pdg if _massless_type(x)]) == 4:
                cc, legs = np.broadcast_to(one_gluon if mb else np.kron(np.eye(2), [[CF, -CF], [-CF, CF]]), (5, 4, 4)), [0, 1, 2, 3]
            loop_factor(p5.reshape(5, -1), np.tile(pdg, (5, 1)), soft_x0=0.7, forward=forward, parts=parts, cc=cc, cc_legs=legs, mb=mb)
            for n in sorted(parts):
                vals += [n] + [f"{v:.8g}" for v in np.broadcast_to(np.asarray(parts[n], np.float64), (5,))]
        # two gaps (finals ordered in rapidity, a quark across each), a t t~ pair with a gluon or a Higgs, a Z beside a quark pair, a single top with a massive b
        y, kt = np.array([3.0, 0, -3]), np.array([[50.0, 0], [-20, 40], [-30, -40]])
        pt = np.linalg.norm(kt, axis=1)
        f = np.stack([pt * np.cosh(y), kt[:, 0], kt[:, 1], pt * np.sinh(y)], 1)
        a, b = (f[:, 0] + f[:, 3]).sum() / 2, (f[:, 0] - f[:, 3]).sum() / 2
        rows = [([2, -2, 22, 22, 21], np.r_[[[a, 0, 0, a], [b, 0, 0, -b]], f[[0, 1, 2]]])]
        E, d = 2000.0, np.array([[0.6, 0, 0.8], [-0.5, 0.3, -0.7], [-0.1, -0.3, -0.1]])
        for pdg, m, q in (([-11, 11, 6, -6, 21], (172.5, 172.5, 0.0), E * d), ([-11, 11, 6, -6, 25], (172.5, 172.5, 125.0), E * d),
                          ([-11, 11, 2, -2, 23], (0.0, 0.0, 91.188), E * d), ([2, -1, 6, -5], (172.5, 4.7), E * np.array([d[0], -d[0]]))):
            k = np.c_[np.sqrt((q ** 2).sum(1) + np.square(m)), q]
            h = k[:, 0].sum() / 2
            rows.append((pdg, np.r_[[[h, 0, 0, h], [h, 0, 0, -h]], k]))
        for pdg, p in rows:
            sing = dict(cc=np.kron(np.eye(2), [[CF, -CF], [-CF, CF]])[None], cc_legs=[0, 1, 2, 3]) if len(pdg) == 4 else {}
            parts = {}
            loop_factor(p.reshape(1, -1), [pdg], soft_x0=0.7, forward=forward, parts=parts, mb=4.7 if sing else 0.0, **sing)
            for n in sorted(parts):
                vals += [n, f"{float(np.ravel(parts[n])[0]):.8g}"]
    # shortcut: 8 significant digits absorb CPU float noise; a value sitting on a rounding edge would flip the id
    return hashlib.sha1(" ".join(vals).encode()).hexdigest()[:12]


def loop_factor(particles, pdg_ids, soft_x0=None, forward=False, cc=None, cc_legs=None, switched=False, parts=None,
                single_logs=False, mb=0.0):
    """K = sqrt(1 + U^2) per event; particles (N, 4n) flat four-momenta, incoming legs first; pdg_ids (N, n), one
    process per pool (the colour matrix is read from the first row). soft_x0 (data.target_loop_factor_soft_x0): for a
    q q~ g Born, add the one-loop soft current's cross term (Catani-Grazzini, hep-ph/0007142), the part of the soft
    double log the I-operator lacks, -C_A (l_ig l_jg - l_ig l_ij - l_jg l_ij + l_ij^2), switched on only where the
    gluon is soft: weight w = 1 / (1 + (x_g/soft_x0)^4), x_g = 2 p_g.P/s_hat (Joaquin 2026-12-05: "Why wouldn't be
    able to add the factor when it matters and not when it doesn't?"). Away from the soft limit the term is invalid
    (part 1: it widens V/B - U against x_g and y_min), so w -> 0 there.
    forward (data.target_loop_factor_forward, plan loop_r step 4): the high-energy forward limit's double logs, read on
    our pools against their published one-loop limits (analysis/loop_r/data/limits.json @7429a9f1e): q q~ -> two
    colourless vector bosons (quark exchange), U += C_F (L^2 - 3L), L = ln(s_hat/min(|t|,|u|)) (L^2: fitted 1.27-1.40
    against C_F; L: fitted -2.7 to -3.4 against -4, the Z mass;
    hep-ph/0201274, hep-ph/0201240); u u~ -> d d~, U += (7/6) ln^2(s_hat/|t|), the excess of V/B - U_dl over the
    t-side limit (fitted 1.12-1.25; hep-ph/0010212).
    forward='channel' (plan loop_r step 22; True stays today's term, which every finished V/B - U run used): on the
    side with the smaller |s_X|, U += C_X ln^2(s_hat/|s_X|), C_X = exchange_casimir (the one-loop Regge trajectory of
    the particle the Born exchanges there: C_A, C_F or 0), today's -3 C_F L on q q~ -> two colourless vectors where
    C_X = C_F, and the 7/6 term on every q q~ -> q' q~' on the side of the quark's fermion line.
    cc, cc_legs (plan loop_r step 8): the pool's colour-correlated Borns, row-aligned (experiment._cc_born_of_pool):
    U_dl takes <T_I.T_J>/B per event from them (cc_matrix), which a Born with several colour structures needs; where
    the closed form exists the two must agree.
    forward='amplitude' (plan loop_r step 27, part A; 'amplitude@<id>' as stored in frozen stats): the forward term of
    each side from the amplitude's own closed-form limit (_fwd_amplitude), and the soft term skipped where the gluon
    cannot be soft (_soft_never); True and 'channel' unchanged.
    forward='published' (plan loop_r step 30; Joaquin 2026-12-23, D966: "I asked you to build U out of known general
    results"): 'amplitude' plus every published general log it lacks, listed with its source in loop_known.py: the forward
    single logs (_single_c0), the soft gluon off any Born, the splittings and the 2 -> 3 high-energy gaps (limit_terms),
    the heavy pair's mass log (sud1) and the heavy quarks' vacuum polarisation (vp, _heavy_loop). Logs and powers only.
    mb: the internal b mass of the pool's generator model in GeV, 0 when massless (vp only).
    switched (data.target_loop_factor_switch): the double-log, forward, Coulomb and Sudakov terms each weighted by _w
    of their own limit variable (SW_Y, SW_BETA, SW_SUD above); True switches all four, a collection of names from
    SW_TERMS only those (the per-term mix, plan loop_r step 14).
    single_logs (data.target_loop_factor_single_logs): add U_sl, the I-operator's single logs, on the pairs of U_dl
    (switched with them).
    parts: a dict that receives each term of U (dl, sl, soft, fwd, coul, sud) per event."""
    p = np.asarray(particles, np.float64).reshape(len(particles), -1, 4)
    pdg = np.asarray(pdg_ids)
    assert (pdg == pdg[0]).all(), "data.target_loop_factor: one process per pool"
    pdg = pdg[0]
    s = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    U = np.zeros(len(p))
    L = lambda I, J: np.log(s / np.abs(2 * _dot(p[:, I], p[:, J])))
    one = np.ones(len(p))
    on = set(SW_TERMS) if switched is True else set(switched or ())
    assert on <= set(SW_TERMS), f"loop_factor: switched {sorted(on)} names terms outside {SW_TERMS}"
    W = lambda v, v0, term: _w(v, v0) if term in on else one
    top = 6 in pdg and -6 in pdg
    pub = isinstance(forward, str) and forward.split("@")[0] == "published"
    if pub:
        assert not (switched or single_logs), "loop_factor: 'published' takes neither switched nor single_logs"
        pdg = np.where(np.abs(pdg) == 6, np.sign(pdg) * HEAVY, pdg)
        top = False
    heavy = [i for i in range(len(pdg)) if abs(int(pdg[i])) == HEAVY]
    col, M = ([], None) if top else (_heavy_matrix(pdg, p) if heavy else (_heavy_matrix(pdg, p) if pub else colour_matrix(pdg))) if cc is None else cc_matrix(pdg, cc, cc_legs)
    if M is not None and M.ndim == 3:
        assert len(M) == len(p), f"data.target_loop_factor: cc_born has {len(M)} rows, the pool {len(p)}"
    else:
        M = None if M is None else np.broadcast_to(M, (len(p),) + M.shape)
    # shortcut: with a top pair only q q~ / g g / colourless beams -> t t~ (+ colourless), whose massless pair log
    # ln(s_hat/s_12) is 0; a top pair with massless coloured finals needs massive colour correlations, refused
    assert not top or all(_massless_type(x) is None for x in pdg[2:]), \
        f"data.target_loop_factor: {list(pdg)} has a top pair and massless coloured finals"
    for a, I in enumerate(col):
        for b, J in enumerate(col):
            if a != b:
                U += _part(parts, "dl", M[:, a, b] * L(I, J) ** 2 / 2 * W(np.exp(-L(I, J)), SW_Y, "dl"))
                if single_logs:
                    t = _massless_type(pdg[I])
                    U += _part(parts, "sl", M[:, a, b] * GAM[t] / CAS[t] * L(I, J) * W(np.exp(-L(I, J)), SW_Y, "dl"))
    ty = [_massless_type(pdg[i]) for i in col]
    amp = pub or isinstance(forward, str) and forward.split("@")[0] == "amplitude"
    if amp and "@" in forward:
        assert forward.split("@")[1] == amp_version(forward.split("@")[0]), (
            f"loop_factor: forward={forward!r} was fitted under another U than this code's {amp_version(forward.split('@')[0])}")
    if pub and M is not None:
        lim = limit_terms(p, pdg, s, col, M, SOFT_X0 if soft_x0 is None else soft_x0)
        near = 1.0
        for group in (("soft", "coll", "softq"), ("gap",)):
            g = [k for k in lim if k[0] in group]
            for name, _, _, v, v0, t in g:
                U += _part(parts, name, near * t * _w(v, v0) / sum((v * k[4] / (v0 * k[3])) ** 2 for k in g))
            near = 1.0 - np.max([_w(k[3], k[4]) for k in g], 0) if g else 1.0
        for k in lim:
            if k[0] == "ff":
                U += _part(parts, "ff", k[5])
    elif soft_x0 is not None and sorted(ty) == ["g", "q", "q"] and not (amp and _soft_never(pdg, col[ty.index("g")], p)):
        g = col[ty.index("g")]
        i, j = [k for k in col if k != g]
        li, lj, lij = L(i, g), L(j, g), L(i, j)
        xg = 2 * _dot(p[:, g], p[:, 0] + p[:, 1]) / s
        U += _part(parts, "soft", -CA * (li * lj - li * lij - lj * lij + lij ** 2) / (1 + (xg / soft_x0) ** 4))
    if pub:
        t = _heavy_loop(p, pdg, s, col, M, mb)
        if t is not None:
            U += _part(parts, "vp", t)
    assert forward in (False, True, "channel") or amp, f"loop_factor: forward={forward!r} (False, True, 'channel', 'amplitude', 'published')"
    if amp and len(pdg) == 4 and not top:
        U += _part(parts, "fwd", _fwd_amplitude(p, pdg, s, col, M, singles=pub) * W(np.exp(-_Lside(p, s)), SW_Y, "fwd"))
    elif forward == "channel" and len(pdg) == 4 and not top:
        t_ = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
        u_ = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
        Ct, Cu = exchange_casimir(pdg, 2), exchange_casimir(pdg, 3)
        Lf = np.log(s / np.minimum(t_, u_))
        C = np.where(t_ < u_, Ct, Cu)
        fw = C * Lf ** 2
        if [_massless_type(x) for x in pdg[:2]] == ["q", "q"] and {abs(int(x)) for x in pdg[2:]} <= _VECTORS:
            fw = fw - 3 * np.where(C == CF, CF, 0.0) * Lf   # today's single log, on a quark-exchange side only
        U += _part(parts, "fwd", fw * W(np.exp(-Lf), SW_Y, "fwd"))
        ty = [_massless_type(x) for x in pdg]
        if ty == ["q"] * 4 and abs(pdg[0]) == abs(pdg[1]) and abs(pdg[2]) == abs(pdg[3]) and abs(pdg[0]) != abs(pdg[2]) \
                and pdg[0] == -pdg[1] and pdg[2] == -pdg[3]:
            # q q~ -> q' q~' (s-channel gluon): the measured 7/6 L^2 on the side pairing the incoming and outgoing
            # quark (today's u u~ -> d d~ term, any flavours and beam order)
            f = 2 + [int(x) > 0 for x in pdg[2:]].index(True)
            side = f if pdg[0] > 0 else 5 - f
            v = t_ if side == 2 else u_
            U += _part(parts, "fwd", 7.0 / 6.0 * np.log(s / v) ** 2 * W(v / s, SW_Y, "fwd"))
    elif forward and len(pdg) == 4 and not top:
        t_ = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
        u_ = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
        if [_massless_type(x) for x in pdg[:2]] == ["q", "q"] and {abs(int(x)) for x in pdg[2:]} <= _VECTORS:
            Lf = np.log(s / np.minimum(t_, u_))
            U += _part(parts, "fwd", CF * (Lf ** 2 - 3 * Lf) * W(np.exp(-Lf), SW_Y, "fwd"))   # the massless limit; on u u~ -> Z Z the fitted single log is -2.7 to -3.4 against -4
        elif [int(x) for x in pdg] == [2, -2, 1, -1]:
            # shortcut: the t side only (the u side's limit was measured, 0.32-0.51, not read from a paper)
            U += _part(parts, "fwd", 7.0 / 6.0 * np.log(s / t_) ** 2 * W(t_ / s, SW_Y, "fwd"))
    if top:
        t, tb = p[:, list(pdg).index(6)], p[:, list(pdg).index(-6)]
        m2 = _dot(t, t)
        shat = _dot(t + tb, t + tb)
        beta = np.sqrt(np.clip(1 - 4 * m2 / shat, 0, None))
        assert (beta > 0).all(), "a top pair at threshold (beta = 0): U_C is infinite"
        beams = [_massless_type(x) for x in pdg[:2]]
        ini = "gg" if beams == ["g", "g"] else "qq" if beams == ["q", "q"] else "none" if beams == [None, None] else None
        assert ini is not None, f"data.target_loop_factor: no threshold colour fraction for the beams {list(pdg[:2])}"
        U += _part(parts, "coul", COULOMB[ini] * np.pi ** 2 / beta * W(beta, SW_BETA, "coul"))   # COULOMB holds -<T_t.T_tbar>
        U += _part(parts, "sud", CF * np.log(s / m2) ** 2 * W(4 * m2 / shat, SW_SUD, "sud"))
    # half of Z^(1) = C_F (L^2 + L + ...), L = ln(s_hat/m^2), per massive quark (hep-ph/0612149): a top, or a b generated with its mass
    # (p^2 of a massless leg is float32 noise, far below 1 GeV^2)
    for i in [k for k in col if pub and _massless_type(pdg[k]) == "q" and np.median(_dot(p[:, k], p[:, k])) > 1.0]:
        L_ = np.log(s / _dot(p[:, i], p[:, i]))
        U += _part(parts, "sud", CF / 2 * L_ ** 2)
        U += _part(parts, "sud1", CF / 2 * L_)
    for i, j in itertools.combinations(heavy, 2):   # threshold of two outgoing tops, the pair's colour from the Born
        P = p[:, i] + p[:, j]
        beta = np.sqrt(np.clip(1 - 4 * _dot(p[:, i], p[:, i]) / _dot(P, P), 0, None))
        assert (beta > 0).all(), "a top pair at threshold (beta = 0): U_C is infinite"
        U += _part(parts, "coul", -M[:, col.index(i), col.index(j)] * np.pi ** 2 / beta)
    if pub:
        t = _yukawa(p, pdg)
        if t is not None:
            U += _part(parts, "yuk", t)
    return np.sqrt(1 + U ** 2)


# The two-loop U of KIT's two-loop targets lives in twoloop_constants.py (published constants only, guarded by
# tools/kit_forbidden.py); its names stay importable from here.
def __getattr__(name):
    import twoloop_constants
    try:
        return getattr(twoloop_constants, name)
    except AttributeError:
        raise AttributeError(f"module 'loop_factor' has no attribute {name!r}") from None


def u2_version(stem):
    """The identity of the U2 formula of one two-loop file, stored in its sidecar's record: U2 on fixed synthetic
    probe events (so every function and constant it reads counts; no KIT data) and a hash of kit_hardps.u2_of_group's
    source (which keys feed it). Compared by u2_same, never bit for bit (float noise differs between CPUs)."""
    import hashlib
    import inspect
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import kit_hardps
    r = np.random.default_rng(0)
    from twoloop_constants import u2_tt, u2_uugg
    if stem == "ho_ee_uugg":
        d = r.normal(size=(64, 6, 3))
        p = np.concatenate([np.linalg.norm(d, axis=-1, keepdims=True), d], -1)
        v = u2_uugg(r.normal(size=64), p)
    else:
        v = u2_tt(r.uniform(0.01, 0.99, 64), r.uniform(-1, 1, 64), "gg" if stem == "ho_gg_tt" else "qq")
    return {"u2_src": hashlib.sha1(inspect.getsource(kit_hardps.u2_of_group).encode()).hexdigest()[:12],
            "u2_probe": [float(x) for x in v]}


def u2_same(stem, rec):
    """Whether a sidecar record (its json) was written under the current U2 formula of `stem` (u2_version)."""
    v = u2_version(stem)
    return (rec.get("u2_src") == v["u2_src"] and rec.get("u2_probe") is not None
            and len(rec["u2_probe"]) == len(v["u2_probe"]) and np.allclose(rec["u2_probe"], v["u2_probe"], rtol=1e-9, atol=0))

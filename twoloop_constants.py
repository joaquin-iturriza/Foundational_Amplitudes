"""The one file of published two-loop constants and closed forms (Joaquin 2026-12-08: KIT two-loop data is never made
public; only constants of published papers may be written, here and nowhere else). Every number in this file is a
colour factor, a group constant or a coefficient of a published paper (arXiv:1312.6279 eqs (4.1)-(4.4), arXiv:2110.07541,
hep-ph/0007142, hep-ph/0405236, hep-ph/0404293; the u2v2_* functions: hep-ph/0405236, arXiv:2110.07541,
arXiv:1409.5294, arXiv:1205.3662, arXiv:1508.04137, arXiv:2003.03227, arXiv:1703.09252) or a PDG input; none comes from KIT's files.

tools/kit_forbidden.py refuses every added decimal number in two-loop paths and on lines naming the two loops, except in
this file; a change to this file is refused unless the sha256 of its new content is in tools/kit_constants.reviewed,
committed beforehand by the review that read it. Moved verbatim from loop_factor.py (2026-12-08); loop_factor re-exports it.
"""
import numpy as np

CF, CA = 4.0 / 3.0, 3.0                           # SU(3) colour factors (loop_factor.py imports them from here)
AMZ, MZ, ALPHA_EM_INV = 0.118, 91.1876, 132.507   # alpha_s(M_Z), M_Z in GeV (PDG); 1/alpha(M_Z), MadGraph's SM default

# The two-loop U of KIT's two-loop targets (plan kit_twoloop_data step 12; derivation and check: analysis/kit_twoloop/u2.py),
# subtracted by data.target_loop_subtract=U2 through the pool's <pool>.u2.npy (tools/kit_hardps.ensure_u2).
NC, L2, P2 = 3.0, np.log(2.0), np.pi ** 2


# e+e- -> u u~ g g at leading colour (plan kit_twoloop_data step 13), Catani scheme, mu^2 = s, n_f = 5. In a soft or
# collinear limit A_n -> Sp A_(n-1) gives H_n = H_red sum_sigma w_sigma exp(a P1_sigma + a^2 P2_sigma), so exactly
# H2 - H1^2/2 = [H2 - H1^2/2]_red + <P2> + var(P1)/2: H1^2/2 holds every one-loop tower, the rest is P2's
# running-coupling (b0) and cusp (K) towers, a = N_c alpha_s / (4 pi) (2110.07541 eqs 2.4-2.16). The library's
# expansion parameter is alpha_s / (2 pi), so P_k enters as KAP^k with KAP = N_c / 2. P1, P2 per limit from the LC soft
# current (Catani-Grazzini hep-ph/0007142, Badger-Glover hep-ph/0405236) and splitting amplitudes (Bern-Dixon-Kosower
# hep-ph/0404293, Badger-Glover); the two-loop single-log constants are not included.
NF = 5
B0 = 11 / 3 - 2 * NF / (3 * NC)                  # 2 beta0 / N_c
KCUSP = 67 / 9 - P2 / 3 - 10 * NF / (9 * NC)     # two-loop cusp over N_c
KAP = NC / 2
GQ, GG = 0.75, B0 / 4                            # gamma'_q, gamma'_g of the LC antennae


def _soft_orderings(S, j, o):
    """(P1, P2, w) of gluon j soft in each LC ordering (u, j, o, u~), (u, o, j, u~), w the eikonal weights (sum 1)."""
    p1, p2, w = [], [], []
    for i, k, gi, gk in ((2, o, GQ, GG), (o, 3, GG, GQ)):
        Lij, Ljk, Lik = np.log(S(i, j)), np.log(S(j, k)), np.log(S(i, k))
        u, v = Lij - Lik, Ljk - Lik
        p1.append(-2 * u * v - B0 / 2 * (Lij + Ljk) - 2 * gi * u - 2 * gk * v)
        p2.append(u * v * (B0 * (Lij + Ljk) - 2 * KCUSP)
                  + B0 * ((gi + B0 / 4) * Lij ** 2 + (gk + B0 / 4) * Ljk ** 2 - (gi + gk) * Lik ** 2))
        w.append(np.exp(Lik - Lij - Ljk))
    w = np.array(w)
    return np.array(p1), np.array(p2), w / w.sum(0)


def _u2_soft(S, j, o):
    """<P2> + var(P1)/2 of gluon j soft over the two LC orderings."""
    p1, p2, w = _soft_orderings(S, j, o)
    m1 = (w * p1).sum(0)
    return (w * p2).sum(0) + ((w * p1 ** 2).sum(0) - m1 ** 2) / 2


def _u2_coll(L, za, zb, qg):
    """P2 of a collinear pair at L = ln(s_ab/s): g -> g g (fractions za, zb) or q -> q g (za the gluon's)."""
    if qg:
        r = np.log(za)
        return B0 * (0.75 + B0 / 4 + r) * L ** 2 + (B0 * r ** 2 - 2 * KCUSP * r) * L
    pr, lr = np.log(za), np.log(zb)
    return B0 * (B0 / 2 + pr + lr) * L ** 2 + (B0 * (pr + lr) ** 2 - 2 * KCUSP * (pr + lr) - 4 * B0 * pr * lr) * L


def u2_uugg(H1, p):
    """U2 = H1^2/2 + KAP^2 <P2> per event, momenta p (N, 6, 4) in the order e+ e- u u~ g g. The soft, g -> g g and
    q -> q g forms are blended with weights 1/x^2, 1/y_gg, 1/y_qg (x = 2 E_min / sqrt s, y = s_ab / s), so each limit
    takes its own form and the bulk varies smoothly."""
    from loop_factor import _dot
    p = np.asarray(p, np.float64)
    s = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    S = lambda i, j: 2 * _dot(p[np.arange(len(p)), i], p[np.arange(len(p)), j]) / s
    E = p[:, :, 0]
    j = np.where(E[:, 4] < E[:, 5], 4, 5)
    x = 2 * E[np.arange(len(p)), j] / np.sqrt(s)
    soft = _u2_soft(S, j, 9 - j)
    ygg = S(4, 5)
    gg = _u2_coll(np.log(ygg), E[:, 4] / (E[:, 4] + E[:, 5]), E[:, 5] / (E[:, 4] + E[:, 5]), False)
    pairs = np.array([(2, 4), (3, 4), (2, 5), (3, 5)])
    ys = np.array([S(a, b) for a, b in pairs])
    q, g = pairs[ys.argmin(0)].T
    n = np.arange(len(p))
    yqg = ys.min(0)
    qg = _u2_coll(np.log(yqg), E[n, g] / (E[n, g] + E[n, q]), None, True)
    w = np.array([1 / x ** 2, 1 / ygg, 1 / yqg])
    w = w / w.sum(0)
    return 0.5 * np.asarray(H1) ** 2 + KAP ** 2 * (w[0] * soft + w[1] * gg + w[2] * qg)


def _coulomb(D, L, b):
    return -D * (L ** 2 + 2 * L2 * L + L2 ** 2 - P2 / 12) / b ** 2


def u2_tt(beta, cos, ini, nl=5, nh=1):
    """BCF's closed-form threshold terms of 2Re<M0|M2fin>/<M0|M0>, over 4 pi^2 (KIT's normalisation)."""
    b, c = np.asarray(beta, float), np.asarray(cos, float)
    L = np.log(b)
    D8 = CF - CA / 2
    if ini == "qq":
        u = D8 * P2 * (_coulomb(D8, L, b)
                       + ((CA * (-31 / 6 + 2 * L2) + CF * (3 - 4 * L2) + 4 / 3 * nl) * L
                          + CA * (131 / 18 - 43 / 6 * L2 + 2 * L2 ** 2 - P2 / 4)
                          + CF * (-8 + 6 * L2 - 6 * L2 ** 2 + 7 * P2 / 12) - 8 / 9 * nh + nl * (-10 / 9 + 2 * L2)) / b
                       - 0.5 * D8 * (3 + c ** 2) * L ** 2
                       + (CA * (-41 / 12 + 1.5 * L2) + CF * (-7 / 6 - 3 * L2) + 3 * nh + (-2 * CA + 16 / 3 * CF) * c
                          + 0.5 * D8 * (1 - 2 * L2) * c ** 2) * L)
        return u / (4 * P2)
    s1 = CF * P2 * (_coulomb(CF, L, b)
                    + ((CA * (-11 / 3 - 4 * L2) + 2 / 3 * nl) * L + CA * (49 / 18 - 11 / 3 * L2 - 6 * L2 ** 2 + P2 / 3)
                       + CF * (-5 + P2 / 4) + nl * (-5 / 9 + 2 / 3 * L2)) / b
                    - 4 * CF * L ** 2 - (4 * CA + CF * (4 + 8 * L2) + CF * c ** 2) * L)
    s8 = D8 * P2 * (_coulomb(D8, L, b)
                    + ((CA * (-11 / 3 - 2 * L2) + 2 / 3 * nl) * L + CA * (67 / 18 - 8 / 3 * L2 - 4 * L2 ** 2 + 5 * P2 / 24)
                       + CF * (-5 + P2 / 4) + nl * (-5 / 9 + 2 / 3 * L2)) / b
                    - 4 * D8 * L ** 2 - (CA * (2 - 4 * L2) + CF * (4 + 8 * L2) + D8 * c ** 2) * L)
    sA = D8 ** 2 * P2 / b ** 2 * (-L ** 2 + 2 * (1 - L2) * L + L2 * (2 - L2) + P2 / 12)
    fA = NC ** 2 * b ** 2 * c ** 2 / (NC ** 2 - 2)   # 8_A Born over the singlet + 8_S Born (exact at tree level)
    return ((2 * s1 + 5 * s8) / 7 + fA * sA) / (1 + fA) / (4 * P2)


# ---- Version 2 of U2 (loop_r step 30): the terms above plus every general published two-loop term they lack. The functions
# above stay as they are: sidecars and checkpoints made with them keep loading (loop_factor.u2_version).
Z3, Z4, GE = 1.2020569031595942, np.pi ** 4 / 90, np.euler_gamma


def _polylog(n, x):
    """Li_n(x), n = 1..4, real x < 1: power series near 0, the expansion in ln x near 1, duplication and inversion below 0."""
    from math import factorial
    x = np.asarray(x, np.float64)
    if n == 1:
        return -np.log1p(-x)
    zeta = {1: None, 2: P2 / 6, 3: Z3, 4: Z4, 0: -0.5, -1: -1 / 12, -3: 1 / 120, -5: -1 / 252, -7: 1 / 240, -9: -1 / 132,
            -11: 691 / 32760, -13: -1 / 12, -15: 3617 / 8160, -17: -43867 / 14364, -19: 174611 / 6600}

    def near1(v):
        m = np.log(v)
        out = sum(zeta.get(n - k, 0.0) * m ** k / factorial(k) for k in range(n + 20) if k != n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.where(m == 0, 0.0, m ** (n - 1) * (sum(1 / j for j in range(1, n)) - np.log(-m)))
        return out + lg / factorial(n - 1)

    def unit(v):   # -1 <= v < 1
        out = sum(v ** k / k ** n for k in range(1, 31))
        hi, lo = v > 0.25, v < -0.25
        out[hi] = near1(v[hi])
        out[lo] = 2.0 ** (1 - n) * near1(v[lo] ** 2) - near1(-v[lo])
        return out

    out = np.empty(x.shape)
    far = x < -1
    out[~far] = unit(x[~far])
    lg = np.log(-x[far])
    inv = unit(1 / x[far])
    out[far] = {2: -P2 / 6 - lg ** 2 / 2 - inv, 3: -P2 / 6 * lg - lg ** 3 / 6 + inv,
                4: -7 * P2 ** 2 / 360 - P2 / 12 * lg ** 2 - lg ** 4 / 24 - inv}[n]
    return out


# Laurent series in eps: complex arrays (9, N), orders -4..4
def _ser(d, n):
    a = np.zeros((9, n), complex)
    for k, v in d.items():
        a[k + 4] = v
    return a


def _mul(a, *bs):
    for b in bs:
        c = np.zeros((9, max(a.shape[1], b.shape[1])), complex)
        for i in range(9):
            for j in range(max(0, 4 - i), min(9, 13 - i)):
                c[i + j - 4] += a[i] * b[j]
        a = c
    return a


def _twice(a):
    """a(2 eps)."""
    return a * (2.0 ** np.arange(-4, 5))[:, None]


def _gam(g, *terms):
    """exp(g gamma_E eps) prod Gamma(1 + c eps)^s over the (s, c) of terms, one column."""
    L = {1: g * GE}
    for s, c in terms:
        for k, v in ((1, -GE * c), (2, P2 / 12 * c ** 2), (3, -Z3 / 3 * c ** 3), (4, Z4 / 4 * c ** 4)):
            L[k] = L.get(k, 0) + s * v
    L, out, t = _ser(L, 1), _ser({0: 1}, 1), _ser({0: 1}, 1)
    for k in range(1, 5):
        t = _mul(t, L) / k
        out = out + t
    return out


def _pow(l):
    """exp(-eps l), l = ln(-s_ij / mu^2)."""
    return _ser({0: 1, 1: -l, 2: l ** 2 / 2, 3: -l ** 3 / 6, 4: l ** 4 / 24}, len(l))


# hep-ph/0405236 constants at leading colour (N^2, N N_F and N_F^2 terms), and H_g of arXiv:2110.07541
_CG = ((2, -1), (1, 1), (-1, -2))                                             # c_Gamma(eps)
_B, _K = NC / 2 * B0, NC / 2 * KCUSP                                          # beta_0 = 23/6, K in alpha_s/(2 pi)
_B1 = (17 * NC ** 2 - 13 / 2 * NC * NF) / 6
_HG = Z3 / 2 + 5 / 12 + 11 * P2 / 144 - (P2 / 72 + 89 / 108) * NF / NC + 5 / 27 * (NF / NC) ** 2


def _finish(D, r1, dip):
    """(P1, P2) of a limit factor, 2 Re, in a = N_c alpha_s / (4 pi). D = r2 - r1^2/2 unrenormalised and r1 (the paper's
    alpha_s/(2 pi)); renormalised (its subsection on renormalisation), less the Catani operators of arXiv:2110.07541
    (their logarithm: I2 + I1^2/2) of the dipoles dip = [(sign, gamma, l)] the limit adds and removes. The poles cancel."""
    n = r1.shape[1]
    R1 = (r1 - _ser({-1: _B / 2}, n)) / KAP
    R2 = (D - _mul(_ser({-1: _B}, 1), r1) + _ser({-1: -_B1 / 4, -2: _B ** 2 / 4}, n)) / KAP ** 2
    I1 = -_mul(_gam(1, (-1, -1)), sum(s * _mul(_ser({-2: 1, -1: g}, 1), _pow(l)) for s, g, l in dip))
    I2 = (-_mul(_ser({-1: B0}, 1), I1) + _mul(_gam(-1, (1, -2), (-1, -1)), _ser({-1: B0, 0: KCUSP}, 1), _twice(I1))
          + _mul(_gam(1, (-1, -1)), _ser({-1: _HG}, 1)))
    return 2 * (R1 - I1)[4].real, 2 * (R2 - I2)[4].real


def _soft2(lij, ljk, lik, gi, gk):
    """(P1, P2) of a soft gluon j between i and k: hep-ph/0405236's one-loop r_soft and eq. (r2soft), to its eps^0."""
    lij, ljk, lik = (v - 1j * np.pi for v in (lij, ljk, lik))
    pre = _mul(_gam(1, (1, 1), (1, -1), *_CG), _pow(lij + ljk - lik))
    c = {-3: -NC * _B, -2: -NC * _K, -1: NC ** 2 * (-193 / 27 + Z3) + NC * NF * 19 / 27,
         0: NC ** 2 * (-1142 / 81 + 88 / 3 * Z3 + 7 / 180 * P2 ** 2) + NC * NF * (65 / 81 - 16 / 3 * Z3)}
    return _finish(_mul(pre, pre, _ser({k: v / 8 for k, v in c.items()}, 1)), -NC / 2 * _mul(_ser({-2: 1}, 1), pre),
                   [(1, gi + GG, lij), (1, GG + gk, ljk), (-1, gi + gk, lik)])


def _coll2(w, l, qg, same, li, lk):
    """(P1, P2) of a collinear pair at l = ln(s_ab/s): Q -> q g (w the gluon's fraction) or G -> g g (w the first's), helicity
    of the two gluons (or quark and gluon) the same or opposite, li, lk = ln of the parent's two neighbour invariants."""
    n, l = len(w), l - 1j * np.pi
    x, y = np.log(w), np.log1p(-w)
    v = -(1 - w) / w
    N2, NNF = NC ** 2, NC * NF
    L2x, L2y, L3x, L3y = _polylog(2, w), _polylog(2, 1 - w), _polylog(3, w), _polylog(3, 1 - w)
    A, B = L3x - Z3 - x * (L2x - P2 / 6) / 2, -L2y + P2 / 3                   # the paper's two shorthands
    z2 = P2 / 6
    if qg:
        c = NC / 2 * (_ser({-2: 1}, n) - _ser({m - 2: _polylog(m, v) for m in range(1, 5)}, n))
        if same:
            c = c - NC * w / 4 * _ser({k: 2.0 ** k for k in range(3)}, 1)
        c = -c
        f = (N2 * (-1.5 * _polylog(4, w) - 1.25 * _polylog(4, 1 - w) + 1.5 * _polylog(4, -w / (1 - w)) + L3x * x + L3x / 3
                   + L3y * x + 13 / 24 * L3y + L2x ** 2 / 8 + L2x * x * y / 4 - L2x * x / 6 + 0.75 * L2x * z2 - L2x / 8
                   + x ** 2 * y ** 2 / 2 - x * y ** 3 / 4 - 0.75 * x * y * z2 - x * y / 8 - x * Z3 + y ** 4 / 16
                   + 0.75 * y ** 2 * z2 + y * Z3 / 4 + 55 / 48 * y * z2 - 193 / 108 * y + 29 / 32 * Z4 + 527 / 144 * Z3
                   + 335 / 288 * z2 - 571 / 324)
             + NNF * (-L3x / 3 - L3y / 6 + L2x * x / 6 - 5 / 24 * y * z2 + 19 / 108 * y - 43 / 72 * Z3 - 25 / 144 * z2 + 65 / 648))
        f = f + (w * (z2 / 4 * N2 + 5 / 24 * (N2 - NNF)) + w * (1 - w) / 32 * N2 if same else
                 (N2 - NNF) * x / 12 - N2 * (w * (4 - 3 * w) / (4 * (1 - w) ** 2) * A + w / (8 * (1 - w)) * B)
                 - (N2 - NNF) / 12 * x / (1 - w))
        lk = lk - 1j * np.pi
        dip = [(1, GQ + GG, l), (1, 2 * GG, x + lk), (-1, GQ + GG, lk)]
    else:
        c = NC / 2 * (-_mul(_ser({-2: 1}, 1), _gam(0, (1, -1), (1, 1)), _pow(y - x))
                      + 2 * _ser({-1: _polylog(1, v), 1: _polylog(3, v)}, n))
        if same:                                                            # w(1-w)(N - N eps - N_F)/((1-2e)(2-2e)(3-2e))
            c = c + w * (1 - w) * _mul(_ser({0: NC - NF, 1: -NC}, 1), *(_ser({k: (2 / a) ** k / a for k in range(3)}, 1)
                                                                       for a in (1, 2, 3)))
            f = (N2 * (-11 / 32 * Z4 + 5 / 24 * z2 - 523 / 432)
                 + _B * NC * (-L3x - L3y + L2x * x / 2 + L2y * y / 2 + 79 / 24 * Z3 + 25 / 48 * z2 - 65 / 216)
                 + w * (1 - w) * (47 / 108 * N2 - 23 / 216 * NNF - 11 / 54 * NF ** 2
                                  + (N2 - NNF) / 12 * (2 * z2 + x / (1 - w) + y / w))
                 - w ** 2 * (1 - w) ** 2 * (NC - NF) ** 2 / 72)
        else:
            f = (N2 * (-3 / 8 * x - 3 / 8 * y - 11 / 32 * Z4 + 5 / 24 * z2 - 523 / 432)
                 + _B * NC * (-L3x + L2x * x / 2 + x / 4 + y * z2 / 2 + y / 4 + 55 / 24 * Z3 + 25 / 48 * z2 - 65 / 216
                              - w / (1 - w) * A)
                 - (N2 - NNF) * (w * (1 + w) / (6 * (1 - w) ** 3) * A + w / (6 * (1 - w) ** 2) * B + x / (12 * (1 - w))))
        li, lk = li - 1j * np.pi, lk - 1j * np.pi
        dip = [(1, GQ + GG, x + li), (1, 2 * GG, l), (1, GG + GQ, y + lk), (-1, GQ + GG, li), (-1, GG + GQ, lk)]
    r1 = _mul(_gam(1, *_CG), _pow(l), c)
    # eq. (r2) without its r1^2/2: the beta_0, K term, Delta H (H_a + H_b - H_A = H_g for both) and the finite remainder
    D = (_mul(_gam(-1, *_CG, (-2, -2), (-1, 2), (1, -4)), _ser({-1: _B, 0: _K}, 1), _twice(r1))
         + _mul(_gam(1, *_CG), _ser({-1: (NC ** 2 * _HG - _B * _K + _B1) / 4}, 1), _pow(2 * (l + x + y))) + _ser({0: f}, n))
    return _finish(D, r1, dip)


def _u2v2_mean(w, p1, p2):
    """<P2> + var(P1)/2 over orderings or helicities of weights w."""
    w = w / w.sum(0)
    return (w * p2).sum(0) + (w * p1 ** 2).sum(0) / 2 - (w * p1).sum(0) ** 2 / 2


def u2v2_uugg(H1, p):
    """u2_uugg with the whole published two-loop soft and splitting factors in P2 (single logarithms and constants), so that in
    every single soft or collinear limit H2 - U2 -> [H2 - H1^2/2] of the reduced q q~ g process. Same blend of the limits;
    G -> g g is averaged over the azimuth: the parent's spin correlation is left out, and the square of the one-loop amplitude that
    vanishes at tree level (hep-ph/0405236 Split_-(a^-, b^-)), at most 0.006 in (alpha_s/(2 pi))^2."""
    from loop_factor import _dot
    p = np.asarray(p, np.float64)
    n = np.arange(len(p))
    s = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    S = lambda i, j: 2 * _dot(p[n, i], p[n, j]) / s
    E = p[:, :, 0]
    j = np.where(E[:, 4] < E[:, 5], 4, 5)
    o = 9 - j
    P1, P2_, W = [], [], []
    for i, k, gi, gk in ((2, o, GQ, GG), (o, 3, GG, GQ)):
        a, b, c = np.log(S(i, j)), np.log(S(j, k)), np.log(S(i, k))
        r = _soft2(a, b, c, gi, gk)
        P1.append(r[0]), P2_.append(r[1]), W.append(np.exp(c - a - b))
    soft = _u2v2_mean(np.array(W), np.array(P1), np.array(P2_))
    w, ygg = E[:, 4] / (E[:, 4] + E[:, 5]), S(4, 5)
    a = (np.log(ygg), False)
    li, lk = np.log(S(2, 4) + S(2, 5)), np.log(S(3, 4) + S(3, 5))
    # both orderings (u, 4, 5, u~) and (u, 5, 4, u~), equal tree weight; per ordering the helicities ++, +-, -+
    r = np.array([_coll2(z, *a, same, m, k) for z, m, k, same in (
        (w, li, lk, True), (w, li, lk, False), (1 - w, lk, li, False),
        (1 - w, li, lk, True), (1 - w, li, lk, False), (w, lk, li, False))])
    gg = _u2v2_mean(np.array([np.ones_like(w), (1 - w) ** 4, w ** 4, np.ones_like(w), w ** 4, (1 - w) ** 4]), r[:, 0], r[:, 1])
    pairs = np.array([(2, 4), (3, 4), (2, 5), (3, 5)])
    ys = np.array([S(a, b) for a, b in pairs])
    q, g = pairs[ys.argmin(0)].T
    yqg = ys.min(0)
    w = E[n, g] / (E[n, g] + E[n, q])
    lk = np.log(S(q, 9 - g) + S(g, 9 - g))
    r = np.array([_coll2(w, np.log(yqg), True, h, None, lk) for h in (True, False)])
    qg = _u2v2_mean(np.array([np.ones_like(w), (1 - w) ** 2]), r[:, 0], r[:, 1])
    w = np.array([(E[n, j] * 2) ** -2 * s, 1 / ygg, 1 / yqg])
    w = w / w.sum(0)
    return 0.5 * np.asarray(H1) ** 2 + KAP ** 2 * (w[0] * soft + w[1] * gg + w[2] * qg)


# t t~ at m_t^2 << s: exact, written by analysis/loop_r/u2_high_energy.py from arXiv:1409.5294's files at n_f = 6, N = 3, with
# arXiv:1205.3662's C_D^(1) at mu = m_t. x = -t/s; {(i, j): coefficient of ln^i(x) ln^j(1-x)} of L^1..L^4, L = ln(s/m_t^2),
# over the Born below (both times x (1-x) for g g); _FWD: ln^1..ln^4 of x -> 0 and of 1-x -> 0 in the L^0 term.
def _he_logs(x, ini):
    """The coefficients of L^1..L^4 in (4 pi)^2 times 2Re<M0|M2>/<M0|M0>."""
    if ini == "qq":
        born, tab = 4*(2*x ** 2 - 2*x + 1), (
        {(3, 0): 152 / 3 - 304*x/3,
         (2, 1): 16 / 3 - 32*x/3,
         (2, 0): -32*x/3 - 136 / 3,
         (1, 2): 32*x/3 - 16 / 3,
         (1, 1): -32 / 3,
         (1, 0): x*(x*(-14336 / 9 + 896*P2/9) - 224*P2/3 + 15344 / 9) - 8176 / 9 + 112*P2/3,
         (0, 3): 64*x/3 - 32 / 3,
         (0, 2): 32*x/3 - 16,
         (0, 1): x*(x*(-4096 / 9 + 256*P2/9) - 320*P2/9 + 3808 / 9) - 2048 / 9 + 160*P2/9,
         (0, 0): x*(x*(-5888*Z3/3 + 160*P2/9 + 37376 / 27) + 5888*Z3/3 - 37376 / 27 - 80*P2/3) - 2944*Z3/3 + 64*P2/3 + 18688 / 27},
        {(2, 0): x*(608*x/3 - 2272 / 9) + 1136 / 9,
         (1, 1): x*(128*x/3 - 128 / 3) + 64 / 3,
         (1, 0): x*(560*x/3 - 1232 / 9) + 392 / 9,
         (0, 2): x*(128*x/3 - 256 / 9) + 128 / 9,
         (0, 1): x*(160*x/3 - 608 / 9) + 80 / 3,
         (0, 0): x*(x*(-8624 / 9 + 224*P2/9) - 224*P2/9 + 8624 / 9) - 4312 / 9 + 112*P2/9},
        {(1, 0): x*(1792*x/9 - 1792 / 9) + 896 / 9,
         (0, 1): x*(512*x/9 - 512 / 9) + 256 / 9,
         (0, 0): x*(512*x/9 - 512 / 9) + 256 / 9},
        {(0, 0): x*(512*x/9 - 512 / 9) + 256 / 9},
        )
    else:
        born, tab = (2*x ** 2 - 2*x + 1)*(9*x ** 2 - 9*x + 4)/3, (
        {(3, 0): x*(x*(620 / 3 - 129*x) - 111) + 80 / 3,
         (2, 1): x*(x*(66*x - 334 / 3) + 66) - 46 / 3,
         (2, 0): x*(x*(153*x/2 - 227) + 1187 / 6) - 152 / 3,
         (1, 2): x*(x*(260 / 3 - 66*x) - 124 / 3) + 16 / 3,
         (1, 1): x*(52*x/3 - 52 / 3) + 2,
         (1, 0): x*(x*(x*(x*(-142*P2 - 480) + 1476 + 1126*P2/3) - 10193*P2/27 - 1704) + 950 + 1946*P2/9) - 1676*P2/27 - 656 / 3,
         (0, 3): x*(x*(129*x - 541 / 3) + 254 / 3) - 20 / 3,
         (0, 2): x*(x*(5 / 2 - 153*x/2) + 80 / 3) - 10 / 3,
         (0, 1): x*(x*(x*(x*(-142*P2 - 480) + 444 + 578*P2/3) - 2795*P2/27 - 156) - 518*P2/27 - 50) + 70 / 3 + 269*P2/27,
         (0, 0): x*(x*(x*(x*(-952*Z3 + 36*P2 + 21844 / 9) + 1904*Z3 - 43688 / 9 - 72*P2) - 16660*Z3/9 - 1430*P2/27 + 385645 / 81) + 8092*Z3/9 - 189049 / 81 + 2402*P2/27) - 1904*Z3/9 - 184*P2/9 + 44768 / 81},
        {(2, 0): x*(x*(x*(132*x - 2569 / 6) + 13885 / 27) - 1705 / 6) + 1816 / 27,
         (1, 1): x*(x*(x*(96 - 48*x) - 340 / 3) + 196 / 3) - 62 / 3,
         (1, 0): x*(x*(x*(448 / 3 - 18*x) - 7913 / 27) + 5858 / 27) - 488 / 9,
         (0, 2): x*(x*(x*(132*x - 599 / 6) + 1175 / 54) + 328 / 27) + 32 / 27,
         (0, 1): x*(x*(x*(-18*x - 232 / 3) + 1267 / 27) - 184 / 27) + 1,
         (0, 0): x*(x*(x*(x*(-982*P2/9 - 2296 / 3) + 4592 / 3 + 1964*P2/9) - 19021*P2/81 - 38555 / 27) + 17891 / 27 + 10183*P2/81) - 2882*P2/81 - 4072 / 27},
        {(1, 0): x*(x*(x*(156*x - 468) + 1586 / 3) - 884 / 3) + 208 / 3,
         (0, 1): x*(x*(x*(156*x - 156) + 182 / 3) + 52 / 3) - 26 / 3,
         (0, 0): x*(x*(x*(520 / 3 - 260*x/3) - 4550 / 27) + 2210 / 27) - 520 / 27},
        {(0, 0): x*(x*(x*(338*x/3 - 676 / 3) + 5915 / 27) - 2873 / 27) + 676 / 27},
        )
    X, Y = np.log(x), np.log1p(-x)
    return np.array([sum(c * X ** i * Y ** j for (i, j), c in t.items()) / born for t in tab])


_FWD = {"qq": ((-860*Z3/9 - 304*P2/9 + 7952 / 27, -35*P2/9 - 314 / 9, -112 / 27, 28 / 27),
               (-280*Z3/9 - 28*P2/3 + 2272 / 27, -124 / 9, -32 / 27, 8 / 27)),
        "gg": ((-644*Z3/9 - 46*P2/3 + 328, -1073*P2/54 - 458 / 9, -106 / 9, 25 / 9),
               (-644*Z3/9 - 46*P2/3 + 328, -1073*P2/54 - 458 / 9, -106 / 9, 25 / 9))}


# the top-loop logarithm is -(112/27) times a sum over dipoles of ln(-s_ij/m_t^2) (arXiv:1508.04137), so it has forward logarithms
# too: its ln(x) and ln(1-x) coefficients at x -> 0 and 1-x -> 0 (arXiv:1312.6279's high-energy files, u2_high_energy.py bcf)
_FWD_NH = {"qq": (7 / 3, 2 / 3), "gg": (3.0, 3.0)}


def u2v2_tt(beta, cos, ini, nl=5, nh=1):
    """u2_tt joined to the high-energy limit: (1 - beta^4) u2_tt + beta^4 HE. HE: every power of L = ln(s/m_t^2) at mu = m_t, the
    top-loop rapidity logarithm (arXiv:1508.04137: -(112/27) C_F T_F L for a pair, by Casimir scaling -(56/27) T_F sum_i C_i L) and
    the forward and backward logarithms of the L^0 term; its constants are left out. beta^4 is the first even power that
    keeps every singular threshold term of u2_tt (beta^4 / beta^2 -> 0)."""
    b, c = np.asarray(beta, float), np.asarray(cos, float)
    x = (1 - b * c) / 2
    L = np.log(4 / (1 - b ** 2))
    he = sum(t * L ** k for k, t in enumerate(_he_logs(x, ini), 1))
    he = he - 2 * nh * (56 / 27) / 2 * (4 * CF if ini == "qq" else 2 * CF + 2 * CA) * L
    he = he + sum(q * np.log(v) ** k for v, cs in zip((x, 1 - x), _FWD[ini]) for k, q in enumerate(cs, 1))
    he = he - 112 / 27 * nh * sum(q * np.log(v) for v, q in zip((x, 1 - x), _FWD_NH[ini]))
    return (1 - b ** 4) * u2_tt(b, c, ini, nl, nh) + b ** 4 * he / (16 * P2)


def u2v2_hh(mhh, mt=173.0):
    """g g -> H H, V_fin / Born of hhgrid (alpha_s/(2 pi), mu = m_HH/2): the heavy-top limit C_A (pi^2 - ln^2 4) + 11: 11 is
    the effective coupling's (arXiv:2003.03227 C_1^2, 11/2 in alpha_s/pi), C_A pi^2 the timelike poles' in V_fin's IR scheme (that paper's
    C_virt is in another one, hence its pi^2), C_A ln^2 4 the move to mu = m_HH/2 (arXiv:1703.09252 eq. (vfinScaleDependence)); its
    double-triangle term is left out and the top-mass logarithm of the
    high-energy limit, -8 ln(s/m_t^2) (arXiv:2003.03227 eq. (ffhe): 2 F_LO ln(m_t^2/s) alpha_s/pi in each form factor). The join
    ln(1 + s/m_t^2) is our choice; it lowers the heavy-top value by 9 at m_HH = 250 GeV."""
    return CA * (P2 - np.log(4.0) ** 2) + 11 - 8 * np.log1p((np.asarray(mhh, float) / mt) ** 2)

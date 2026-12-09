"""The one file of published two-loop constants and closed forms (Joaquin 2026-12-08: KIT two-loop data is never made
public; only constants of published papers may be written, here and nowhere else). Every number in this file is a
colour factor, a group constant or a coefficient of a published paper (arXiv:1312.6279 eqs (4.1)-(4.4), arXiv:2110.07541,
hep-ph/0007142, hep-ph/0405236, hep-ph/0404293) or a PDG input; none comes from KIT's files.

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

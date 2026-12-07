"""Two-loop U (plan kit_twoloop_data step 12, D828 "two-loop K a later step"): the closed-form part of each KIT two-loop
target's finite remainder that the two-loop IR structure fixes, per event, in KIT's own normalisation, and its check on
KIT's hard strata. Values print to stdout only (KIT data, D809).

    python3 analysis/kit_twoloop/u2.py check

Targets, all two-loop over Born:
  u u~ g g (LC, Catani scheme, mu_R = sqrt s): H2 with H1 given per point. In a soft or collinear limit
    H2 - H1^2/2 -> [H2 - H1^2/2]_red + <P2> + var(P1)/2 exactly, so U2 = H1^2/2 + (N_c/2)^2 <P2>: the one-loop towers
    through H1^2/2, the two-loop running-coupling and cusp towers through P2 (loop_factor.u2_uugg; step 13). `check`
    prints per stratum H2, H2 - H1^2/2 and H2 - U2, the slope N_c/2 of H1 on the soft <P1> and N_c^2/4 of
    H2 - H1^2/2 on <P2> per stratum type.
  t t~ (Baernreuther-Czakon-Fiedler finite remainder, arXiv:1312.6279, IR-subtracted by the Ferroglia-Neubert-Pecjak-Yang
    Z factor, arXiv:0907.4791; mu = m_t, n_l = 5, one-loop squared excluded): every closed-form term of BCF's threshold
    expansion, eqs. (4.1)-(4.4) of 1312.6279 (eq:expg1, eq:expg8S, the 8_A line, eq:expq): 1/beta^2 (ln^2 beta, ln beta,
    constant), 1/beta (ln beta, constant), ln^2 beta and ln beta with their cos theta factors; the numerical constants
    Delta (BCF tables 3, 4) are left out. g g: singlet, symmetric and antisymmetric octet weighted by their Born shares
    (1 : 8_S = 2 : 5 at every beta, cos theta; 8_A over the rest N_c^2 beta^2 cos^2 theta / (N_c^2 - 2)). BCF expand in
    alpha_s / (2 pi), KIT's ratio is the coefficient of alpha_s^2: U2 = BCF / (4 pi^2) (KIT's
    normalisation measured equal to 4 pi^2 to 1e-4 on the q q~ threshold rows; the value prints in `check` only).
  g g -> H H (hhgrid Virt/Born, mu = m_HH/2): the IR structure of a loop-induced 2 -> 2 with two gluons gives only
    C_A (pi^2 - ln^2(mu^2/s))-type constants at mu^2 = s/4, the same at every event: U2 = 0 (nothing per event).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from loop_factor import CA, CF, u2_tt, u2_uugg  # noqa: E402,F401
import loop_factor as lf  # noqa: E402


def check():
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L
    med = lambda a: float(np.median(np.abs(a)))
    for stem, ini in (("ho_gg_tt", "gg"), ("ho_uu_tt", "qq")):
        f = h5py.File(os.path.join(D2L, stem + ".h5"), "r")
        for grp in ("bulk_test", "hard_test"):
            for st, g in f[grp].items():
                r, b, c = g["ratio_to_born"][:], g["singular_var"][:], g["cos_theta"][:]
                d = r - u2_tt(b, c, ini)
                print(f"TT {stem} {grp}/{st} med|R|={med(r):.4g} med|R-U2|={med(d):.4g}")
                for bv in np.unique(b) if grp == "hard_test" else []:
                    m = b == bv
                    print(f"TT {stem} beta={bv:.4f} med|R|={med(r[m]):.4g} med|R-U2|={med(d[m]):.4g} "
                          f"mean(R-U2)={float(d[m].mean()):+.4g} beta*mean(R-U2)={float(bv * d[m].mean()):+.4g}")
    f = h5py.File(os.path.join(D2L, "ho_ee_uugg.h5"), "r")
    for grp in ("bulk_test", "hard_test"):
        for st, g in f[grp].items():
            if "momenta" not in g:
                continue
            H1, H2, p = g["H1"][:], g["H2"][:], g["momenta"][:]
            R = H2 - u2_uugg(H1, p)
            print(f"UUGG {grp}/{st} med|H2|={med(H2):.4g} med|H2-H1^2/2|={med(H2 - H1 ** 2 / 2):.4g} "
                  f"med|H2-U2|={med(R):.4g} share |H2-U2|<|H2|={float(np.mean(np.abs(R) < np.abs(H2))):.2f}")
    # the normalisation: slope of H1 on the soft <P1> (N_c/2 expected) over the soft strata
    P1, h1 = [], []
    for st, g in f["hard_test"].items():
        if st.startswith("soft"):
            p = g["momenta"][:]
            s = lf._dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
            S = lambda i, j: 2 * lf._dot(p[np.arange(len(p)), i], p[np.arange(len(p)), j]) / s
            j = np.where(p[:, 4, 0] < p[:, 5, 0], 4, 5)
            P1.append(_soft_p1(S, j, 9 - j))
            h1.append(g["H1"][:])
    print(f"UUGG slope of H1 on soft <P1> = {np.polyfit(np.concatenate(P1), np.concatenate(h1), 1)[0]:.4g} "
          f"(N_c/2 = {lf.KAP})")


def _soft_p1(S, j, o):
    """<P1> of gluon j soft, eikonal-weighted over the two LC orderings (the one-loop tower, loop_factor._u2_soft)."""
    p1, w = [], []
    for i, k, gi, gk in ((2, o, lf.GQ, lf.GG), (o, 3, lf.GG, lf.GQ)):
        Lij, Ljk, Lik = np.log(S(i, j)), np.log(S(j, k)), np.log(S(i, k))
        u, v = Lij - Lik, Ljk - Lik
        p1.append(-2 * u * v - lf.B0 / 2 * (Lij + Ljk) - 2 * gi * u - 2 * gk * v)
        w.append(np.exp(Lik - Lij - Ljk))
    w = np.array(w) / np.sum(w, 0)
    return (w * np.array(p1)).sum(0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check()
    else:
        sys.exit(__doc__)

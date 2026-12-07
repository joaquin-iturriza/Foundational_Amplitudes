"""Two-loop U (plan kit_twoloop_data step 12, D828 "two-loop K a later step"): the closed-form part of each KIT two-loop
target's finite remainder that the two-loop IR structure fixes, per event, in KIT's own normalisation, and its check on
KIT's hard strata. Values print to stdout only (KIT data, D809).

    python3 analysis/kit_twoloop/u2.py check

Targets, all two-loop over Born:
  u u~ g g (LC, Catani scheme, mu_R = sqrt s): H2 with H1 given per point. Exponentiation of the IR (Sudakov) logs,
    H = exp(h1 + h2) with h2 free of the leading towers, gives U2 = H1^2 / 2 (the L^4 and L^3 towers of the soft and
    collinear limits, L = ln x or ln y).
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
            H1, H2 = g["H1"][:], g["H2"][:]
            R = H2 - u2_uugg(H1)
            print(f"UUGG {grp}/{st} med|H2|={med(H2):.4g} med|H2-H1^2/2|={med(R):.4g} "
                  f"med(H2/(H1^2/2))={float(np.median(H2 / u2_uugg(H1))):.3g}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check()
    else:
        sys.exit(__doc__)

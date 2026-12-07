"""Two-loop U (plan kit_twoloop_data step 12, D828 "two-loop K a later step"): the closed-form part of each KIT two-loop
target's finite remainder that the two-loop IR structure fixes, per event, in KIT's own normalisation, and its check on
KIT's hard strata. Values print to stdout only (KIT data, D809).

    python3 analysis/kit_twoloop/u2.py check

Targets, all two-loop over Born:
  u u~ g g (LC, Catani scheme, mu_R = sqrt s): H2 with H1 given per point. Exponentiation of the IR (Sudakov) logs,
    H = exp(h1 + h2) with h2 free of the leading towers, gives U2 = H1^2 / 2 (the L^4 and L^3 towers of the soft and
    collinear limits, L = ln x or ln y).
  t t~ (Baernreuther-Czakon-Fiedler finite remainder, mu = m_t, dsigma2/dsigma0 = alpha_s^2 * ratio, one-loop squared
    excluded): the Coulomb 1/beta^2 term. The Sommerfeld factor X/(1 - e^-X), X = D pi alpha_s / beta, has alpha_s^2
    term D^2 pi^2 / (12 beta^2) in |M|^2; the excluded |M1|^2 holds (Re w1)^2 = D^2 pi^2 / (16 beta^2) of it, so
    2Re<M0|M2>/|M0|^2 -> D^2 pi^2 / (48 beta^2), summed over the threshold colour states with their Born fractions
    (q q~: octet; g g: 2/7 singlet + 5/7 octet), D = -<T_t.T_tbar> (singlet C_F, octet C_F - C_A/2). The Coulomb
    phase's square, -(Im w1)^2 ~ ln^2 beta / beta^2, is scheme dependent and not in U2 (check shows what it leaves).
  g g -> H H (hhgrid Virt/Born, mu = m_HH/2): the IR structure of a loop-induced 2 -> 2 with two gluons gives only
    C_A (pi^2 - ln^2(mu^2/s))-type constants at mu^2 = s/4, the same at every event: U2 = 0 (nothing per event).
"""
import os
import sys

import numpy as np

CF, CA = 4.0 / 3.0, 3.0
# threshold colour states (fraction of the Born, D = -<T_t.T_tbar>), as loop_factor.COULOMB
STATES = {"qq": [(1.0, CF - CA / 2)], "gg": [(2.0 / 7, CF), (5.0 / 7, CF - CA / 2)]}


def u2_uugg(H1):
    return 0.5 * np.asarray(H1) ** 2


def u2_tt(beta, ini):
    return sum(f * D ** 2 for f, D in STATES[ini]) * np.pi ** 2 / 48 / np.asarray(beta) ** 2


def check():
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L
    med = lambda a: float(np.median(np.abs(a)))
    TH = {}
    for stem, ini in (("ho_gg_tt", "gg"), ("ho_uu_tt", "qq")):
        f = h5py.File(os.path.join(D2L, stem + ".h5"), "r")
        for grp in ("bulk_test", "hard_test"):
            for st, g in f[grp].items():
                r, b = g["ratio_to_born"][:], g["singular_var"][:]
                u = u2_tt(b, ini)
                for bv in np.unique(b) if grp == "hard_test" else []:
                    m = b == bv
                    print(f"TT {stem} {st} beta={bv:.4f} beta2*R={float(np.mean(r[m] * bv ** 2)):.4g} "
                          f"beta2*U2={float(u[m][0] * bv ** 2):.4g} med|R|={med(r[m]):.4g} med|R-U2|={med(r[m] - u[m]):.4g}")
                if grp == "hard_test" and st.startswith("threshold"):
                    TH.setdefault(stem, []).append((b, r))
                if grp == "bulk_test":
                    print(f"TT {stem} bulk med|R|={med(r):.4g} med|R-U2|={med(r - u):.4g}")
    for stem, ini in (("ho_gg_tt", "gg"), ("ho_uu_tt", "qq")):
        # Coulomb-phase check: beta^2 R (cos theta averaged per beta line, beta <= 0.1) fitted as a L^2 + b L + k,
        # L = ln beta; the phase's square predicts a = -sum f D^2 / 4
        b = np.concatenate([x for x, _ in TH[stem]]); r = np.concatenate([y for _, y in TH[stem]])
        bv = np.unique(b[b <= 0.1]); y = np.array([np.mean(r[b == v]) * v ** 2 for v in bv]); L = np.log(bv)
        A = np.stack([L ** 2, L, np.ones_like(L)], 1)
        co = np.linalg.lstsq(A, y, rcond=None)[0]
        print(f"TTFIT {stem} a={co[0]:.4g} (predicted {-sum(f * D ** 2 for f, D in STATES[ini]) / 4:.4g}) b={co[1]:.4g} "
              f"k={co[2]:.4g} (pi^2/48 sum f D^2 = {sum(f * D ** 2 for f, D in STATES[ini]) * np.pi ** 2 / 48:.4g}) "
              f"max resid={float(np.abs(A @ co - y).max()):.3g} over {len(bv)} lines")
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

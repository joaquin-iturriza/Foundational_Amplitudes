"""Two-loop U (plan kit_twoloop_data step 12, D828 "two-loop K a later step"): the closed-form part of each KIT two-loop
target's finite remainder that the two-loop IR structure fixes, per event, in KIT's own normalisation, and its check on
KIT's hard strata. Values print to stdout only (KIT data, D809).

    python3 analysis/kit_twoloop/u2.py check
    python3 analysis/kit_twoloop/u2.py check2  U2 against its version 2 (twoloop_constants.u2v2_*, loop_r step 30): per stratum
                                               med|R|, the spread and the slope in the stratum's logarithm
    python3 analysis/kit_twoloop/u2.py fig     u u~ g g: med|R| per stratum against its depth, R = H2, H2 - H1^2/2,
                                               H2 - U2 (spec, figure and caption in the gitignored backups/.../u2/)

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


def check2():
    import h5py
    import twoloop_constants as tc
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L

    def row(name, L, arms):
        out = []
        for a, r in arms.items():
            q = np.percentile(r, [16, 84])
            k = np.abs(r - np.median(r)) < 5 * (q[1] - q[0])      # slope only: a few points of the deepest strata are off by orders of magnitude; count printed
            sl = np.polyfit(L[k], r[k], 1, cov=True) if np.ptp(L) > 0.1 and k.sum() > 9 else None
            out.append(f"{a}: med|R|={np.median(np.abs(r)):.4g} spread={(q[1] - q[0]) / 2:.3g}"
                       + (f" slope={sl[0][0]:+.3g}+-{np.sqrt(sl[1][0, 0]):.2g} ({(~k).sum()} of {k.size} points out)" if sl else ""))
        print(name, " | ".join(out))

    for stem in ("ho_gg_tt", "ho_uu_tt", "ho_gg_hh", "ho_ee_uugg"):
        with h5py.File(os.path.join(D2L, stem + ".h5"), "r") as f:
            for grp in ("bulk_test", "hard_test"):
                for st, g in f[grp].items():
                    v = g["singular_var"][:]
                    if stem == "ho_ee_uugg":
                        H1, H, p = g["H1"][:], g["H2"][:], g["momenta"][:]
                        old, new, L = u2_uugg(H1, p), tc.u2v2_uugg(H1, p), np.log(np.maximum(v, 1e-12))
                    elif "ratio_to_born" not in g:
                        continue
                    elif stem == "ho_gg_hh":
                        H, old, new, L = g["ratio_to_born"][:], 0 * v, tc.u2v2_hh(v), np.log(v ** 2)
                    else:
                        ini = "gg" if stem == "ho_gg_tt" else "qq"
                        H, c, L = g["ratio_to_born"][:], g["cos_theta"][:], np.log(v)
                        old, new = u2_tt(v, c, ini), tc.u2v2_tt(v, c, ini)
                    row(f"{stem} {grp}/{st}", L, {"V2": H, "V2-U2": H - old, "V2-U2v2": H - new})


def _soft_p1(S, j, o):
    """<P1> of gluon j soft over the two LC orderings (loop_factor._soft_orderings, the one-loop tower)."""
    p1, _, w = lf._soft_orderings(S, j, o)
    return (w * p1).sum(0)


def fig():
    """Three panels (soft x, g -> g g y, q -> q g y): each stratum's median |R| at its events' median depth, R = H2,
    H2 - H1^2/2, H2 - U2; the caption written from the plotted values (bulk_test and the azimuth scans named in it)."""
    import json
    import subprocess
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L, KIT
    out = os.path.join(KIT, "u2")
    os.makedirs(out, exist_ok=True)
    f = h5py.File(os.path.join(D2L, "ho_ee_uugg.h5"), "r")
    arms = {"h2": r"$H_2$", "h1": r"$H_2-H_1^2/2$", "u2": r"$H_2-U_2$"}
    rec, extra, ns = [], {}, set()
    for grp in ("bulk_test", "hard_test"):
        for st, g in f[grp].items():
            if "momenta" not in g:
                continue
            H1, H2, p = g["H1"][:], g["H2"][:], g["momenta"][:]
            m = {"h2": np.median(np.abs(H2)), "h1": np.median(np.abs(H2 - H1 ** 2 / 2)),
                 "u2": np.median(np.abs(H2 - u2_uugg(H1, p)))}
            kind = next((k for k in ("soft", "coll_gg", "coll_qg") if st.startswith(k)), None)
            if kind is None:
                extra[st] = m
                continue
            ns.add(len(H2))
            x = float(np.median(g["singular_var"][:]))
            rec += [{"panel": ("soft", "coll_gg", "coll_qg").index(kind), "arm": a, "x": x, "y": float(v)} for a, v in m.items()]
    spec = {"kind": "panels", "out": os.path.join(out, "u2_uugg_strata"), "records": rec, "sharey": False,
            "xscale": "log", "yscale": "log", "process": r"$e^+e^-\to u\bar u gg$", "legend": "upper right",
            "ylabel": r"$\mathrm{med}\,|R|$",
            "panels": [{"label": "", "xlabel": r"$x=2E_{g,\min}/\sqrt{s}$"}, {"label": "", "xlabel": r"$y=s_{gg}/s$"},
                       {"label": "", "xlabel": r"$y=s_{qg}/s$"}],
            "arms": {"h2": {"label": arms["h2"], "color": "grey", "marker": "o"},
                     "h1": {"label": arms["h1"], "color": "blue", "marker": "s"},
                     "u2": {"label": arms["u2"], "color": "green", "marker": "^"}}}
    sp = os.path.join(out, "u2_uugg_strata.spec.json")
    json.dump(spec, open(sp, "w"), indent=1)
    sys.stdout.flush()   # our lines out before plot.py writes to the same stdout
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "plot.py"), sp], check=True)
    g3 = lambda d: ", ".join(f"{arms[a]} {d[a]:.3g}" for a in arms)
    cap = ("Median $|R|$ against the stratum's depth, for KIT's leading-colour $e^+e^-\\to u\\bar u gg$ two-loop hard "
           "function $H_2$ (over the Born, Catani scheme, $\\mu_R=\\sqrt{s}$, $n_f=5$), one point per hard_test stratum "
           f"({'/'.join(map(str, sorted(ns)))} events, one decade each, at the median of its events' $x$ or $y$). Left: soft strata, $x$ the soft gluon's "
           "energy fraction; middle: $g\\to gg$ collinear, $y=s_{gg}/s$; right: $q\\to qg$ collinear, $y=s_{qg}/s$. "
           "Legend: " + "; ".join(f"{v}: $R={v[1:-1]}$" for v in arms.values()) + ", with $H_1$ KIT's one-loop hard "
           "function and $U_2=H_1^2/2+(N_c/2)^2\\langle P_2\\rangle$ the closed-form two-loop running-coupling and cusp "
           "towers of the soft and collinear limits. Not on the axes: " +
           "; ".join(f"{k.replace('_', ' ')}: {g3(v)}" for k, v in extra.items()) + ".")
    open(sp.replace(".spec.json", ".caption.txt"), "w").write(cap + "\n")
    print(sp.replace(".spec.json", ".png"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["fig"]:
        fig()
    elif sys.argv[1:2] == ["check"]:
        check()
    elif sys.argv[1:2] == ["check2"]:
        check2()
    else:
        sys.exit(__doc__)

"""Sanity checks of KIT's two-loop datasets (plan kit_twoloop_data; Joaquin 2026-12-04: "Can you look into the 2 loop
data? Make sure it makes sense, show me how it looks like, etc?").

Reads the local, confidential copy (backups/kit_2026-12-04/data, gitignored; nothing leaves this machine) and writes
every number to backups/kit_2026-12-04/derived/checks.json (gitignored too: the numbers are KIT's data).

    .venv-cpu/bin/python analysis/kit_twoloop/checks.py
"""
import json, os, subprocess, sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import twoloop_constants as TC  # noqa: E402  (published constants: the one file allowed to hold them)
# the data sits in the main checkout's gitignored backups/, also when this runs from a worktree
_common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout.strip()
KIT = os.path.join(os.path.dirname(_common), "backups", "kit_2026-12-04")
D2L = os.path.join(KIT, "ho_amp")   # the files under neutral names (D816): links made locally, gitignored
BENCH = os.path.join(KIT, "data", "hardps", "hardps_benchmark", "data", "full", "ee_uugg.h5")
OUT = os.path.join(KIT, "derived")


def groups(h):
    """{'split/stratum': group} of a file."""
    return {f"{s}/{t}": h[s][t] for s in h for t in h[s]}


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def kin_checks(p, masses):
    """Momentum conservation, on-shell masses and CM frame of (N, n, 4) momenta, incoming first (two)."""
    s = mdot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    bal = p[:, :2].sum(1) - p[:, 2:].sum(1)
    m = np.sqrt(np.abs(mdot(p, p)))
    return {"max_rel_balance": float(np.abs(bal).max() / np.sqrt(s).min()),
            "max_abs_mass_err_GeV": float(np.abs(m - np.asarray(masses)).max()),
            "max_rel_total_3mom": float(np.abs(p[:, :2, 1:].sum(1)).max() / np.sqrt(s).min()),
            "sqrt_s_range_GeV": [float(np.sqrt(s).min()), float(np.sqrt(s).max())]}


def born_tt(channel, beta, c):
    """born_A of the README (dsigma0/dcos = alpha_s^2/m^2 * born_A/2) from the textbook spin- and colour-averaged LO:
    dsigma/dcos = beta/(32 pi s) |M|^2bar, |M|^2bar = g^4 X, so born_A = pi beta (1-beta^2) X / 4 (m^2/s = (1-b^2)/4).
    X: q qbar (4/9)(t1^2 + t2^2 + rho/2); g g (1/(6 t1 t2) - 3/8)(t1^2 + t2^2 + rho - rho^2/(4 t1 t2)),
    t1,2 = (1 -+ beta cos)/2, rho = 1 - beta^2 (Nason, Dawson, Ellis; ESW Eq. 10.12)."""
    t1, t2, rho = (1 - beta * c) / 2, (1 + beta * c) / 2, 1 - beta ** 2
    X = (4 / 9) * (t1 ** 2 + t2 ** 2 + rho / 2) if channel == "uu" else \
        (1 / (6 * t1 * t2) - 3 / 8) * (t1 ** 2 + t2 ** 2 + rho - rho ** 2 / (4 * t1 * t2))
    return np.pi * beta * rho * X / 4


def sig_digits(x):
    """How many significant digits each value carries (up to 15)."""
    out = np.zeros(x.size, int)
    for i, v in enumerate(x):
        for k in range(1, 16):
            if v == 0 or abs(float(f"{v:.{k - 1}e}") - v) <= 1e-12 * abs(v):
                out[i] = k
                break
        else:
            out[i] = 16
    return out


def threshold_bcf(channel, b, c, R):
    """A2/A0 below beta = 0.1 against the threshold expansion of arXiv:1312.6279: Eq. (27) for q q~ (its 1/beta^2,
    ln(beta)/beta and 1/beta terms, octet only, n_l = 5, n_h = 1), Eq. (24) and (25)'s 1/beta^2 terms for g g (singlet and
    symmetric octet weighted by their Born at threshold, Eq. (28): 2/7 and 5/7). Their amplitudes are in alpha_s/(2 pi),
    so R = (2 pi)^-2 x their braces x pi^2 C. What is left, minus a fit of the beta^0 logs (ln^2, ln, const, with
    cos theta), is read as its rms: at the data's 5 digits for an exact match."""
    CF, CA, nl, nh, l2, pi = TC.CF, TC.CA, 5, 1, np.log(2), np.pi
    m = b <= 0.1
    b, c, R = b[m], c[m], R[m]
    L = np.log(b)
    lead = (L ** 2 + 2 * l2 * L + l2 ** 2 - pi ** 2 / 12) / b ** 2
    if channel == "uu":
        C = CF - CA / 2
        one = ((CA * (-31 / 6 + 2 * l2) + CF * (3 - 4 * l2) + 4 / 3 * nl) * L + CA * (131 / 18 - 43 / 6 * l2 + 2 * l2 ** 2 - pi ** 2 / 4)
               + CF * (-8 + 6 * l2 - 6 * l2 ** 2 + 7 * pi ** 2 / 12) - 8 / 9 * nh + nl * (-10 / 9 + 2 * l2)) / b
        sing = C * pi ** 2 * (-C * lead + one) / (2 * pi) ** 2
        smooth = [L ** 2, L, np.ones_like(L), c ** 2 * L ** 2, c * L, c, c ** 2]
    else:   # only the 1/beta^2 term is printed in a form read here; the 1/beta terms are fitted
        sing = -pi ** 2 * (2 / 7 * CF ** 2 + 5 / 7 * (CF - CA / 2) ** 2) * lead / (2 * pi) ** 2
        smooth = [L / b, 1 / b, L ** 2, L, np.ones_like(L), c ** 2 * L ** 2, c ** 2 * L, c ** 2]
    out = {}
    for name, S in (("with_expansion", sing), ("without", 0 * sing)):
        X = np.c_[tuple(smooth)]
        res = R - S
        co = np.linalg.lstsq(X, res, rcond=None)[0]
        out[name] = {"rms_after_smooth_fit": float(np.sqrt(np.mean((res - X @ co) ** 2)))}
    out["n"], out["max_abs_R"] = int(b.size), float(np.abs(R).max())
    return out


def tt(channel):
    h = h5py.File(os.path.join(D2L, f"ho_{channel}_tt.h5"), "r")
    G = groups(h)
    r = {"counts": {k: int(g["twoloop_A"].shape[0]) for k, g in G.items()}}
    cat = {k: np.concatenate([g[k][:] for g in G.values()]) for k in
           ("twoloop_A", "born_A", "ratio_to_born", "A_nl0", "A_nl1", "A_nl2", "singular_var", "cos_theta")}
    p = np.concatenate([g["momenta"][:] for g in G.values()])
    r["n_total"] = int(p.shape[0])
    r["kin"] = kin_checks(p, [0, 0, 173, 173])
    s = mdot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    beta = np.sqrt(1 - 4 * 173 ** 2 / s)
    t = mdot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])
    cos = (t - 173 ** 2 + s / 2) / (s * beta / 2)       # t = m^2 - s/2 (1 - beta cos), incoming 1 along +z
    r["max_abs_beta_vs_singular_var"] = float(np.abs(beta - cat["singular_var"]).max())
    r["max_abs_cos_vs_cos_theta"] = float(np.abs(cos - cat["cos_theta"]).max())
    b = cat["singular_var"]
    lines = np.unique(np.round(b, 6))
    r["beta_lines"] = {"n": int(lines.size), "first": lines[:4].tolist(), "last": lines[-3:].tolist(),
                       "nodes_per_line": sorted(set(int((np.round(b, 6) == L).sum()) for L in lines))}
    r["splits_beta"] = {k: sorted(set(np.round(g["singular_var"][:], 4).tolist()))[:3] + ["..."] +
                        sorted(set(np.round(g["singular_var"][:], 4).tolist()))[-2:] for k, g in G.items()}
    ba = born_tt(channel, cat["singular_var"], cat["cos_theta"])
    rel = cat["born_A"] / ba - 1
    r["born_vs_textbook"] = {"max_abs_rel": float(np.abs(rel).max()), "median_rel": float(np.median(rel))}
    r["threshold_vs_bcf"] = threshold_bcf(channel, cat["singular_var"], cat["cos_theta"], cat["ratio_to_born"])
    r["ratio_vs_A_over_born"] = float(np.abs(cat["ratio_to_born"] / (cat["twoloop_A"] / cat["born_A"]) - 1).max())
    nl = cat["A_nl0"] + 5 * cat["A_nl1"] + 25 * cat["A_nl2"]
    r["nl_sum_median_rel"] = float(np.median(np.abs(nl / cat["twoloop_A"] - 1)))
    r["nl_sum_max_abs_rel"] = float(np.abs(nl - cat["twoloop_A"]).max() / np.abs(cat["twoloop_A"]).max())
    r["sig_digits_twoloop_A"] = np.bincount(sig_digits(cat["twoloop_A"]), minlength=8)[1:8].tolist()
    r["frac_negative_all"] = float((cat["twoloop_A"] < 0).mean())
    r["frac_negative_by_split"] = {k: float((g["twoloop_A"][:] < 0).mean()) for k, g in G.items()}
    # threshold: the two-loop Coulomb term makes ratio ~ 1/beta^2; beta^2 * ratio per beta line (median over cos)
    thr = {}
    for L in lines[:16]:
        m = np.round(b, 6) == L
        thr[f"{L:.4f}"] = {"med_ratio": float(np.median(cat["ratio_to_born"][m])),
                           "med_b2_ratio": float(np.median(L ** 2 * cat["ratio_to_born"][m]))}
    r["threshold_lines"] = thr
    r["ratio_range"] = [float(cat["ratio_to_born"].min()), float(cat["ratio_to_born"].max())]
    return r


def hh():
    h = h5py.File(os.path.join(D2L, "ho_gg_hh.h5"), "r")
    G = groups(h)
    r = {"counts": {k: int(g["virt_fin_noas"].shape[0]) for k, g in G.items()}}
    p = np.concatenate([g["momenta"][:] for g in G.values()])
    r["kin"] = kin_checks(p, [0, 0, 125, 125])
    mhh = np.sqrt(mdot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1]))
    sv = np.concatenate([g["singular_var"][:] for g in G.values()])
    r["max_abs_mHH_vs_singular_var_GeV"] = float(np.abs(mhh - sv).max())
    r["mHH_range_by_split"] = {k: [float(g["singular_var"][:].min()), float(g["singular_var"][:].max())]
                               for k, g in G.items()}
    r["cos_range_by_split"] = {k: [float(g["cos_theta"][:].min()), float(g["cos_theta"][:].max())]
                               for k, g in G.items()}
    v = np.concatenate([g["virt_fin_noas"][:] for g in G.values()])
    e = np.concatenate([g["virt_fin_noas_err"][:] for g in G.values()])
    r["frac_virt_negative"] = float((v < 0).mean())
    r["n_virt_negative_by_split"] = {k: int((g["virt_fin_noas"][:] < 0).sum()) for k, g in G.items()}
    r["median_virt_err_by_split"] = {k: float(np.median(g["virt_fin_noas_err"][:])) for k, g in G.items()}
    re = np.abs(e / v)
    r["rel_err_virt"] = {"median": float(np.median(re)), "q99": float(np.quantile(re, 0.99))}
    r["rel_err_virt_by_split"] = {k: float(np.median(np.abs(g["virt_fin_noas_err"][:] / g["virt_fin_noas"][:])))
                                  for k, g in G.items()}
    # ratio = Virt_full/Born, virt_fin_noas = Virt_full/alpha_s^2, so born*ratio/virt_fin_noas = alpha_s^2(m_HH/2)
    wb = {k: g for k, g in G.items() if "born" in g}
    mb = np.concatenate([g["singular_var"][:] for g in wb.values()])
    a2 = np.concatenate([g["born"][:] * g["ratio_to_born"][:] / g["virt_fin_noas"][:] for g in wb.values()])
    a = np.sqrt(a2)
    edges = [250, 300, 400, 600, 900, 1300, 1600]
    r["implied_alpha_s"] = {f"{lo}-{hi}": {"median": float(np.median(a[(mb >= lo) & (mb < hi)])),
                                           "rel_spread_q84_q16": float(np.subtract(*np.quantile(a[(mb >= lo) & (mb < hi)], [.84, .16])) / np.median(a[(mb >= lo) & (mb < hi)]))}
                            for lo, hi in zip(edges[:-1], edges[1:]) if ((mb >= lo) & (mb < hi)).any()}
    r["alpha_s_2loop_running_mHH_over_2"] = {str(m): alpha_s(m / 2) for m in (300, 500, 750, 1100, 1450)}
    rat = np.concatenate([g["ratio_to_born"][:] for g in wb.values()])
    r["ratio_range"] = [float(rat.min()), float(rat.max())]
    r["frac_ratio_negative"] = float((rat < 0).mean())
    r["ratio_rel_err"] = float(np.median(np.concatenate([np.abs(g["ratio_to_born_err"][:] / g["ratio_to_born"][:])
                                                         for g in wb.values()])))
    # grid: distinct m_HH and cos values of the bulk and threshold points
    grid = [g for k, g in G.items() if k in ("bulk_train/bulk", "bulk_test/bulk", "hard_test/top_threshold_mHH_340_360")]
    m6 = np.concatenate([g["singular_var"][:] for g in grid])
    c6 = np.concatenate([g["cos_theta"][:] for g in grid])
    r["main_grid"] = {"n": int(m6.size), "n_mHH": int(np.unique(np.round(m6, 3)).size),
                     "n_cos": int(np.unique(np.round(c6, 6)).size),
                     "mHH_lines_340_360": np.unique(np.round(m6[(m6 >= 340) & (m6 < 360)], 3)).tolist()}
    return r


def alpha_s(mu, amz=TC.AMZ, mz=TC.MZ, nf=5):
    """Two-loop running alpha_s (nf=5, no thresholds), the reference for the implied alpha_s of the HH grid."""
    b0, b1 = (33 - 2 * nf) / (12 * np.pi), (153 - 19 * nf) / (24 * np.pi ** 2)
    L = np.log(mu ** 2 / mz ** 2)
    a = amz / (1 + b0 * amz * L)
    return float(a - b1 / b0 * a ** 2 * np.log(1 + b0 * amz * L))


def pairs_y(p):
    """s_ij/s of the five singular pairs of e+ e- -> u u~ g g, (u,g1) (u,g2) (u~,g1) (u~,g2) (g1,g2)."""
    s = mdot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    return {f"{a}{b}": 2 * mdot(p[:, i], p[:, j]) / s for (a, i), (b, j) in
            [(("u", 2), ("g1", 4)), (("u", 2), ("g2", 5)), (("ub", 3), ("g1", 4)), (("ub", 3), ("g2", 5)),
             (("g1", 4), ("g2", 5))]}


def uugg():
    h = h5py.File(os.path.join(D2L, "ho_ee_uugg.h5"), "r")
    G = groups(h)
    summ = json.load(open(os.path.join(D2L, "ho_ee_uugg_summary.json")))["strata"]
    r = {"counts": {k: int(g["H2"].shape[0]) for k, g in G.items()}}
    r["n_total"] = sum(r["counts"].values())
    r["counts_vs_summary_mismatch"] = {k: [r["counts"][k], summ[k]["n"]] for k in G if r["counts"][k] != summ[k]["n"]}
    r["frac_H2_neg"] = {k: float((g["H2"][:] < 0).mean()) for k, g in G.items()}
    r["frac_H2_neg_vs_summary_max_abs"] = float(max(abs(r["frac_H2_neg"][k] - summ[k]["frac_H2_negative"]) for k in G))
    acc = {}
    for k, g in G.items():
        a, hp = g["accuracy_estimate"][:], g["went_high_precision"][:].astype(bool)
        acc[k] = {"n_minus1": int((a == -1).sum()), "frac_above_1e-3": float((a > 1e-3).mean()),
                  "frac_above_1": float((a > 1).mean()), "all_above_1_high_precision": bool(hp[a > 1].all())}
    r["accuracy_estimate"] = acc
    r["frac_high_precision"] = {k: float(g["went_high_precision"][:].mean()) for k, g in G.items()}
    nf = {"H1": [], "H2": []}
    for g in G.values():
        nf["H1"].append(np.abs(g["H1_nf0"][:] + 5 * g["H1_nf1"][:] - g["H1"][:]) / np.abs(g["H1"][:]))
        nf["H2"].append(np.abs(g["H2_nf0"][:] + 5 * g["H2_nf1"][:] + 25 * g["H2_nf2"][:] - g["H2"][:]) / np.abs(g["H2"][:]))
    r["nf_sum_max_rel"] = {k: float(np.concatenate(v).max()) for k, v in nf.items()}
    p = np.concatenate([g["momenta"][:] for g in G.values()])
    r["kin"] = kin_checks(p, [0] * 6)
    # benchmark: same momenta and the same MadGraph tree at benchmark_row
    B = h5py.File(BENCH, "r")
    bm, bp = 0.0, 0.0
    for k, g in G.items():
        row = g["benchmark_row"][:]
        srt = np.argsort(row)
        mb = B[k]["momenta"][row[srt]][np.argsort(srt)]
        bp = max(bp, float(np.abs(mb - g["momenta"][:]).max()))
        eb = B[k]["me2"][row[srt]][np.argsort(srt)]
        bm = max(bm, float(np.abs(eb / g["me2_mg_full_colour"][:] - 1).max()))
    r["benchmark_max_abs_momentum_diff_GeV"] = bp
    r["benchmark_max_rel_me2_diff"] = bm
    crashed = [l.strip().rsplit(":", 1) for l in open(os.path.join(D2L, "ho_ee_uugg_crashed.txt")) if l.strip()]
    r["crashed_rows_absent"] = all(int(i) not in set(G[k]["benchmark_row"][:].tolist()) for k, i in crashed)
    r["crashed_rows_n"] = len(crashed)
    # leading-colour Born against the MadGraph full-colour tree
    q = np.concatenate([g["born_lc"][:] / g["me2_mg_full_colour"][:] for g in G.values()])
    r["born_lc_over_mg"] = {"min": float(q.min()), "q01": float(np.quantile(q, .01)), "median": float(np.median(q)),
                            "q99": float(np.quantile(q, .99)), "max": float(q.max())}
    # the colour envelope: |M|^2_FC ~ N_c(|A12|^2+|A21|^2) - |A12+A21|^2/N_c, LC keeps the first term, so
    # LC/FC lies in [1, N_c^2/(N_c^2-2)] = [1, 9/7] and B_LC/|M|^2_FC = c x LC/FC with c the libraries' normalisation
    r["born_lc_over_mg"].update({"max_over_min": float(q.max() / q.min()), "colour_envelope": 9 / 7,
                                 # an estimate of c: a Born with no couplings, photon exchange only, at MadGraph's alpha and alpha_s
                                 "c_if_no_couplings_photon_only": float(1 / ((4 * np.pi / TC.ALPHA_EM_INV) ** 2 * (4 * np.pi * TC.AMZ) ** 2 * (2 / 3) ** 2))})
    # singular_var against the momenta; bulk cut
    sv = {}
    for k, g in G.items():
        pk = g["momenta"][:]
        y = pairs_y(pk)
        if "soft" in k:
            x = 2 * pk[:, 4:, 0].min(1) / 1000.0
        elif "coll_gg" in k or "azimuth" in k:
            x = y["g1g2"]
        elif "coll_qg" in k:   # the split pair, not always the smallest q-g invariant: the closest of the four
            ys = np.array([y[c] for c in ("ug1", "ug2", "ubg1", "ubg2")])
            x = ys[np.abs(ys / g["singular_var"][:] - 1).argmin(0), np.arange(ys.shape[1])]
        else:
            x = np.min(list(y.values()), 0)
        sv[k] = float(np.abs(x / g["singular_var"][:] - 1).max())
    r["singular_var_vs_momenta_max_rel"] = sv
    yb = pairs_y(G["bulk_train/bulk"]["momenta"][:])
    r["bulk_train_min_y"] = float(np.min(list(yb.values())))
    # limits: soft and collinear medians per stratum
    lim = {}
    for k, g in G.items():
        if k.startswith("hard_test") and "azimuth" not in k or k.startswith("bulk"):
            H1, H2 = g["H1"][:], g["H2"][:]
            lim[k] = {"med_H1": float(np.median(H1)), "med_H2": float(np.median(H2)),
                      "med_H2_over_H1sq_half": float(np.median(H2 / (H1 ** 2 / 2))),
                      "med_singular_var": float(np.median(g["singular_var"][:])),
                      "med_accuracy_estimate": float(np.median(g["accuracy_estimate"][:])),
                      "max_accuracy_estimate": float(np.max(g["accuracy_estimate"][:]))}
    r["limits"] = lim
    # isolated values: |H2| above 100 times its stratum's median |H2|
    odd = {}
    for k, g in G.items():
        H2 = g["H2"][:]
        for i in np.flatnonzero(np.abs(H2) > 100 * np.median(np.abs(H2))):
            odd[f"{k}:{int(g['benchmark_row'][i])}"] = {
                "H2": float(H2[i]), "H2_nf": [float(g[f"H2_nf{j}"][i]) for j in range(3)], "H1": float(g["H1"][i]),
                "singular_var": float(g["singular_var"][i]), "accuracy_estimate": float(g["accuracy_estimate"][i]),
                "next_largest_abs_H2": float(np.sort(np.abs(H2))[-2]), "median_abs_H2": float(np.median(np.abs(H2)))}
    for key, o in odd.items():
        g = G[key.rsplit(":", 1)[0]]
        o["H2_over_half_H1sq"] = o["H2"] / (o["H1"] ** 2 / 2)
        o["stratum_median_H2_over_half_H1sq"] = float(np.median(g["H2"][:] / (g["H1"][:] ** 2 / 2)))
        o["stratum_median_H2_nf"] = [float(np.median(g[f"H2_nf{j}"][:])) for j in range(3)]
    r["H2_isolated_values"] = odd
    # the bulk's sign of H2: by the event's smallest s_ij/s and by the sign of H1
    g = G["bulk_train/bulk"]
    H1, H2, y = g["H1"][:], g["H2"][:], g["singular_var"][:]
    # the collinear strata: H1, H2 and their ratio per decade; q->qg sign of H2 by the splitting fraction z;
    # B_LC/|M|^2_FC in the deepest strata (q->qg: one colour ordering singular, LC/FC -> N_c^2/(N_c^2-1) = 9/8;
    # g->gg: A12+A21 not singular, LC/FC -> 1)
    coll = {}
    for k, g in G.items():
        if k.startswith("hard_test/coll_"):
            h1, h2 = g["H1"][:], g["H2"][:]
            coll[k] = {"H1_q10_q50_q90": np.quantile(h1, [.1, .5, .9]).tolist(),
                       "H2_q10_q50_q90": np.quantile(h2, [.1, .5, .9]).tolist(), "frac_H2_pos": float((h2 > 0).mean()),
                       "frac_H1_pos": float((h1 > 0).mean()), "med_H2_over_half_H1sq": float(np.median(h2 / (h1 ** 2 / 2))),
                       "med_born_lc_over_mg": float(np.median(g["born_lc"][:] / g["me2_mg_full_colour"][:]))}
            if "coll_qg" in k:
                z = g["z"][:]
                coll[k]["frac_H2_pos_by_z"] = {f"{lo}-{hi}": float((h2[(z >= lo) & (z < hi)] > 0).mean())
                                               for lo, hi in ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8)) if ((z >= lo) & (z < hi)).any()}
    deep = "1e-07_1e-06"
    coll["qg_over_gg_med_born_ratio_deepest"] = (coll[f"hard_test/coll_qg_y_{deep}"]["med_born_lc_over_mg"]
                                                 / coll[f"hard_test/coll_gg_y_{deep}"]["med_born_lc_over_mg"])
    r["collinear"] = coll
    r["bulk_H2_sign"] = {"frac_pos_by_ymin": {f"{lo}-{hi}": float((H2[(y >= lo) & (y < hi)] > 0).mean())
                                              for lo, hi in ((0.01, 0.02), (0.02, 0.04), (0.04, 0.08), (0.08, 1))},
                         "frac_pos_H1_pos": float((H2[H1 > 0] > 0).mean()), "frac_pos_H1_neg": float((H2[H1 < 0] > 0).mean()),
                         "H2_q10_q50_q90": np.quantile(H2, [.1, .5, .9]).tolist()}
    # azimuthal scans: phi values per group, and how many sit at phi = 0, pi
    az = {}
    for k, g in G.items():
        if "azimuth" in k:
            grp, phi = g["group"][:], g["phi"][:]
            az[k] = {"groups": int(np.unique(grp).size), "per_group": sorted(set(np.bincount(grp)[np.unique(grp)].tolist())),
                     "n_phi_0": int((phi == 0).sum()), "n_phi_pi": int((np.abs(phi - np.pi) < 1e-9).sum()),
                     "n_distinct_phi": int(np.unique(np.round(phi, 9)).size)}
            planar, m1 = (phi == 0) | (np.abs(phi - np.pi) < 1e-9), g["accuracy_estimate"][:] == -1
            az[k].update({"n_planar": int(planar.sum()), "n_accuracy_minus1": int(m1.sum()),
                          "n_planar_and_minus1": int((planar & m1).sum()),
                          "phi_of_nonplanar_minus1": sorted(set(np.round(phi[m1 & ~planar], 4).tolist()))})
    r["azimuth"] = az
    return r


def overlap():
    """Our own pools of the same processes (analysis/kit_twoloop/ours.py, read on lxplus) against KIT's Born:
    t t~ through the same textbook formula (our MadLoop Born B = 16 pi^2 alpha_s^2 X), g g -> H H our loop-induced
    |M|^2 over KIT's Born.grid interpolated (Clough-Tocher in m_HH, abs cos theta) at our points."""
    f = os.path.join(OUT, "ours_site.json")
    if not os.path.exists(f):
        return {"missing": f}
    ours, r = json.load(open(f)), {}
    for name, ch in (("gg_ttbar_nlo_345-1000GeV", "gg"), ("uubar_ttbar_nlo_362-1000GeV", "uu")):
        v = ours[name]
        s, c, m = np.array(v["sqrt_s"]) ** 2, np.array(v["cos"]), v["mass"]
        b = np.sqrt(1 - 4 * m * m / s)
        X = born_tt(ch, b, c) * 4 / (np.pi * b * (1 - b ** 2))
        q = np.array(v["born"]) / (16 * np.pi ** 2 * np.array(v["alphas"]) ** 2 * X) - 1
        vb = np.array(v["target"]) / np.array(v["born"])
        r[name] = {"n": int(q.size), "m_t": m, "born_over_textbook_minus_1": {
            "min": float(q.min()), "median": float(np.median(q)), "max": float(q.max())},
            "median_by_cos": {f"{lo},{hi}": float(np.median(q[(c >= lo) & (c < hi)]))
                              for lo, hi in ((-1, -.5), (-.5, 0), (0, .5), (.5, 1.01))},
            "one_loop_V_over_B": {"q01": float(np.quantile(vb, .01)), "median": float(np.median(vb)),
                                  "q99": float(np.quantile(vb, .99)), "frac_negative": float((vb < 0).mean())}}
    from scipy.interpolate import CloughTocher2DInterpolator
    h = h5py.File(os.path.join(D2L, "ho_gg_hh.h5"), "r")
    G = [h[k] for k in ("bulk_train/bulk", "bulk_test/bulk", "hard_test/top_threshold_mHH_340_360")]
    pts = np.concatenate([np.c_[g["singular_var"][:], g["cos_theta"][:]] for g in G])
    born = np.concatenate([g["born"][:] for g in G])
    interp = CloughTocher2DInterpolator(pts, np.log(born))
    # the interpolation's own error: built on the train points, read at the bulk-test points against their stored Born
    tr, te = h["bulk_train/bulk"], h["bulk_test/bulk"]
    it = CloughTocher2DInterpolator(np.c_[tr["singular_var"][:], tr["cos_theta"][:]], np.log(tr["born"][:]))
    e = np.exp(it(te["singular_var"][:], te["cos_theta"][:])) / te["born"][:] - 1
    e = e[np.isfinite(e)]
    interp_check = {"n": int(e.size), "median_abs": float(np.median(np.abs(e))), "frac_above_0.05": float((np.abs(e) > .05).mean()),
                    "frac_above_0.1": float((np.abs(e) > .1).mean()), "max_abs": float(np.abs(e).max())}
    from scipy.spatial import cKDTree
    scale = np.array([100.0, 0.1])   # GeV in m_HH, units of cos theta: one grid spacing scale each
    dte, _ = cKDTree(np.c_[tr["singular_var"][:], tr["cos_theta"][:]] / scale).query(
        np.c_[te["singular_var"][:], te["cos_theta"][:]] / scale)
    v = ours["v4_gg_hh_loop_250-6000GeV"]
    mhh, c, a = np.array(v["sqrt_s"]), np.abs(np.array(v["cos"])), np.array(v["alphas"])
    kb = np.exp(interp(mhh, c))
    ok = np.isfinite(kb)
    a_kit = np.array([alpha_s(x / 2) for x in mhh])
    q = np.array(v["target"]) / kb * (a_kit / a) ** 2   # both at alpha_s(m_HH/2): the rest is a convention factor
    dq, _ = cKDTree(pts / scale).query(np.c_[mhh, c] / scale)
    e_all = np.exp(it(te["singular_var"][:], te["cos_theta"][:])) / te["born"][:] - 1
    fin = np.isfinite(e_all)
    by_dist = {f"nn_below_{cut}": {"ours_n": int((ok & (dq < cut)).sum()),
                                    "ours_frac_off_by_0.05": float((np.abs(q[ok & (dq < cut)] - 1) > .05).mean()),
                                    "interp_test_n": int((fin & (dte < cut)).sum()),
                                    "interp_test_frac_above_0.05": float((np.abs(e_all[fin & (dte < cut)]) > .05).mean())}
               for cut in (0.02, 0.05, 0.1, 0.2, np.inf)}
    edges = [250, 300, 340, 360, 400, 500, 700, 1000, 1300, 1600]
    r["v4_gg_hh_loop_250-6000GeV"] = {"n": int(mhh.size), "n_in_kit_grid": int(ok.sum()), "interp_check": interp_check,
        "frac_off_by_0.05": float((np.abs(q[ok] - 1) > .05).mean()), "frac_off_by_0.1": float((np.abs(q[ok] - 1) > .1).mean()),
        "median_all": float(np.median(q[ok])),
        "off_by_distance_to_grid_node": by_dist,
        "alphas_range": [float(a.min()), float(a.max())],
        "ours_over_kit_born_at_alpha_s_mHH_over_2": {f"{lo}-{hi}": {
            "n": int(((mhh >= lo) & (mhh < hi) & ok).sum()),
            "median": float(np.median(q[(mhh >= lo) & (mhh < hi) & ok])),
            "rel_q84_q16_half": float(np.subtract(*np.quantile(q[(mhh >= lo) & (mhh < hi) & ok], [.84, .16])) / 2
                                      / np.median(q[(mhh >= lo) & (mhh < hi) & ok]))}
            for lo, hi in zip(edges[:-1], edges[1:]) if ((mhh >= lo) & (mhh < hi) & ok).sum() > 5}}
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {"gg_tt": tt("gg"), "uu_tt": tt("uu"), "gg_hh": hh(), "ee_uugg_lc": uugg(), "ours": overlap()}
    f = os.path.join(OUT, "checks.json")
    json.dump(out, open(f, "w"), indent=1)
    print("wrote", f)
    print(json.dumps(out))   # last line: the JSON tools/verify_claims.py reads


if __name__ == "__main__":
    main()

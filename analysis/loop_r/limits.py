"""Which universal one-loop terms survive in V/B on our own one-loop pools (plan loop_r; Joaquin 2026-12-04, D805:
"we want something a la R that handles loops"). Truth only, no model.

Per pool, per event: c0 = V/B (the stored target over its Born sidecar, which carry the same alpha_s/2pi; minus
C_F(3 ln(s/m^2)+5) for pools made before D111 that stored it), mu^2 = s
(tools/nlo_conventions.py). Against it, the closed-form universal terms:
  * massless legs, colour correlations known (<= 3 coloured partons, or u u~ -> d d~ through one s-channel gluon):
    U = -<I>_0/B, the eps^0 part of Catani-Seymour's I-operator at mu^2 = s,
        U = sum_{I != J} (T_I.T_J / T_I^2) [T_I^2 (l_IJ^2/2 - pi^2/3) + gamma_I l_IJ + gamma_I + K_I],  l_IJ = ln(s/s_IJ),
    and the residual r = c0 - U (flat in every limit when I's logs are all that grows);
  * five coloured partons (u u~ -> d d~ g): the limit coefficients, colour-diagonal there: soft gluon,
    c0 ~ -C_A ln^2(1/x_g); quark-gluon collinear, c0 ~ T_q.T_g ln^2(s/s_qg) = -C_A/2 ln^2(s/s_qg);
  * a heavy pair at threshold (Coulomb): beta c0 -> -<T_Q.T_Qbar> pi^2 (colour singlet C_F, octet -1/6, g g -> t t~ at
    threshold 2/7 singlet + 5/7 octet);
  * a heavy pair at high energy (Sudakov): c0 ~ a L^2 + b L + c, L = ln(s/m_t^2), expected a = C_F (one C_F/2 per heavy
    leg; an expectation from colour conservation).

    python3 analysis/loop_r/limits.py collect   # a CPU job on CC (site_python) -> data/limits.json
    python3 analysis/loop_r/limits.py summary   # the fitted coefficients against their closed forms (last line JSON)
    python3 analysis/loop_r/limits.py forward   # the forward (Regge) read's L^2 coefficients, noise and pulls (JSON)
    python3 analysis/loop_r/limits.py plot      # tools/plot.py specs -> figs/
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "limits.json")
FIGS = os.path.join(HERE, "figs")

CF, CA, TR, NF = 4.0 / 3.0, 3.0, 0.5, 5
GAM = {"q": 1.5 * CF, "g": (11 * CA - 4 * TR * NF) / 6.0}
KAP = {"q": (3.5 - np.pi ** 2 / 6) * CF, "g": (67.0 / 18 - np.pi ** 2 / 6) * CA - 10.0 / 9 * TR * NF}
CAS = {"q": CF, "g": CA}
SOFT_X0_SCAN = (0.3, 0.5, 0.7)   # the redesigned switch's scan: the flat range of the unswitched term ends near 0.6
SOFT_X0 = 0.1   # data.target_loop_factor_soft_x0 as proposed: part 1's soft-fit window x_g < 0.1
MT = 172.5      # the pools' top mass (tools/nlo_conventions.py MT)
FWD_Y = 0.2     # forward window min(|t|,|u|)/s < 0.2 (L > 1.6): the lowest two of part 1's y_min bins on u u~ -> d d~ and up
D111 = "2026-10-24T15:22"   # pools made before it stored the mass-scheme shift (tools/nlo_virtual_pipeline.stored_shift_mass)

# name, window, file tag, kind: "I" exact I-operator, "soft" limit coefficients, "heavy" Coulomb + Sudakov
POOLS = [
    ("ee_uu_nlo", "25-1000", "", "I"),                      # control: c0 = C_F(pi^2-8) at every event
    ("v4_epem_ccxg_nlo", "30-6000", "", "I"),
    ("uubar_Zg_nlo", "96-1000", "", "I"),
    ("uubar_ddbar_qcdborn_nlo", "25-1000", "", "I"),
    ("uubar_ZZ_nlo", "192-1000", "", "I"),
    ("uubar_ddbarg_qcdborn_nlo", "25-1000", "_smix", "soft"),
    ("v4_ddx_ttx_nlo__thr", "345-431", "", "heavy"),
    ("v4_ddx_ttx_nlo__hi", "431-50000", "", "heavy"),
    ("uubar_ttbar_qcdborn_nlo", "345-1000", "", "heavy"),
    ("v4_gg_ttx_nlo__thr", "345-431", "", "heavy"),
    ("v4_gg_ttx_nlo__hi", "431-50000", "", "heavy"),
    ("gg_ttbar_nlo", "345-1000", "", "heavy"),
]
# -<T_Q.T_Qbar> of the heavy pair's colour state at threshold, by the initial state
COULOMB = {"qq": -1.0 / 6, "gg": 2.0 / 7 * CF + 5.0 / 7 * (CF - CA / 2), "ee": CF}
# u u~ -> d d~ through one s-channel gluon: <T_I.T_J>/B in the row order (u, u~, d, d~), from explicit SU(3) generators
# (colour conservation: every row sums to 0); self-checked in _cmatrix
_UUDD = np.array([[CF, 1 / 6, -7 / 6, -1 / 3], [1 / 6, CF, -1 / 3, -7 / 6],
                  [-7 / 6, -1 / 3, CF, 1 / 6], [-1 / 3, -7 / 6, 1 / 6, CF]])


def _dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def ctype(pdg):
    a = abs(int(pdg))
    return "q" if 1 <= a <= 6 else "g" if a == 21 else None


def _cmatrix(pdg):
    """<T_I.T_J>/B over the coloured legs (indices into the row), None when the Born's colour is not one structure."""
    col = [i for i, p in enumerate(pdg) if ctype(p)]
    ty = [ctype(pdg[i]) for i in col]
    if len(col) == 2:
        M = np.array([[CF, -CF], [-CF, CF]]) if ty == ["q", "q"] else None
    elif len(col) == 3 and sorted(ty) == ["g", "q", "q"]:
        M = np.array([[CAS[a] if i == j else (CA / 2 - CF if a == b == "q" else -CA / 2)
                       for j, b in enumerate(ty)] for i, a in enumerate(ty)])
    elif list(pdg) == [2, -2, 1, -1]:
        M = _UUDD
    else:
        M = None
    if M is not None:
        assert np.allclose(M.sum(1), 0), "colour conservation"
    return col, ty, M


def u_ioperator(p, pdg, s):
    """U = -<I>_0/B per event (massless coloured legs, mu^2 = s)."""
    col, ty, M = _cmatrix(pdg)
    U = np.zeros(len(s))
    for a, I in enumerate(col):
        for b, J in enumerate(col):
            if a == b:
                continue
            l = np.log(s / np.abs(2 * _dot(p[:, I], p[:, J])))
            t = ty[a]
            U += M[a, b] / CAS[t] * (CAS[t] * (l ** 2 / 2 - np.pi ** 2 / 3) + GAM[t] * l + GAM[t] + KAP[t])
    return U


def u_variants(p, pdg, s):
    """the I-operator's double logs alone, U_dl = sum_{I != J} <T_I.T_J>/B l_IJ^2 / 2 (no gamma l single logs: those
    come from expanding gamma_I/eps with (mu^2/s_IJ)^eps, a convention the poles do not fix), and U_dls = U_dl plus the
    one-loop soft current's cross term for one gluon g between two quarks i, j (Catani-Grazzini: the double log is
    -(C_A/2)(l_ig + l_jg - l_ij)^2, the pair sum keeps only -(C_A/2)(l_ig^2 + l_jg^2 - l_ij^2))"""
    col, ty, M = _cmatrix(pdg)
    L = {(I, J): np.log(s / np.abs(2 * _dot(p[:, I], p[:, J]))) for I in col for J in col if I != J}
    dl = sum(M[a, b] * L[I, J] ** 2 / 2 for a, I in enumerate(col) for b, J in enumerate(col) if a != b)
    out = {"dl": dl}
    if sorted(ty) == ["g", "q", "q"]:
        g = col[ty.index("g")]
        i, j = [k for k in col if k != g]
        li, lj, lij = L[i, g], L[j, g], L[i, j]
        cross = -CA * (li * lj - li * lij - lj * lij + lij ** 2)
        out["dls"] = dl + cross
        # the cross term switched on only where the gluon is soft, as loop_factor.py's soft_x0 branch (Joaquin
        # 2026-12-05: "Why wouldn't be able to add the factor when it matters and not when it doesn't?")
        xg = 2 * _dot(p[:, g], p[:, 0] + p[:, 1]) / s
        out["dlsw"] = dl + cross / (1 + (xg / SOFT_X0) ** 4)
        # the switch scan (plan loop_r, dead end of x0 = 0.1): the unswitched term's V/B - U is flat to x_g ~ 0.6
        for x0 in SOFT_X0_SCAN:
            out[f"dlsw{int(round(10 * x0))}"] = dl + cross / (1 + (xg / x0) ** 4)
    return out


def _forward(p, s, ys, rs):
    """the high-energy forward (Regge) read of a 2 -> 2 pool, each side apart (their colour flows differ on u u~ -> d d~):
    each y against L = ln(s/|t|) where |t| < |u| and against L = ln(s/|u|) where |u| < |t|, t = (p_1 - p_3)^2,
    u = (p_1 - p_4)^2, and y = a L^2 + b L + c fitted where that invariant over s is below FWD_Y (all sqrt s, and
    sqrt s > 500 GeV, the upper half of the pools' 1 TeV range: the change of a between the two windows is the
    design's measured systematic for the mass power corrections)"""
    t = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
    u = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    out = {}
    for side, v, m0 in (("t", t, t < u), ("u", u, u <= t)):
        L = np.log(s / v)
        # V/B less the quark-exchange forward limit of massless q q~ -> gamma gamma, C_F (L^2 - 3L) (hep-ph/0201274
        # eqs. 3.8, 3.10 expanded at t -> 0, mu^2 = s; the L^2 term also from quark reggeization, hep-ph/0201240)
        ys = dict(ys, c0_R=ys["c0"] - CF * (L ** 2 - 3 * L))
        # the universal double log taken out alone, so what is left shows its L dependence: C_F L^2 (q q~ -> V V) and,
        # past U_dl, the (7/6) L^2 of u u~ -> d d~'s t side (loop_factor.py forward)
        ys["c0_mCF"] = ys["c0"] - CF * L ** 2
        if "r_dl" in ys:
            ys["r_dl_m76"] = ys["r_dl"] - 7.0 / 6.0 * L ** 2
        out["L_bins_" + side] = _binned(L[m0], {k: y[m0] for k, y in ys.items()})
        out["L_max_" + side] = float(L[m0].max())
        for tag, m in (("fit_", m0 & (L > np.log(1 / FWD_Y))), ("fit_hi_", m0 & (L > np.log(1 / FWD_Y)) & (rs > 500))):
            o = out[tag + side] = {"n": int(m.sum()), "what": f"y = a L^2 + b L + c, L = ln(s/|{side}|), |{side}|/s < {FWD_Y}"
                                   + (", sqrt s > 500 GeV" if "hi" in tag else "")}
            if m.sum() > 50:
                for k, y in ys.items():
                    o["coef_" + k], o["err_" + k] = _fit(L[m], y[m])
                for k in ("c0_mCF", "r_dl_m76"):   # a straight line b L + c: is anything quadratic left?
                    if k in ys:
                        o["lin_" + k], o["lin_err_" + k] = _fit(L[m], ys[k][m], deg=1)
    return out


def _threshold(x, ys, half=100.0, extra=None, nboot=200, seed=0):
    """the internal top-pair threshold (D821) in an invariant x = sqrt(s_prop): equal-width bins over 2m_t +- 100 GeV, and
    y = c + b d + a d^2 + B beta_- + A beta_+ fitted there, d = x - 2m_t, beta_-+ = sqrt(max(0, +-(4m_t^2/x^2 - 1))): a
    top loop in a gluon propagator gives Re Pi a square-root branch below threshold (B) and, to leading order in beta,
    only an imaginary part above it (A ~ 0). extra (N, k): further regressors that soak up the angular spread of y at fixed
    x (u u~ -> d d~: the forward logs), so B's std shrinks; "resolvable": 3 std(B) < pi, the closed-form size on d d~
    (an injected pi beta_- moves B by exactly pi: the fit is linear)"""
    lo, hi = 2 * MT - half, 2 * MT + half
    nb = int(round(2 * half / 10))   # 10 GeV bins
    m = (x > lo) & (x < hi)
    out = {"n": int(m.sum()), "half": half, "edges": [float(e) for e in np.linspace(lo, hi, nb + 1)]}
    if m.sum() < 50 * nb:   # at least 50 events a bin on average (the fits' minimum elsewhere in this file)
        return out
    xm = x[m]
    idx = np.digitize(xm, out["edges"]) - 1
    out["x"] = [float(np.median(xm[idx == k])) if (idx == k).any() else None for k in range(nb)]
    out["nb"] = [int((idx == k).sum()) for k in range(nb)]
    for k, y in ys.items():
        out[k + "_q50"] = [float(np.median(y[m][idx == j])) if (idx == j).any() else None for j in range(nb)]
        # the fit is least squares, so it is drawn over bin means (repo-reviewer 2026-12-05)
        out[k + "_mean"] = [float(np.mean(y[m][idx == j])) if (idx == j).any() else None for j in range(nb)]
        out[k + "_sem"] = [_sem(y[m][idx == j]) for j in range(nb)]
    r = 4 * MT ** 2 / xm ** 2 - 1
    X = np.stack([np.ones_like(xm), xm - 2 * MT, (xm - 2 * MT) ** 2, np.sqrt(np.clip(r, 0, None)),
                  np.sqrt(np.clip(-r, 0, None))], 1)
    if extra is not None:
        X = np.concatenate([X, extra[m]], 1)
    rng = np.random.default_rng(seed)
    for k, y in ys.items():
        yy = y[m]
        c = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = np.std([np.linalg.lstsq(X[j], yy[j], rcond=None)[0]
                    for j in (rng.integers(0, len(yy), len(yy)) for _ in range(nboot))], 0)
        out["fit_" + k] = {"B": float(c[3]), "B_err": float(e[3]), "A": float(c[4]), "A_err": float(e[4]),
                           "resolvable": bool(3 * e[3] < np.pi), "coef": [float(v) for v in c[:5]],
                           "what": "c, b, a, B, A" + (" (+ the extra regressors' coefficients, not stored)" if extra is not None else "")}
        if extra is not None:   # bin means of y less the extra regressors' part: what the drawn curve c..A describes
            ya = yy - X[:, 5:] @ c[5:]
            out["fit_" + k]["mean_adj"] = [float(np.mean(ya[idx == j])) if (idx == j).any() else None for j in range(nb)]
            out["fit_" + k]["sem_adj"] = [_sem(ya[idx == j]) for j in range(nb)]
    return out


def _sem(y):
    """standard error of a bin mean, None for a bin of fewer than two events"""
    return float(np.std(y, ddof=1) / np.sqrt(len(y))) if len(y) > 1 else None


def _thr3(x, ys, extra=None):
    """the threshold read at 2m_t +- 100 GeV, and at +-60 and +-150 GeV as its window-stability check"""
    out = _threshold(x, ys, extra=extra)
    out["windows"] = {str(h): {k: v for k, v in _threshold(x, ys, half=h, extra=extra).items() if k.startswith("fit_") or k == "n"}
                      for h in (60.0, 150.0)}
    return out


def _thresholds(p, pdg, s, ys, rs):
    """the internal top-pair threshold reads (D821) of the pools with a gluon propagator in the Born or a loop-only
    s-channel: u u~ -> d d~ (s_hat, |cos theta*| < 1 - 2 FWD_Y: the forward windows left out), u u~ -> d d~ g (s_hat and s_dd~),
    u u~ -> Z g (s_hat, the quark triangle g* -> Z g); none for the others"""
    out = {}
    pdg = [int(x) for x in pdg]
    if pdg == [2, -2, 1, -1]:
        cos = np.abs(1 - 2 * np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])) / s)   # massless 2->2: |t| = s(1-cos)/2
        m = cos < 1 - 2 * FWD_Y   # outside the forward windows (|t|, |u| > FWD_Y s)
        lt = np.log(np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])) / s)
        lu = np.log(np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3])) / s)
        ang = np.stack([lt, lu, lt ** 2, lu ** 2, lt * lu], 1)   # the angular logs of the one-loop 2 -> 2 (hep-ph/0010212)
        out["shat_central"] = _thr3(rs[m], {k: y[m] for k, y in ys.items()}, extra=ang[m])
    elif pdg == [2, -2, 1, -1, 21]:
        out["shat"] = _thr3(rs, ys)
        out["s_ddbar"] = _thr3(np.sqrt(np.abs(_dot(p[:, 2] + p[:, 3], p[:, 2] + p[:, 3]))), ys)
    elif pdg == [2, -2, 23, 21]:
        out["shat"] = _thr3(rs, ys)
    return out


def _fit(x, y, deg=2, nboot=200, seed=0):
    """least-squares polynomial coefficients (highest first) and their bootstrap std over events"""
    c = np.polyfit(x, y, deg)
    rng = np.random.default_rng(seed)
    bs = [np.polyfit(x[i], y[i], deg) for i in (rng.integers(0, len(x), len(x)) for _ in range(nboot))]
    return [float(v) for v in c], [float(v) for v in np.std(bs, 0)]


def _binned(x, ys, nb=12, logx=True):
    """equal-count bins of x: median x, n and the 16/50/84% quantiles of each y"""
    o = np.argsort(x)
    out = {"x": [], "n": []}
    for idx in np.array_split(o, nb):
        out["x"].append(float(np.median(x[idx])))
        out["n"].append(int(idx.size))
        for k, y in ys.items():
            for q in (16, 50, 84):
                out.setdefault(f"{k}_q{q}", []).append(float(np.percentile(y[idx], q)))
            out.setdefault(f"{k}_mean", []).append(float(np.mean(y[idx])))
            out.setdefault(f"{k}_sem", []).append(_sem(y[idx]))
    return out


def _load(name, win, tag):
    import datagen
    sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
    import nlo_conventions as C
    rows, born, used = [], [], []
    for role, d in (("train", datagen.train_cache_dir()), ("val", datagen.frozen_dir()), ("test", datagen.frozen_dir())):
        f = os.path.join(d, f"{name}_{win}GeV_{role}{tag}_amplitudes.npy")
        bp = f[:-4] + ".born.npy"
        if not (os.path.exists(f) and os.path.exists(bp)):
            continue
        a = np.asarray(np.load(f, mmap_mode="r"), dtype=np.float64)
        b = np.asarray(np.load(bp, mmap_mode="r"), dtype=np.float64).reshape(-1)
        assert b.size == len(a), f"{bp}: {b.size} rows, pool {len(a)}"
        rec = f + ".recipe.json"
        r = json.load(open(rec)) if os.path.exists(rec) else {}
        rows.append(a); born.append(b); used.append({"file": os.path.basename(f), "n": len(a),
                                                       "per_event_alphas": bool(r.get("per_event_alphas")),
                                                       "created": r.get("created"), "m_finals": r.get("m_finals"),
                                                       "mass_shift": r.get("mass_shift")})
    assert rows, f"no pool with a Born sidecar for {name}_{win}{tag}"
    a, b = np.concatenate(rows), np.concatenate(born)
    n = (a.shape[1] - 1) // 5
    p = a[:, :4 * n].reshape(-1, n, 4)
    pdg = [int(v) for v in a[0, 4 * n:5 * n]]
    assert np.all(a[:, 4 * n:5 * n] == a[0, 4 * n:5 * n]), "one PDG row per pool"
    P = p[:, 0] + p[:, 1]
    s = _dot(P, P)
    c0 = a[:, -1] / b
    # per-role conventions, applied row by row
    i0 = 0
    for u in used:
        sl = slice(i0, i0 + u["n"]); i0 += u["n"]
        # no alpha_s division: per_event_alphas pools carry alpha_s/2pi in V and in their Born sidecar alike, so V/B is
        # c0 itself (e+e- -> u u~: V/B = C_F(pi^2-8) = 2.49 on every row, par:vob_pools; dividing gave 166 here)
        m = next((m for m in (u["m_finals"] or []) if m and m > 0), 0.0)
        # a pool tools/unshift_pools.py corrected records mass_shift "none" (experiment._reshift_mass_scheme)
        u["shift"] = bool(m and u["created"] and u["created"][:16] < D111 and not name.startswith("v3_")
                          and u["mass_shift"] != "none")
        if u["shift"]:
            c0[sl] -= C.heavy_quark_scheme_shift(s[sl], m)
    return p, pdg, s, c0, used


def collect_one(name, win, tag, kind):
    p, pdg, s, c0, used = _load(name, win, tag)
    out = {"pdg": pdg, "files": used, "n": int(len(s)), "c0_median": float(np.median(c0))}
    rs = np.sqrt(s)
    out["sqrts"] = {"lo": float(rs.min()), "hi": float(rs.max())}
    P = p[:, 0] + p[:, 1]
    col = [i for i, q in enumerate(pdg) if ctype(q)]
    pairs = [(i, j) for k, i in enumerate(col) for j in col[k + 1:] if not (i < 2 and j < 2)]
    if kind in ("I", "soft") and not pairs:
        # every coloured parton incoming (u u~ -> Z Z): U is one constant (s_12 = s), no soft or collinear limit;
        # read against sqrt s and cos theta* of the first final particle
        ys = {"c0": c0}
        if _cmatrix(pdg)[2] is not None:
            U = u_ioperator(p, pdg, s)
            ys["r"] = c0 - U
            for k, v in u_variants(p, pdg, s).items():
                ys["r_" + k] = c0 - v
            out["U_median"] = float(np.median(U))
        k3 = p[:, 2, 1:]   # three-momentum of the first final (events in the partonic CM up to a z boost)
        bz = P[:, 3] / P[:, 0]
        g = 1 / np.sqrt(1 - bz ** 2)
        pz = g * (p[:, 2, 3] - bz * p[:, 2, 0])          # boosted to the CM along z
        cos = pz / np.sqrt(k3[:, 0] ** 2 + k3[:, 1] ** 2 + pz ** 2)
        out["sqrts_bins"] = _binned(rs, ys)
        out["cos_bins"] = _binned(cos, ys)
        out["has_U"] = "r" in ys
        if len(pdg) == 4:
            out["forward"] = _forward(p, s, ys, rs)
        return out
    if kind in ("I", "soft"):
        y = np.stack([np.abs(2 * _dot(p[:, i], p[:, j])) / s for i, j in pairs], 1)
        ymin, which = y.min(1), y.argmin(1)
        ys = {"c0": c0}
        if kind == "I":
            out["has_U"] = _cmatrix(pdg)[2] is not None
            U = u_ioperator(p, pdg, s)
            ys["r"] = c0 - U
            for k, v in u_variants(p, pdg, s).items():
                ys["r_" + k] = c0 - v
            out["U_median"] = float(np.median(U))
        out["ymin"] = _binned(ymin, ys)
        out["sqrts_bins"] = _binned(rs, ys)
        if len(pdg) == 4:
            out["forward"] = _forward(p, s, ys, rs)
        out["threshold"] = _thresholds(p, pdg, s, ys, rs)
        g = [i for i in col if i >= 2 and ctype(pdg[i]) == "g"]
        if len(g) == 1:
            g = g[0]
            xg = 2 * _dot(p[:, g], P) / s
            out["xg"] = _binned(xg, ys)
            # the soft end resolved: equal-count bins over x_g < 3 x0 (the switch's weight there 1/82) alone, 50 a bin
            if (xg < 3 * SOFT_X0).sum() > 12 * 50:
                lo = xg < 3 * SOFT_X0
                out["xg_low"] = _binned(xg[lo], {k: v[lo] for k, v in ys.items()})
            # soft: a gluon well apart from every coloured leg, c0 against L = ln(1/x_g)
            ang = np.stack([s * np.abs(2 * _dot(p[:, g], p[:, k])) / (4 * _dot(p[:, g], P) * _dot(p[:, k], P))
                            for k in col if k != g], 1).min(1)
            m = (xg < 0.1) & (ang > 0.1)
            out["soft_fit"] = {"n": int(m.sum()), "xg_min": float(xg[m].min()) if m.any() else None,
                               "expect_a": -CA, "what": "c0 = a L^2 + b L + c, L = ln(1/x_g); x_g < 0.1, min angle factor > 0.1"}
            if m.sum() > 50:
                out["soft_fit"]["coef"], out["soft_fit"]["err"] = _fit(np.log(1 / xg[m]), c0[m])
                for k in [k for k in ys if k.startswith("r")]:
                    out["soft_fit"]["coef_" + k], out["soft_fit"]["err_" + k] = _fit(np.log(1 / xg[m]), ys[k][m])
            # quark-gluon collinear: the smallest pair is (quark, gluon), the gluon hard
            # quark-gluon collinear: a small angle factor a_qg = s s_qg / ((2p_q.P)(2p_g.P)) = (1-cos theta_qg)/2 at
            # hard energies; a small s_qg alone is mostly a soft parton (the fiducial cuts bound the angle)
            qs = [k for k in col if k != g]
            aq = np.stack([s * np.abs(2 * _dot(p[:, g], p[:, k])) / (4 * _dot(p[:, g], P) * _dot(p[:, k], P)) for k in qs], 1)
            xq = np.stack([2 * _dot(p[:, k], P) / s for k in qs], 1)
            amin, xqm = aq.min(1), xq[np.arange(len(s)), aq.argmin(1)]
            out["angle_qg_min"] = float(amin.min())
            out["angle_qg"] = _binned(amin, ys)
            m = (xg > 0.2) & (xqm > 0.2) & (amin < 0.05)
            out["coll_fit"] = {"n": int(m.sum()), "expect_a": -CA / 2,
                               "what": "c0 = a l^2 + b l + c, l = ln(1/a_qg); a_qg < 0.05, x_g, x_q > 0.2"}
            if m.sum() > 50:
                out["coll_fit"]["coef"], out["coll_fit"]["err"] = _fit(np.log(1 / amin[m]), c0[m])
                for k in [k for k in ys if k.startswith("r")]:
                    out["coll_fit"]["coef_" + k], out["coll_fit"]["err_" + k] = _fit(np.log(1 / amin[m]), ys[k][m])
    if kind == "heavy":
        t = [i for i, q in enumerate(pdg) if abs(q) == 6]
        m2 = _dot(p[:, t[0]], p[:, t[0]])
        beta = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None))
        L = np.log(s / m2)
        out["m_t"] = float(np.sqrt(np.median(m2)))
        out["beta"] = _binned(beta, {"c0": c0, "bc0": beta * c0})
        out["L"] = _binned(L, {"c0": c0})
        ini = "gg" if pdg[0] == 21 else "qq"
        m = beta < 0.15
        out["coulomb_fit"] = {"n": int(m.sum()), "expect_A": float(COULOMB[ini] * np.pi ** 2),
                              "what": "beta c0 = A + B beta + C beta^2, beta < 0.15; coef and err in the order C, B, A (np.polyfit, highest power first)"}
        if m.sum() > 50:
            out["coulomb_fit"]["coef"], out["coulomb_fit"]["err"] = _fit(beta[m], beta[m] * c0[m])
        m = rs > 2000
        out["sudakov_fit"] = {"n": int(m.sum()), "expect_a": CF, "what": "c0 = a L^2 + b L + c, L = ln(s/m_t^2), sqrt s > 2 TeV"}
        if m.sum() > 50:
            out["sudakov_fit"]["coef"], out["sudakov_fit"]["err"] = _fit(L[m], c0[m])
    return out


def site_collect(names=()):
    import traceback
    out = {}
    for name, win, tag, kind in POOLS:
        if names and name not in names:
            continue
        try:
            out[name + tag] = dict(collect_one(name, win, tag, kind), kind=kind)
        except Exception:   # one pool's failure never ends the read of the others; its traceback is the record
            out[name + tag] = {"error": traceback.format_exc()[-1500:]}
    return out


SITE = r'''
import json, sys
from analysis.loop_r.limits import site_collect
print("LOOPR " + json.dumps(site_collect(sys.argv[1:])))
'''


def collect():
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    d = site_python(SITE, [], "LOOPR", job=True, timeout=3000)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(d, open(OUT, "w"), indent=1)
    print(json.dumps(summary(d)))


FIG_POOLS = ["uubar_ZZ_nlo", "uubar_ddbar_qcdborn_nlo", "uubar_ddbarg_qcdborn_nlo", "uubar_Zg_nlo"]


def _same(a, b, path=""):
    """the keys of the earlier read a that b changed (b may add keys): a deterministic re-read must change none"""
    if isinstance(a, dict):
        return [x for k in a for x in (_same(a[k], b[k], path + "/" + k) if k in b else [path + "/" + k])]
    if isinstance(a, list):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in _same(u, v, f"{path}[{i}]")] if len(a) == len(b) else [path]
    return [] if a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-9 * max(1, abs(a))) else [path]


def collect_fig():
    """the forward and threshold figures' re-read (eval-only, REREAD of ccj_17f1ee9dfc09): the same pools and code plus
    the universal-part keys and the bin means' standard errors, merged into data/limits.json once every earlier key
    is reproduced"""
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    d = site_python(SITE, FIG_POOLS, "LOOPR", job=True, timeout=3000)
    old = json.load(open(OUT))
    bad = {k: _same(old[k], d[k]) for k in d}
    assert not any(bad.values()), f"re-read differs from the earlier read: { {k: v[:5] for k, v in bad.items() if v} }"
    old.update(d)
    json.dump(old, open(OUT, "w"), indent=1)


def collect_soft():
    """the switch scan alone: e+e- -> c c~ g, written to data/limits_soft.json"""
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    d = site_python(SITE, ["v4_epem_ccxg_nlo"], "LOOPR", job=True, timeout=1500)
    json.dump(d, open(os.path.join(HERE, "data", "limits_soft.json"), "w"), indent=1)


def summary(d):
    out = {}
    for k, v in d.items():
        if "error" in v:
            out[k] = v["error"]
            continue
        e = {"n": v["n"], "c0_median": v["c0_median"]}
        for f in ("soft_fit", "coll_fit", "coulomb_fit", "sudakov_fit"):
            if f in v and "coef" in v[f]:
                i = 2 if f == "coulomb_fit" else 0   # the constant A of beta c0, else the L^2 coefficient
                e[f] = {"a": v[f]["coef"][i], "a_err": v[f]["err"][i], "n": v[f]["n"],
                        "expect": v[f].get("expect_a", v[f].get("expect_A"))}
                if "coef_r" in v[f]:
                    e[f]["a_resid"], e[f]["a_resid_err"] = v[f]["coef_r"][0], v[f]["err_r"][0]
        if "ymin" in v and "r_q50" in v["ymin"]:
            for key in ("ymin", "xg"):
                if key in v:
                    e[f"{key}_range_c0"] = float(np.ptp(v[key]["c0_q50"]))
                    e[f"{key}_range_r"] = float(np.ptp(v[key]["r_q50"]))
        out[k] = e
    return out


def forward_summary(d):
    """the forward read's L^2 coefficients a (y = a L^2 + b L + c, |t|/s or |u|/s < FWD_Y) per pool, side and window, with
    the design's noise sigma = sqrt(boot std^2 + (a_all - a_hi)^2) (plan loop_r step 4) and the distance to the closed form
    in sigma: C_F on Z Z's c0, 7/6 on d d~'s t-side r_dl; the e+e- -> u u~ control's largest |a|"""
    out = {}
    for k, y, want in (("uubar_ZZ_nlo", "c0", CF), ("uubar_ddbar_qcdborn_nlo", "r_dl", 7.0 / 6.0),
                       ("uubar_ddbar_qcdborn_nlo", "c0", None), ("ee_uu_nlo", "c0", 0.0)):
        f = d[k]["forward"]
        for side in "tu":
            lo, hi = f["fit_" + side], f["fit_hi_" + side]
            a, e, ah = lo["coef_" + y][0], lo["err_" + y][0], hi["coef_" + y][0]
            sig = float(np.hypot(e, a - ah))
            e2 = {"a": a, "a_err": e, "a_hi": ah, "b": lo["coef_" + y][1], "b_hi": hi["coef_" + y][1], "three_sigma": 3 * sig, "a_hi_err": hi["err_" + y][0], "sigma": sig, "n": lo["n"], "n_hi": hi["n"]}
            if want is not None and k != "ee_uu_nlo" and (k, side) != ("uubar_ddbar_qcdborn_nlo", "u"):   # d d~ u side: measured only
                e2["want"], e2["pull"] = want, (a - want) / sig
            out.setdefault(k, {}).setdefault(y, {})[side] = e2
    out["ee_uu_nlo"]["max_abs_a"] = max(abs(f[w + s]["coef_c0"][0]) for f in [d["ee_uu_nlo"]["forward"]]
                                        for w in ("fit_", "fit_hi_") for s in "tu")
    # the earlier read on the same pools (cos theta* of the first final, never fitted): Z Z's c0 median in its most
    # forward bin and the largest bin median over |cos theta*| < 0.6
    cb = d["uubar_ZZ_nlo"]["cos_bins"]
    out["earlier"] = {"zz_c0_q50_forward": max(cb["c0_q50"][0], cb["c0_q50"][-1]),
                      "zz_cos_forward": max(abs(cb["x"][0]), abs(cb["x"][-1])),
                      "zz_c0_q50_central_max": max(q for x, q in zip(cb["x"], cb["c0_q50"]) if abs(x) < 0.6)}
    out["CF"] = CF
    return out


PROC = {"ee_uu_nlo": r"$e^+e^-\to u\bar u$", "v4_epem_ccxg_nlo": r"$e^+e^-\to c\bar cg$", "uubar_Zg_nlo": r"$u\bar u\to Zg$",
        "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$", "uubar_ZZ_nlo": r"$u\bar u\to ZZ$",
        "uubar_ddbarg_qcdborn_nlo_smix": r"$u\bar u\to d\bar dg$"}


TICKS = {"ymin": {"*": [0.1, 0.2, 0.4], "v4_epem_ccxg_nlo": [0.02, 0.05, 0.1, 0.2],
                  "uubar_ddbarg_qcdborn_nlo_smix": [0.01, 0.03, 0.1]},
         "xg": {"*": [0.2, 0.5, 1.0], "v4_epem_ccxg_nlo": [0.3, 0.5, 1.0]}}


def _recs(b, key, arm, panel=None, sx=1.0):
    """binned medians with the 16-84% band as records of tools/plot.py"""
    out = []
    for i, x in enumerate(b["x"]):
        y = b[f"{key}_q50"][i]
        r = {"arm": arm, "x": x * sx, "y": y, "yerr": [max(y - b[f"{key}_q16"][i], 0), max(b[f"{key}_q84"][i] - y, 0)]}
        if panel is not None:
            r["panel"] = panel
        out.append(r)
    return out


def _draw(spec, name):
    import subprocess
    os.makedirs(FIGS, exist_ok=True)
    spec["out"] = os.path.join(FIGS, name)
    f = os.path.join(FIGS, name + ".spec.json")
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), f], check=True)


def plot():
    """four figures: the I-operator residual against min s_ij/s and against x_g (one panel per process), the Coulomb
    beta c0 against beta, the high-energy c0 against L = ln(s/m_t^2)"""
    d = json.load(open(OUT))
    arms = {"c0": {"label": r"$V/B$", "color": "blue", "marker": "o"},
            "r": {"label": r"$V/B-U_I$", "color": "vermillion", "marker": "s"},
            "r_dl": {"label": r"$V/B-U_{\rm dl}$", "color": "green", "marker": "^"}}
    for key, xl, name in (("ymin", r"$y_{\min}=\min_{ij}s_{ij}/\hat s$", "resid_ymin"),
                          ("xg", r"$x_g=2p_g\cdot P/\hat s$", "resid_xg")):
        # e+e- -> u u~ has y_min = 1 (one constant, read as a number) and u u~ -> Z g's x_g = 1 - m_Z^2/s is no limit
        skip = {"ymin": {"ee_uu_nlo"}, "xg": {"uubar_Zg_nlo"}}[key]
        names = [k for k in PROC if k in d and key in d[k] and "error" not in d[k] and k not in skip]
        recs = []
        for i, k in enumerate(names):
            recs += _recs(d[k][key], "c0", "c0", i)
            for r in ("r", "r_dl"):
                if r + "_q50" in d[k][key]:
                    recs += _recs(d[k][key], r, r, i)
        _draw({"kind": "panels", "records": recs, "arms": arms, "panels": [{"label": PROC[k], "xticks": TICKS[key].get(k, TICKS[key]["*"])} for k in names],
               "xscale": "log", "xlabel": xl, "ylabel": r"$V/B-U$", "ncols": min(2, len(names)), "sharey": False,
               "room": True, "panel_loc": "lower right", "legend": "upper left"}, name)
    heavy = {"v4_ddx_ttx_nlo__thr": (r"$q\bar q\to t\bar t$", "blue", "o", "qq"),
             "v4_gg_ttx_nlo__thr": (r"$gg\to t\bar t$", "vermillion", "s", "gg")}
    recs, arms = [], {}
    for k, (lab, c, m, ini) in heavy.items():
        if k not in d or "error" in d[k]:
            continue
        arms[k] = {"label": lab, "color": c, "marker": m, "line": None}
        recs += _recs(d[k]["beta"], "bc0", k)
        arms[k + "_th"] = {"label": lab.replace("$", "").join(["$", r"\,:\ -\langle T_t\cdot T_{\bar t}\rangle\pi^2$"]),
                           "color": c, "marker": None, "line": "--"}
        A = COULOMB[ini] * np.pi ** 2
        recs += [{"arm": k + "_th", "x": x, "y": A} for x in (min(d[k]["beta"]["x"]), max(d[k]["beta"]["x"]))]
    _draw({"kind": "metric", "records": recs, "arms": arms, "xscale": "log", "xlabel": r"$\beta=\sqrt{1-4m_t^2/\hat s}$",
           "ylabel": r"$\beta\,V/B$", "legend": "upper left", "room": True}, "coulomb")
    # left: V/B with its fit; right: the fit's L^2 term minus the closed form's, (a - C_F) L^2, with its bootstrap band
    heavy = {"v4_ddx_ttx_nlo__hi": (r"q\bar q\to t\bar t", "blue", "o"), "v4_gg_ttx_nlo__hi": (r"gg\to t\bar t", "vermillion", "s")}
    recs, arms = [], {}
    for k, (lab, c, m) in heavy.items():
        if k not in d or "error" in d[k]:
            continue
        arms[k] = {"label": f"${lab}$", "color": c, "marker": m, "line": None}
        recs += _recs(d[k]["L"], "c0", k, 0)
        f = d[k]["sudakov_fit"]
        if "coef" in f:
            Ls = np.linspace(np.log(2000.0 ** 2 / d[k]["m_t"] ** 2), max(d[k]["L"]["x"]), 20)
            arms[k + "_fit"] = {"label": f"${lab}\,:\ aL^2+bL+c$", "color": c, "marker": None, "line": "--"}
            recs += [{"arm": k + "_fit", "panel": 0, "x": float(x), "y": float(np.polyval(f["coef"], x))} for x in Ls]
            da, ea = f["coef"][0] - CF, f["err"][0]
            arms[k + "_dcf"] = {"label": f"${lab}\,:\ (a-C_F)L^2$", "color": c, "marker": m, "line": "-"}
            recs += [{"arm": k + "_dcf", "panel": 1, "x": float(x), "y": float(da * x * x), "yerr": float(3 * ea * x * x)}
                     for x in Ls[::3]]
    _draw({"kind": "panels", "records": recs, "arms": arms, "panels": [{"label": "", "ylabel": r"$V/B$"},
           {"label": "", "ylabel": r"$(a-C_F)L^2$"}], "xlabel": r"$L=\ln(\hat s/m_t^2)$", "ncols": 2, "sharey": False,
           "legend_each": True, "room": True, "legend": "upper left"}, "sudakov")


def plot_forward():
    """the forward (Regge) read: V/B and V/B less its candidate universal term against L = ln(s_hat/|t|) (resp. |u|),
    one panel per process and side; the bin means (the fits are least squares) with their standard errors; on Z Z and the
    d d~ t side also V/B less the double log alone, with its least-squares line b L + c over the fit window"""
    d = json.load(open(OUT))
    # each arm named by the U it subtracts, so the y axis V/B - U reads as the preprocessing (D946) with that U
    arms = {"c0": {"label": r"$U=0$", "color": "blue", "marker": "o"},
            "c0_R": {"label": r"$U=C_F(L^2-3L)$", "color": "vermillion", "marker": "s"},
            "r_dl": {"label": r"$U=U_{\rm dl}$", "color": "green", "marker": "^"},
            "c0_mCF": {"label": r"$U=C_FL^2$", "color": "purple", "marker": "D", "line": None},
            "r_dl_m76": {"label": r"$U=U_{\rm dl}+\frac{7}{6}L^2$", "color": "purple", "marker": "D", "line": None},
            "lin": {"label": r"$bL+c$", "color": "grey", "marker": None, "line": "--"}}
    panels, recs = [], []
    for k, side, keys, lin, xl in (("uubar_ZZ_nlo", "t", ("c0", "c0_R", "c0_mCF"), "c0_mCF", r"$L=\ln(\hat s/|t|)$"),
                                   ("uubar_ddbar_qcdborn_nlo", "t", ("c0", "r_dl", "r_dl_m76"), "r_dl_m76", r"$L=\ln(\hat s/|t|)$"),
                                   ("uubar_ddbar_qcdborn_nlo", "u", ("c0", "r_dl"), None, r"$L=\ln(\hat s/|u|)$")):
        f = d.get(k, {}).get("forward", {})
        b = f.get("L_bins_" + side)
        if not b:
            continue
        for key in keys:   # the fits are least squares: bin means with their standard errors (a mean may sit outside [q16, q84])
            recs += [{"arm": key, "panel": len(panels), "x": x, "y": y, "yerr": e}
                     for x, y, e in zip(b["x"], b[key + "_mean"], b[key + "_sem"])]
        if lin:   # the straight line over the fit window L > ln(1/FWD_Y)
            c = f["fit_" + side]["lin_" + lin]
            recs += [{"arm": "lin", "panel": len(panels), "x": float(x), "y": float(np.polyval(c, x))}
                     for x in np.linspace(np.log(1 / FWD_Y), max(b["x"]), 20)]
        panels.append({"label": PROC[k], "xlabel": xl, "ylabel": r"$V/B-U$"})
    _draw({"kind": "panels", "records": recs, "arms": arms, "panels": panels, "xlabel": r"$L$", "ylabel": r"$V/B-U$",
           "ncols": len(panels), "sharey": False, "room": True, "legend_each": True, "legend": "upper left"}, "forward")


def plot_threshold():
    """the internal top-pair threshold read: bin-mean V/B against the square root of a Born gluon propagator's
    invariant over 2m_t +- 100 GeV, with the fit c + b d + a d^2 + B beta_- + A beta_+"""
    d = json.load(open(OUT))
    cases = (("uubar_ddbar_qcdborn_nlo", "shat_central", r"$\sqrt{\hat s}$ [GeV]"),
             ("uubar_ddbarg_qcdborn_nlo_smix", "shat", r"$\sqrt{\hat s}$ [GeV]"),
             ("uubar_ddbarg_qcdborn_nlo_smix", "s_ddbar", r"$\sqrt{s_{d\bar d}}$ [GeV]"),
             ("uubar_Zg_nlo", "shat", r"$\sqrt{\hat s}$ [GeV]"))
    arms = {"c0": {"label": r"$V/B$", "color": "blue", "marker": "o", "line": None},
            "c0_adj": {"label": r"$V/B-f(\ell_t,\ell_u)$", "color": "green", "marker": "^", "line": None},
            "fit": {"label": r"$c+b\delta+a\delta^2+B\beta_-+A\beta_+$", "color": "vermillion", "marker": None, "line": "-"}}
    panels, recs = [], []
    for k, key, xl in cases:
        b = d.get(k, {}).get("threshold", {}).get(key, {})
        if "c0_mean" not in b:
            continue
        i = len(panels)
        adj = "mean_adj" in b["fit_c0"]   # d d~: the angular logs' fitted part taken out, its own arm
        ym = b["fit_c0"]["mean_adj"] if adj else b["c0_mean"]
        se = b["fit_c0"]["sem_adj"] if adj else b["c0_sem"]   # the standard error of each bin mean
        recs += [{"arm": "c0_adj" if adj else "c0", "panel": i, "x": x, "y": y, "yerr": e}
                 for x, y, e in zip(b["x"], ym, se) if x is not None]
        c = b["fit_c0"]["coef"]
        for x in np.linspace(2 * MT - 99, 2 * MT + 99, 80):
            r = 4 * MT ** 2 / x ** 2 - 1
            y = c[0] + c[1] * (x - 2 * MT) + c[2] * (x - 2 * MT) ** 2 + c[3] * np.sqrt(max(r, 0)) + c[4] * np.sqrt(max(-r, 0))
            recs.append({"arm": "fit", "panel": i, "x": float(x), "y": float(y)})
        panels.append({"label": PROC[k], "xlabel": xl, "ylabel": r"$V/B-f(\ell_t,\ell_u)$" if adj else r"$V/B$"})
    _draw({"kind": "panels", "records": recs, "arms": arms, "panels": panels, "xlabel": r"$\sqrt{s}$", "ylabel": r"$V/B$",
           "ncols": 2, "sharey": False, "room": True, "legend_each": True, "legend": "upper left",
           "panel_loc": "lower right"}, "threshold")


def plot_soft():
    """the switch scan: binned medians of V/B - U against x_g on e+e- -> c c~ g, over the whole x_g range (the
    spread bar's 12 bins) and over the soft end (x_g < 0.3), one arm per U (data/limits_soft.json)"""
    d = json.load(open(os.path.join(HERE, "data", "limits_soft.json")))["v4_epem_ccxg_nlo"]
    arms = {"r_dl": {"label": r"$V/B-U_{\rm dl}$", "color": "green", "marker": "^"},
            "r_dls": {"label": r"$V/B-U_{\rm dl}-S$", "color": "vermillion", "marker": "s"},
            "r_dlsw": {"label": r"$V/B-U_{\rm dl}-w_{0.1}S$", "color": "grey", "marker": "v"},
            "r_dlsw3": {"label": r"$V/B-U_{\rm dl}-w_{0.3}S$", "color": "sky", "marker": "o"},
            "r_dlsw5": {"label": r"$V/B-U_{\rm dl}-w_{0.5}S$", "color": "orange", "marker": "D"},
            "r_dlsw7": {"label": r"$V/B-U_{\rm dl}-w_{0.7}S$", "color": "purple", "marker": "P"}}
    recs = []
    for i, key in enumerate(("xg", "xg_low")):
        for a in arms:   # medians alone: the spread bar is on the medians, and six 16-84% bands hide each other
            recs += [{"arm": a, "panel": i, "x": x, "y": y} for x, y in zip(d[key]["x"], d[key][a + "_q50"])]
    _draw({"kind": "panels", "records": recs, "arms": arms, "xlabel": r"$x_g=2p_g\cdot P/\hat s$", "ylabel": r"$V/B-U$",
           "panels": [{"label": PROC["v4_epem_ccxg_nlo"], "ylabel": r"$V/B-U$"}, {"label": PROC["v4_epem_ccxg_nlo"], "ylabel": r"$V/B-U$"}],
           "ncols": 2, "sharey": False, "room": True, "legend_each": False, "legend": "upper left",
           "panel_loc": "lower right"}, "soft_switch")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "collect":
        collect()
    elif cmd == "summary":
        print(json.dumps(summary(json.load(open(OUT)))))
    elif cmd == "forward":
        print(json.dumps(forward_summary(json.load(open(OUT)))))
    elif cmd == "plot":
        plot()
    elif cmd == "collect_fig":
        collect_fig()
    elif cmd == "collect_soft":
        collect_soft()
    elif cmd == "plot_forward":
        plot_forward()
    elif cmd == "plot_soft":
        plot_soft()
    elif cmd == "plot_threshold":
        plot_threshold()
    else:
        sys.exit(__doc__)

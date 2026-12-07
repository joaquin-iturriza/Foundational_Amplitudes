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
import numpy as np

CF, CA = 4.0 / 3.0, 3.0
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
    return "q" if 1 <= a <= 5 else "g" if a == 21 else None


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


def _part(parts, name, x):
    """x, also summed into parts[name] when a dict is given (loop_factor's per-term U, plan loop_r step 14)"""
    if parts is not None:
        parts[name] = parts.get(name, 0) + x
    return x


def _w(v, v0):
    return 1.0 / (1.0 + (v / v0) ** 4)


def cc_matrix(pdg, cc, cc_legs):
    """(indices of the massless coloured legs, per-event <T_I.T_J>/B among them (N, n, n)) from a pool's
    colour-correlated Borns (tools/colour_born.py: cc (N, n_col, n_col) over the coloured legs cc_legs, massive ones
    too, in row order). Checked on input: colour conservation sum_J <T_I.T_J> = 0 and the Casimirs on the diagonal,
    per event; where loop_factor has a closed form, the sidecar must equal it."""
    cc = np.asarray(cc, np.float64)
    legs = [int(x) for x in cc_legs]
    assert legs == [i for i, p in enumerate(pdg) if abs(int(p)) in (1, 2, 3, 4, 5, 6, 21)], \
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


def loop_factor(particles, pdg_ids, soft_x0=None, forward=False, cc=None, cc_legs=None, switched=False, parts=None,
                single_logs=False):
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
    cc, cc_legs (plan loop_r step 8): the pool's colour-correlated Borns, row-aligned (experiment._cc_born_of_pool):
    U_dl takes <T_I.T_J>/B per event from them (cc_matrix), which a Born with several colour structures needs; where
    the closed form exists the two must agree.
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
    col, M = ([], None) if top else colour_matrix(pdg) if cc is None else cc_matrix(pdg, cc, cc_legs)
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
    if soft_x0 is not None and sorted(ty) == ["g", "q", "q"]:
        g = col[ty.index("g")]
        i, j = [k for k in col if k != g]
        li, lj, lij = L(i, g), L(j, g), L(i, j)
        xg = 2 * _dot(p[:, g], p[:, 0] + p[:, 1]) / s
        U += _part(parts, "soft", -CA * (li * lj - li * lij - lj * lij + lij ** 2) / (1 + (xg / soft_x0) ** 4))
    if forward and len(pdg) == 4 and not top:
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
    return np.sqrt(1 + U ** 2)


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

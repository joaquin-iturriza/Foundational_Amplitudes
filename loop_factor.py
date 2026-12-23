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


# electric charges in units of e, by |PDG| (antiparticles: the sign flips), for the exchange rule below
_CHARGE = {1: -1 / 3, 2: 2 / 3, 3: -1 / 3, 4: 2 / 3, 5: -1 / 3, 6: 2 / 3, 11: -1, 12: 0, 13: -1, 14: 0, 15: -1, 16: 0,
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
    t_ = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
    u_ = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    return np.log(s / np.minimum(t_, u_))


def _w_side(pdg, X):
    """a 2 -> 2 side whose Born is a W exchange: a W connects both pairs (each two quarks a charge unit apart) and no
    gluon Born exists (some quark flavour's net number differs in and out: u s -> c d's and d s~ -> c~ u's u side).
    Its colourless exchange leaves V/B - U_dl no forward double log (forward_synth amp_read, plan loop_r step 27 (i));
    u u~ -> d d~'s t side, which a W also connects, has the gluon Born and keeps the quark-pair term."""
    net = lambda xs: [sum(np.sign(int(x)) for x in xs if abs(int(x)) == f) for f in range(1, 7)]
    return net(pdg[:2]) != net(pdg[2:]) and all(
        _massless_type(a) == _massless_type(b) == "q" and round(abs(_charge(a) - _charge(b)) * 3) == 3
        for a, b in ((pdg[0], pdg[X]), (pdg[1], pdg[5 - X])))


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
    return 2 * M[:, col.index(0), col.index(X)] if 0 in col and X in col else 0.0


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
    t_ = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
    u_ = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    Lf = _Lside(p, s)
    sX = np.minimum(t_, u_)
    lm = [np.log1p(np.maximum(_dot(p[:, i], p[:, i]), 0.0) / sX) for i in (2, 3)]
    L2, L1 = Lf ** 2 - lm[0] ** 2 - lm[1] ** 2, Lf - lm[0] - lm[1]
    top = abs(int(pdg[0])) == 5 and {abs(int(x)) for x in pdg[2:]} == {24}   # the b's SU(2) partner is exchanged
    out = np.zeros(len(p))
    vec = [_massless_type(x) for x in pdg[:2]] == ["q", "q"] and {abs(int(x)) for x in pdg[2:]} <= _VECTORS
    for X, on in ((2, t_ < u_), (3, ~(t_ < u_))):
        C = exchange_casimir(pdg, X)
        sq, ln = (Lf ** 2, Lf) if (top and C > 0) else (L2, L1)
        if C > 0:
            a = C * sq + (_single_c0(pdg, X, C, M, col) * ln if singles else
                          -3 * CF * ln if (vec and C == CF) else 0.0)
        elif _massless_type(pdg[0]) == "q" and _massless_type(pdg[X]) == "q" and 0 in col and X in col \
                and not _w_side(pdg, X):
            a = -M[:, col.index(0), col.index(X)] * sq + (_single_c0(pdg, X, C, M, col) * ln if singles else 0.0)
        elif singles:   # a W between two quark lines (no L^2), or no colour shared (0)
            a = _single_c0(pdg, X, C, M, col) * ln
        else:
            continue
        out = out + np.where(on, a, 0.0)
    return out


# m_t of the generated one-loop pools (param_card MT), the top loop's scale in _vp_top
MT_VP = 172.5


def _vp_top(s):
    """4 Re P_T(s_hat/m_t^2), P_T(x) = int_0^1 z(1-z) ln|1 - z(1-z) x| dz: the top quark's vacuum polarisation of one
    s-channel gluon between two quark lines, subtracted at zero momentum (the pools' decoupling scheme, n_f = 5), in V/B's
    units; high energy: (2/3) ln(s_hat/m_t^2). Closed form of the standard one-loop function."""
    x = np.asarray(s, np.float64) / MT_VP ** 2
    a = 4.0 / x                                        # int = -5/18 - a/6 + (1 + a/2)/6 * r * ln|(1+r)/(1-r)|, r = sqrt(1-a)
    r = np.sqrt(np.abs(1 - a))
    g = np.where(a < 1, r * np.log(np.abs((1 + r) / np.where(r == 1, np.nan, 1 - r))), 2 * r * np.arctan(1 / np.maximum(r, 1e-300)))
    return 4 * (-5.0 / 18 - a / 6 + (1 + a / 2) / 6 * g)


def _coll_published(p, pdg, s, w_soft, g_soft):
    """forward='published', five or more legs: the logs of the published one-loop splitting amplitudes (hep-ph/9903515,
    hep-ph/9903516, arXiv:1112.4405) that U_dl lacks, per pair of massless legs i, j a Born can split into,
    l = ln(s_hat/|s_ij|): l [(C_P + C_i - C_j) ln|z_i| + (C_P + C_j - C_i) ln|z_j|] + b l, with P the parent. b is the bare
    splitting amplitude's single pole, gamma_P - gamma_i - gamma_j + beta_0 (the coupling's counterterm carries no s_ij):
    0 except 2 beta_0 - 3 C_F when P is a gluon and i, j are quarks. The l^2 (T_i.T_j) is U_dl's. z: energy fractions;
    initial i crossed, z_i -> 1/x, z_j -> (1 - x)/x, x = 1 - E_j/E_i in the partonic frame; there l ln(1/x) holds for
    |s_ij| << x s_hat only, and is written (l^2 - ln^2(1 + x s_hat/|s_ij|))/2, the form of the published q q~ -> V V'
    remainder (hep-ph/9803250, _fwd_amplitude's massive finals), which goes over into the Regge C_P l^2 at small x. Each pair times _w(|s_ij|/s_hat,
    SW_Y); pairs that share a leg blended by 1/s_ij^2; a gluon the soft term covers (g_soft, its weight w_soft) keeps
    1 - w_soft of its pairs. A photon is a colourless j off a quark line."""
    cas = lambda i: CAS.get(_massless_type(pdg[i]), 0.0)
    ty = [_massless_type(x) or ("a" if int(x) == 22 else None) for x in pdg]
    P = p[:, 0] + p[:, 1]
    E = _dot(p, P[:, None]) / np.sqrt(s)[:, None]
    net = lambda i: int(pdg[i]) * (1 if i > 1 else -1)     # as outgoing
    pairs = []
    for i in range(len(pdg)):
        for j in range(max(i + 1, 2), len(pdg)):
            a, b = ty[i], ty[j]
            if None in (a, b) or (a, b) in (("a", "a"), ("a", "g"), ("g", "a")):
                continue
            if a == b == "q":
                # a gluon parent needs a Born to enter: another quark line, or nothing but gluons
                rest = [k for k in range(len(pdg)) if k not in (i, j)]
                if net(i) != -net(j) or not (any(ty[k] == "q" for k in rest) or all(ty[k] == "g" for k in rest)):
                    continue
                par = "g"
            else:
                par = "q" if "q" in (a, b) else "g"
            v = np.abs(2 * _dot(p[:, i], p[:, j])) / s
            if i < 2:
                x = np.clip(1 - E[:, j] / E[:, i], 1e-12, None)
                l = -np.log(v)   # l ln(1/x) where |s_ij| << x s_hat, the squared mass of the rest; l^2/2 where not
                lix, lz = (l ** 2 - np.log1p(x / v) ** 2) / 2, l * np.log(np.maximum(E[:, j] / E[:, i], 1e-300))
                Li, Lj = lix, lix + lz
            else:
                zi, zj = E[:, i] / (E[:, i] + E[:, j]), E[:, j] / (E[:, i] + E[:, j])
                Li, Lj = -np.log(v) * np.log(zi), -np.log(v) * np.log(zj)
            C, Ci, Cj = CAS[par], cas(i), cas(j)
            b1 = 2 * GAM["g"] - 2 * GAM["q"] if a == b == "q" else 0.0
            t = (C + Ci - Cj) * Li + (C + Cj - Ci) * Lj - b1 * np.log(v)
            pairs.append((i, j, v, t * _w(v, SW_Y) * (1 - w_soft if g_soft in (i, j) else 1.0)))
    out = np.zeros(len(p))
    for i, j, v, t in pairs:
        out = out + t / sum((v / vk) ** 2 for a, b, vk, _ in pairs if {a, b} & {i, j})
    return out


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
        for pdg in ([-11, 11, 2, -2, 21], [2, -2, 22, 22, 21], [2, 21, 22, 22, 2]):
            parts = {}
            loop_factor(p5.reshape(5, -1), np.tile(pdg, (5, 1)), soft_x0=0.7, forward=forward, parts=parts)
            for n in sorted(parts):
                vals += [n] + [f"{v:.8g}" for v in np.broadcast_to(np.asarray(parts[n], np.float64), (5,))]
    # shortcut: 8 significant digits absorb CPU float noise; a value sitting on a rounding edge would flip the id
    return hashlib.sha1(" ".join(vals).encode()).hexdigest()[:12]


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
    results"): 'amplitude' plus the published single logs: forward (_single_c0), splitting amplitudes on five or more
    legs (_coll_published), the heavy pair's mass log (sud1) and the top's vacuum polarisation of an s-channel gluon (vp).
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
    pub = isinstance(forward, str) and forward.split("@")[0] == "published"
    amp = pub or isinstance(forward, str) and forward.split("@")[0] == "amplitude"
    if amp and "@" in forward:
        assert forward.split("@")[1] == amp_version(forward.split("@")[0]), (
            f"loop_factor: forward={forward!r} was fitted under another U than this code's {amp_version(forward.split('@')[0])}")
    w_soft, g = 0.0, None
    if soft_x0 is not None and sorted(ty) == ["g", "q", "q"] and not (amp and _soft_never(pdg, col[ty.index("g")], p)):
        g = col[ty.index("g")]
        i, j = [k for k in col if k != g]
        li, lj, lij = L(i, g), L(j, g), L(i, j)
        xg = 2 * _dot(p[:, g], p[:, 0] + p[:, 1]) / s
        w_soft = 1 / (1 + (xg / soft_x0) ** 4)
        U += _part(parts, "soft", -CA * (li * lj - li * lij - lj * lij + lij ** 2) * w_soft)
    if pub and len(pdg) > 4 and len(col):
        U += _part(parts, "coll", _coll_published(p, pdg, s, w_soft, g))
    # one s-channel gluon between two quark lines (its colour matrix, or a top pair from q q~)
    if pub and len(pdg) == 4 and pdg[0] == -pdg[1] and pdg[2] == -pdg[3] and _massless_type(pdg[0]) == "q" \
            and abs(pdg[0]) != abs(pdg[2]) and abs(pdg[2]) <= 6:
        one_g = True if top else np.abs(np.abs(M[:, 0, 1]) - 1 / 6) < 1e-6   # <T_1.T_2>/B = C_A/2 - C_F: an octet pair
        U += _part(parts, "vp", np.where(one_g, _vp_top(s), 0.0))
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
        if pub:   # each heavy leg's single mass log (Mitov-Moch hep-ph/0612149 Z^(1) = C_F (L^2 + L + ...))
            U += _part(parts, "sud1", CF * np.log(s / m2) * W(4 * m2 / shat, SW_SUD, "sud"))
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

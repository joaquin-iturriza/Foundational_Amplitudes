"""U_2: the universal logarithms and powers of the two-loop term over the Born, for any process (loop_r step 31; Joaquin
2026-12-24, D981: "the task is to make a general preprocessing for two loop processes").

twoloop_u builds U_2 from the event's particles, colour correlations and momenta alone, as loop_factor does at one loop; no process
is named here. Design and case list: analysis/loop_r/design_step31.txt; every source: loop_known.py, the rows with loops = 2.

One principle carries every limit. The finite amplitude in minimal subtraction obeys d|M>/dln mu = Gamma |M> (Becher-Neubert
arXiv:0901.0722, 0903.1126), and in each limit the amplitude is a product of factors, each without a large logarithm at its own natural scale:
  a soft gluon q off the pair i, j   mu^2 = s_iq s_jq/s_ij        a collinear pair              mu^2 = |s_ij|
  a gluon or quark exchanged         mu^2 = |t|                   a heavy leg                   mu^2 = m^2
  the hard rest                      mu^2 = its own s_hat
So each factor's logarithms are the integral of its anomalous dimension from that scale to the target's mu^2 (_run): per factor an
exponent a x1 + a^2 x2, a = alpha_s/(4 pi). With X1 the sum of the x1 as a colour operator and V_1/B the event's one-loop term,
  V_2/B = (V_1/B)^2/2 + 2 Var(Re X1) + 2 Re <x2>                       with |M_1|^2 in the target,
        = (V_1/B)^2/4 + Var(Re X1) - <(Im X1)^2> + 2 Re <x2>           without it,
up to terms without a logarithm. Var is over the colour states of the Born: for four coloured legs the pool's <T_i.T_j>/B fix it
exactly (_second). V_1/B not given: the logarithms of X1 stand in for it, and (its constant) x (one logarithm squared) stays in the target.
"""
import functools
import itertools

import numpy as np

import loop_factor as lf
from loop_factor import HEAVY, _dot, _massless_type, _w
from twoloop_constants import Z3

Z2 = np.pi ** 2 / 6


class _Group:
    """The colour factors and the anomalous dimensions to two loops, in powers of alpha_s/(4 pi) (arXiv:0901.0722 and its appendix in
    0903.1126); leading colour: C_F = N/2 with every n_f term kept."""

    def __init__(self, nf, leading):
        CA, TF = 3.0, 0.5
        CF = CA / 2 if leading else 4.0 / 3
        self.nf, self.CA, self.CF, self.leading = nf, CA, CF, leading
        self.C = {"q": CF, "g": CA}
        self.b0 = 11 * CA / 3 - 4 * TF * nf / 3
        self.b1 = 34 * CA ** 2 / 3 - 20 * CA * TF * nf / 3 - (0 if leading else 4 * CF * TF * nf)
        if leading:
            self.b1 = 34 * CA ** 2 / 3 - 20 * CA * TF * nf / 3 - 2 * CA * TF * nf
        self.K = (67 / 9 - np.pi ** 2 / 3) * CA - 20 * TF * nf / 9          # Gamma_1/Gamma_0 of the cusp
        p2 = np.pi ** 2
        self.g0 = {"q": -3 * CF, "g": -self.b0}
        self.g1 = {"q": CF ** 2 * (-1.5 + 2 * p2 - 24 * Z3) + CF * CA * (-961 / 54 - 11 * p2 / 6 + 26 * Z3)
                   + CF * TF * nf * (130 / 27 + 2 * p2 / 3),
                   "g": CA ** 2 * (-692 / 27 + 11 * p2 / 18 + 2 * Z3) + CA * TF * nf * (256 / 27 - 2 * p2 / 9) + 4 * CF * TF * nf}


def _run(G, A, q, g0, g1, t0, t, c=0.0, n=0.0):
    """(x1, x2) of a factor with d ln F/d ln mu = A gamma_cusp (ln mu^2 - q) + g, F = 1 + a c at ln mu^2 = t0, carrying g_s^n, at
    ln mu^2 = t, in powers of a(mu)."""
    T, d = t - t0, t0 - q
    x1 = A * T * (T + 2 * d) + g0 / 2 * T + c + n / 2 * G.b0 * T
    x2 = G.K * A * T * (T + 2 * d) + g1 / 2 * T + G.b0 * (A * T ** 2 * (d + T / 3) + g0 / 4 * T ** 2 + c * T) \
        + n / 2 * (G.b1 * T + G.b0 ** 2 * T ** 2 / 2)
    return x1, x2


def _to_catani(G, l, gi, gj):
    """(x1, x2) per unit <T_i.T_j> of a pair i < j that Catani's operators (hep-ph/9802439) take out beyond the minimal poles,
    l = ln(mu^2/-s_ij), gi = gamma_i/C_i in his normalisation: the eps^0 term of I1 and of I2 + I1^2/2, H^(2) a pure pole."""
    g, b, K = (gi + gj) / 2, G.b0 / 2, G.K / 2
    return l ** 2 + 2 * g * l - Z2, 2 * b * l ** 3 / 3 + 2 * (K + b * g) * l ** 2 + (4 * K * g + np.pi ** 2 * b / 6) * l


# ---- colour: the second order of the pair operators, from the first ----
def _generators():
    lam = np.zeros((8, 3, 3), complex)
    for a, (i, j) in zip((0, 3, 5), ((0, 1), (0, 2), (1, 2))):
        lam[a, i, j] = lam[a, j, i] = 1
        lam[a + 1, i, j], lam[a + 1, j, i] = -1j, 1j
    lam[[2, 7]] = np.diag([1, -1, 0]), np.diag([1, 1, -2]) / np.sqrt(3)
    t = lam[[0, 1, 2, 3, 4, 5, 6, 7]] / 2
    f = (-2j * (np.einsum("aij,bjk,cki->abc", t, t, t) - np.einsum("bij,ajk,cki->abc", t, t, t))).real
    return t, f


_T, _F = _generators()
_GEN = {"q": _T, "Q": -_T.transpose(0, 2, 1), "g": -1j * _F}      # an outgoing quark, antiquark, gluon


def _act(v, ty, i):
    """T_i^a v, the index a first"""
    return np.moveaxis(np.tensordot(_GEN[ty[i]], v, (2, i)), 1, i + 1)


def _pair(v, ty, i, j):
    """T_i.T_j v"""
    w = _act(v, ty, i)
    return sum(np.moveaxis(np.tensordot(_GEN[ty[j]][a], w[a], (1, j)), 0, j) for a in range(8))


@functools.lru_cache(None)
def _states(ty):
    """The colour structures of a tree with these coloured legs ('q', 'Q', 'g'), up to four legs: one or two of them."""
    q, Q, g = ([i for i, x in enumerate(ty) if x == k] for k in "qQg")
    d, order = np.eye(3), lambda x, legs: np.moveaxis(x, range(len(legs)), legs)
    if len(q) == 1 and len(g) == 0:
        return [order(d + 0j, q + Q)]
    if len(q) == 1 and len(g) == 1:
        return [order(np.einsum("aij->ija", _T), q + Q + g)]
    if len(q) == 1:
        return [order(np.einsum(s, _T, _T), q + Q + g) for s in ("aij,bjk->ikab", "bij,ajk->ikab")]
    if len(q) == 2:
        return [order(np.einsum("ij,kl->ijkl", d, d) + 0j, [q[0], Q[a], q[1], Q[1 - a]]) for a in (0, 1)]
    if len(g) == 4:
        return [np.einsum(s, _F, _F) + 0j for s in ("eab,ecd->abcd", "eac,ebd->abcd")]
    return [{2: np.eye(8) + 0j, 3: _F + 0j}[len(g)]]


def _rho(ty, M):
    """The Born's density matrix over _states, (N, m, m), from its norm and <T_1.T_2>, <T_1.T_3>: for two states three numbers fix it."""
    B = _states(ty)
    ip = lambda x, y: np.vdot(x, y).real
    if len(B) == 1:
        return np.full((len(M), 1, 1), 1 / ip(B[0], B[0]))
    ops = [B] + [[_pair(b, ty, 0, j) for b in B] for j in (1, 2)]
    A = np.array([[ip(B[0], o[0]), ip(B[0], o[1]) + ip(B[1], o[0]), ip(B[1], o[1])] for o in ops])
    r = np.stack([np.ones(len(M)), M[:, 0, 1], M[:, 0, 2]], -1) @ np.linalg.inv(A).T
    return np.stack([r[:, [0, 1]], r[:, [1, 2]]], 1)


@functools.lru_cache(None)
def _second_table(ty):
    pr = list(itertools.combinations(range(len(ty)), 2))
    O = np.array([[_pair(b, ty, *p).ravel() for b in _states(ty)] for p in pr])
    return pr, np.einsum("pax,qbx->pqab", O.conj(), O).real


def _var(ty, M, a):
    """Var of the operator sum_(i<j) a_ij T_i.T_j over the Born's colour, a (N, k, k) real; 0 for up to three legs (one state) and,
    a stated limit, for more than four (_states)."""
    if len(ty) != 4:
        return np.zeros(len(M))
    pr, S = _second_table(ty)
    v = np.stack([a[:, i, j] for i, j in pr], -1)
    m = sum(v[:, k] * M[:, i, j] for k, (i, j) in enumerate(pr))
    return np.einsum("np,nq,pqab,nab->n", v, v, S, _rho(ty, M)) - m ** 2


@functools.lru_cache(None)
def _soft_table(ty):
    """Of a soft gluon off the hard legs ty: D_ij = i f_abc T_i^b T_j^c on each state (the one-loop soft current, hep-ph/0007142),
    the norms <D_p|D_q>; the pairs m of hard legs and gluon (last), L_m = T_i.T_j after the emission less T_i.T_j before it; <D_p|L_m|D_q> and
    <L_m D_p|L_n D_q>. Every array ends in the two state indices."""
    k, pr = len(ty), list(itertools.combinations(range(len(ty)), 2))

    def D(b, i, j):
        w = _act(b, ty, i)
        return sum(1j * np.tensordot(_act(w[e], ty, j), _F[:, e, :], (0, 1)) for e in range(8))
    S = _states(ty)
    D0 = np.array([[D(b, *p).ravel() for b in S] for p in pr])
    full = list(itertools.combinations(range(k + 1), 2))
    L = np.array([[[(_pair(D(b, *p), ty + "g", *m) - (D(_pair(b, ty, *m), *p) if m[1] < k else 0)).ravel() for b in S] for p in pr]
                  for m in full])
    n = len(pr) * len(S)
    A, B = D0.reshape(n, -1), L.reshape(len(full), n, -1)
    sh = (len(pr), len(S))
    split = lambda x: np.moveaxis(x.reshape(x.shape[:-2] + sh + sh), -3, -2)       # ..., p, q, a, b
    return (pr, split((A.conj() @ A.T).real), full, split(np.einsum("px,mqx->mpq", A.conj(), B).real),
            split(np.einsum("mpx,nqx->mnpq", B.conj(), B).real))


# ---- the finite one-loop constants of the splittings at mu^2 = -s_ab, minimal subtraction (hep-ph/0405236 eqs. qgone, r1ggpp) ----
def _li2(x):
    """Re Li_2(x), any real x"""
    from scipy.special import spence
    x = np.asarray(x, np.float64)
    big = x > 1
    y = np.where(big, 1 / np.where(big, x, 2.0), x)
    r = spence(1 - y)
    return np.where(big, np.pi ** 2 / 3 - np.log(np.where(big, x, 2.0)) ** 2 / 2 - r, r)


def _split(G, a, b, w):
    """(<T_a.T_b>, <T_a.T_P>, <T_b.T_P>, parent, x1 at mu^2 = -s_ab averaged over helicities) of P -> a b, w the fraction of a (b's is 1 - w;
    a crossed incoming leg has w > 1 or < 0). a photon or another colourless vector: 'a'."""
    if a == "q" and b in ("g", "a") or (a, b) == ("a", "g"):
        s = _split(G, b, a, 1 - w)
        return s[0], s[2], s[1], s[3], s[4]
    CA, CF, C = G.CA, G.CF, dict(G.C, a=0.0)
    r = -(1 - w) / w
    if b == "q" and a in ("g", "a"):
        P, ca = "q", CA if a == "g" else 0.0
        c = ca * Z2 / 4 + ca / 2 * _li2(r) + (CF - ca / 2) * _li2(1 / r) + (ca - CF) / 2 * w / (1 + (1 - w) ** 2)
    elif a == "g":
        P = "g"
        c = -CA / 2 * (Z2 / 2 + np.log(np.abs(1 / r)) ** 2 / 2) + (CA - G.nf) / 6 * w * (1 - w) / (1 + w ** 4 + (1 - w) ** 4)
    else:
        P = "g"
        c = CA * (-Z2 / 2 - np.log(np.abs(1 / r)) ** 2 / 4 + 13 / 6 + 1 / 18) + (CA - 2 * CF) * (2 - Z2 / 4) - 5 * G.nf / 9
    CP = G.C[P]
    return (CP - C[a] - C[b]) / 2, (CP + C[a] - C[b]) / 2, (CP + C[b] - C[a]) / 2, P, 2 * c


def _coll(G, a, b, w, q, t):
    """(x1, x2) of the splitting P -> a b at ln mu^2 = t, q = ln(-s_ab), up to a two-loop constant."""
    Tab, Ta, Tb, P, c = _split(G, a, b, w)
    lw, l1 = np.log(np.abs(w)), np.log(np.abs(1 - w))
    z = Ta * lw + Tb * l1
    g = lambda d: sum(d.get(k, 0.0) for k in (a, b)) - d[P]
    n = 1 if "a" not in (a, b) else 0
    x1, x2 = _run(G, Tab, q, g(G.g0) + 4 * z, g(G.g1) + 4 * G.K * z, q, t, c, n)
    # the logarithms of a small fraction in the two-loop constant: there the gluon is soft, natural scale w |s_ab|
    for k, l in ((a, lw), (b, l1)):
        if k == "g":
            j = _run(G, -G.CA / 2, l, G.g0["g"], G.g1["g"], l, 0.0, -G.CA * Z2 / 2, 1)
            x2 = x2 + j[1]
    return x1, x2


# ---- the limits ----
def _logs(p, pdg, s):
    """ln(-s_ij) of every pair, complex (n, n, N): |2 p_i.p_j|, -i pi where both legs are incoming or both outgoing"""
    n = len(pdg)
    q = np.zeros((n, n, len(p)), complex)
    for i, j in itertools.combinations(range(n), 2):
        q[i, j] = q[j, i] = np.log(np.maximum(np.abs(2 * _dot(p[:, i], p[:, j])), 1e-300 * s)) - 1j * np.pi * ((i < 2) == (j < 2))
    return q


class _Part:
    """What a limit, or the hard rest, gives: <x1>, <x2> (complex), and the colour spreads: sq with 2 <(Re X1)^2> = 2 (Re <x1>)^2 + 2 sq,
    it with Re <X1^2> = Re <x1>^2 + it."""

    def __init__(self, x1, x2, sq=0.0, it=0.0):
        self.x1, self.x2, self.sq, self.it = x1, x2, sq, it

    def __add__(self, o):
        return _Part(self.x1 + o.x1, self.x2 + o.x2, self.sq + o.sq, self.it + o.it)


class _Setup:
    def __init__(self, G, catani, t):
        self.G, self.catani, self.t = G, catani, t      # t = ln mu^2 of the target

    def shift(self, q, a, b):
        """Catani's (x1, x2) per <T_a.T_b> of a pair of types a, b at q = ln(-s_ab), 0 in the minimal scheme"""
        if not self.catani:
            return 0.0 * q, 0.0 * q
        g = lambda k: -self.G.g0[k] / 2 / self.G.C[k]
        return _to_catani(self.G, self.t - q, g(a), g(b))


def _type(pdg, i):
    """'q', 'Q', 'g' of a coloured leg read as outgoing, None without colour"""
    k = _massless_type(pdg[i])
    return k if k != "q" else "q" if (int(pdg[i]) > 0) == (i > 1) else "Q"


def _soft(S, p, pdg, col, M, g):
    """A soft outgoing gluon g: each pair i, j of the hard legs radiates with its own scale (one-loop current hep-ph/0007142; two loops,
    the pair's part arXiv:1309.4391). The exchange between different pairs follows from Gamma at two loops: its (ln mu^2)^2 is
    in, a function of angles alone (arXiv:1912.09370) is not. Returns the part and the Born left."""
    G, t = S.G, S.t
    if G.leading:
        return _soft_leading(S, p, pdg, col, M, g)
    k0 = [k for k in range(len(col)) if col[k] != g]
    hard, k = [col[a] for a in k0], len(k0)
    q = _logs(p, pdg, 1.0)
    e = np.zeros((len(p), k, k))
    for a, b in itertools.product(range(k), repeat=2):
        i, j = hard[a], hard[b]
        e[:, a, b] = np.abs(2 * _dot(p[:, i], p[:, j])) * np.exp(-q[i, g].real - q[j, g].real)
    off = e * (1 - np.eye(k))
    kind = [_massless_type(pdg[i]) for i in hard]
    R = lf._reduced_colour([G.C[x] for x in kind], off, -2 * M[:, k0, col.index(g)] / G.CA)
    R[:, range(k), range(k)] = [G.C[x] for x in kind]
    ty = "".join(_type(pdg, i) for i in hard)
    pr, N0, full, N1, N2 = _soft_table(ty)
    I, J = np.array(pr).T
    eik = -(e[:, I][:, :, I] - e[:, I][:, :, J] - e[:, J][:, :, I] + e[:, J][:, :, J])      # (e_i - e_j).(e_k - e_l), e_i^2 of a massive leg
    rho = _rho(ty, R)
    W = eik * np.einsum("pqab,nab->npq", N0, rho)
    norm = W.sum((1, 2))
    W = W / norm[:, None, None]
    qd = np.stack([q[hard[i], g] + q[hard[j], g] - q[hard[i], hard[j]] for i, j in pr], -1)
    T = np.asarray(t)[:, None]
    x1, x2 = _run(G, -G.CA / 2, qd, G.g0["g"], G.g1["g"], qd, T, -G.CA * Z2 / 2, 1)
    wp = W.sum(2)
    m1, m2, xx = (wp * x1).sum(1), (wp * x2).sum(1), (wp * x1 ** 2).sum(1).real
    jj = np.einsum("npq,np,nq->n", W, x1.conj(), x1).real
    # Gamma mixes the pairs: 2 Re <J_0|J_2> beyond the sum of x1^2, from its mu dependence, zero at the current's mean scale
    ql = np.stack([(q[hard[i], hard[j]] if j < k else q[hard[i], g]).real for i, j in full], -1)
    W1 = np.einsum("npq,mpqab,nab->nmpq", eik, N1, rho) / norm[:, None, None, None]
    c0 = (wp * qd.real).sum(1)
    X = lambda tau: -G.CA / 2 * (tau[:, None] - qd.real) ** 2
    rate = lambda tau: 4 * np.einsum("nm,nmpq,nq->n", tau[:, None] - ql, W1, X(tau)) \
        + 2 * G.CA * (wp * X(tau) * (tau[:, None] - qd.real)).sum(1)
    r0, r1 = rate(c0), rate(c0 + 1)
    d = np.asarray(t) - c0
    j2 = xx + r0 * d + (r1 - r0) * d ** 2 / 2
    if S.catani:
        tf = [_massless_type(pdg[i]) for i in hard] + ["g"]
        sh = [S.shift(q[hard[i], hard[j]] if j < k else q[hard[i], g], tf[i], tf[j]) for i, j in full]
        s1, s2 = (np.stack([x[a] for x in sh], -1) for a in (0, 1))
        W2 = np.einsum("npq,mlpqab,nab->nml", eik, N2, rho) / norm[:, None, None]
        L = W1.sum(2)                                                      # <D_0|L_m|D_q>
        sj = np.einsum("nm,nmq,nq->n", s1.real, L, x1.real), np.einsum("nm,nmq,nq->n", s1.imag, L, x1.imag)
        rr, ii = (np.einsum("nm,nl,nml->n", v, v, W2) for v in (s1.real, s1.imag))
        m1, m2 = m1 - (s1 * L.sum(2)).sum(1), m2 - (s2 * L.sum(2)).sum(1)
        j2, jj = j2 - 2 * (sj[0] - sj[1]) + rr - ii, jj - 2 * (sj[0] + sj[1]) + rr + ii
    return _Part(m1, m2, (j2 + jj) / 2 - m1.real ** 2, j2 - (m1 ** 2).real), R


def _soft_leading(S, p, pdg, col, M, g):
    """_soft in one leading-colour ordering: the one pair next to the gluon radiates"""
    G, t, a = S.G, S.t, col.index(g)
    k0 = [k for k in range(len(col)) if k != a]
    near = [k for k in k0 if abs(M[0, k, a]) > 1e-9]
    near = near if len(near) == 2 else near * 2          # a ring of two
    i, j = near
    q, ty = _logs(p, pdg, 1.0), [_massless_type(pdg[c]) for c in col]
    L = {x: q[col[x[0]], col[x[1]]] for x in ((i, a), (a, j), (i, j))}
    qd = L[i, a] + L[a, j] - L[i, j]
    x1, x2 = _run(G, -G.CA / 2, qd, G.g0["g"], G.g1["g"], qd, t, -G.CA * Z2 / 2, 1)
    for (b, c), sg in (((i, a), 1), ((a, j), 1), ((i, j), -1)):
        h = S.shift(L[b, c], ty[b], ty[c])
        x1, x2 = x1 + sg * G.CA / 2 * h[0], x2 + sg * G.CA / 2 * h[1]
    R = M.copy()
    R[:, i, j], R[:, j, i] = R[:, i, j] - G.CA / 2, R[:, j, i] - G.CA / 2
    return _Part(x1, x2), R[:, k0][:, :, k0]


def _collinear(S, p, pdg, col, M, i, j, E, s):
    """Two collinear partons i < j, j outgoing (splitting amplitudes, hep-ph/0405236; an incoming i crossed, z_i -> 1/x): the part
    and the Born with the parent in their place, (p, pdg, col, M). A quark pair that is a colour singlet is one current's: its form factor."""
    G, t = S.G, S.t
    ty = [_massless_type(x) or "a" for x in pdg]
    net = lambda k: int(pdg[k]) * (1 if k > 1 else -1)
    v = np.abs(2 * _dot(p[:, i], p[:, j]))
    q = np.log(np.maximum(v, 1e-300 * s)) - 1j * np.pi * (i > 1)
    w = E[:, i] / (E[:, i] + E[:, j]) if i > 1 else 1 / np.maximum(1 - E[:, j] / E[:, i], v / s)
    w = np.clip(w, 1e-12, None) if i < 2 else np.clip(w, 1e-12, 1 - 1e-12)
    pair = ty[i] == ty[j] == "q"
    x1, x2 = _coll(G, ty[i], ty[j], w, q, t)
    ch = lf._charge(net(i)) + lf._charge(net(j))
    if pair:
        o = np.clip((G.CF + M[:, col.index(i), col.index(j)]) / (G.CA / 2), 0.0, 1.0)
        f = _run(G, -G.CF, q, 2 * G.g0["q"], 2 * G.g1["q"], q, t, G.CF * (Z2 - 8))
        x1, x2 = o * x1 + (1 - o) * f[0], o * x2 + (1 - o) * f[1]
        kind = 21 if o.max() > 1e-6 else 24 * int(round(ch)) or 22
    else:
        kind = 21 if ty[i] == ty[j] == "g" else net(i) if ty[i] == "q" else net(j)
        if ty[i] == "q" and ty[j] == "a" and round(abs(ch - lf._charge(kind)) * 3):     # a W: the parent is the partner quark
            kind = int(np.sign(kind)) * (3 - abs(kind) if abs(kind) < 3 else abs(kind) - 1 if abs(kind) % 2 == 0 else abs(kind) + 1)
    kind = kind if abs(kind) in (21, 22) else kind * (1 if i > 1 else -1)
    keep, r, pd = [k for k in range(len(pdg)) if k != j], p.copy(), [int(x) for x in pdg]
    r[:, i], pd[i] = p[:, i] + p[:, j] if i > 1 else p[:, i] - p[:, j], kind
    cr = [k for k in keep if _massless_type(pd[k])]
    of = lambda k: [col.index(u) for u in ((i, j) if k == i else (k,)) if u in col]
    R = np.zeros((len(p), len(cr), len(cr)))
    for x, k in enumerate(cr):
        for y, m in enumerate(cr):
            R[:, x, y] = G.C[_massless_type(pd[k])] if k == m else sum(M[:, u, c] for u in of(k) for c in of(m))
    if S.catani:
        qn, qr = _logs(p, pdg, s), _logs(r, pd, s)
        for legs, Q, m, sg in ((col, qn, M, -1), (cr, qr, R, 1)):
            kd = pdg if sg < 0 else pd
            for a, b in itertools.combinations(range(len(legs)), 2):
                h = S.shift(Q[legs[a], legs[b]], _massless_type(kd[legs[a]]), _massless_type(kd[legs[b]]))
                x1, x2 = x1 + sg * m[:, a, b] * h[0], x2 + sg * m[:, a, b] * h[1]
    n = 0 if "a" in (ty[i], ty[j]) else 1
    n = n * (o.max() > 1e-6) if pair else n
    return _Part(x1, x2), (r[:, keep], [pd[k] for k in keep], [keep.index(k) for k in cr], R), n


def _hard(S, p, pdg, col, M, n, v1, t0=None, add=None):
    """The Born with no soft or collinear limit left: evolved as a whole from its natural scale, min(|t|, |u|) of a 2 -> 2 (gluon and quark
    Reggeisation is this at two loops, up to the trajectory's constant), s_hat of a 2 -> 1; more finals: each pair from
    its own s_ij, as U_dl. t0, add: a gap's natural scale and its trajectories (x1, x2). The one-loop constant left in V_1 runs with the coupling from that scale."""
    G, t, k = S.G, S.t, len(col)
    P = p[:, 0] + p[:, 1]
    s = np.abs(_dot(P, P))
    zero = np.zeros(len(p))
    kind = [_massless_type(pdg[i]) for i in col]
    q = _logs(p, pdg, s)
    whole = t0 is not None or len(pdg) < 5
    if t0 is None:
        t0 = np.log(np.minimum(*lf._tu(p, pdg))) if len(pdg) == 4 else np.log(s)
    x1, x2 = _run(G, 0.0, 0.0, sum(G.g0[x] for x in kind), sum(G.g1[x] for x in kind), t0, t, 0.0, n) if whole else (zero, zero)
    a = np.zeros((k, k, len(p)), complex)
    for i, j in itertools.combinations(range(k), 2):
        y = _run(G, 1.0, q[col[i], col[j]], 0.0, 0.0, t0 if whole else q[col[i], col[j]], t)
        c = S.shift(q[col[i], col[j]], kind[i], kind[j])
        a[i, j] = y[0] - c[0]
        x1, x2 = x1 + M[:, i, j] * a[i, j], x2 + M[:, i, j] * (y[1] - c[1])
    if add is not None:
        x1, x2 = x1 + add[0], x2 + add[1]
    ty = "".join(_type(pdg, i) for i in col)
    a = np.moveaxis(a, -1, 0)
    vr, vi = (_var(ty, M, x) for x in (a.real, a.imag)) if k == 4 and not G.leading else (0.0, 0.0)
    if v1 is not None:
        x2 = x2 + G.b0 * (v1 / 2 - np.real(x1)) * (t - t0)
    return _Part(x1, x2, vr, vr - vi)


def _gap(S, p, pdg, col, M, n, v1, legs):
    """A final state of three with a gap, or two, in rapidity: evolved from |t| of the exchange (one gap, legs = the finals with beam 0),
    or from the transverse mass of the particle between two gaps (legs = a, c, b), each exchange there with its own trajectory."""
    G, inv = S.G, lambda i, j: np.abs(2 * _dot(p[:, i], p[:, j]))
    mom = lambda a, ks: p[:, a] - p[:, list(ks)].sum(1)
    if len(legs) < 3:
        P = mom(0, legs)
        return _hard(S, p, pdg, col, M, n, v1, np.log(np.abs(_dot(P, P))))
    a, c, b = legs
    T = lambda x, y: sum(M[:, col.index(i), col.index(j)] for i in x for j in y if i in col and j in col)
    mt = np.log(inv(0, c) * inv(1, c) / inv(0, 1))
    x1 = x2 = 0.0
    for k, C, sk in ((mom(0, (a,)), -T((0, a), (c, b, 1)), inv(a, c)), (mom(1, (b,)), -T((0, a, c), (b, 1)), inv(b, c))):
        tk = np.log(np.abs(_dot(k, k)))
        y = np.log(sk) - (mt + tk) / 2
        r = _run(G, 0.0, 0.0, 4 * C, 4 * G.K * C, tk, mt)
        x1, x2 = x1 + r[0] * y, x2 + (r[1] + G.b0 * r[0] * (S.t - mt)) * y
    return _hard(S, p, pdg, col, M, n, v1, mt, (x1, x2))


def _node(S, p, pdg, col, M, n, v1):
    """The exponent of the Born (p, pdg) with coloured legs col and correlations M, g_s^n: the hard rest, replaced near each limit by the
    limit's factor times the Born it leaves, which is treated the same way. The limits, their variables and their fading are
    loop_factor.limit_terms', shared as there."""
    if len(col) < 2:
        return _Part(np.zeros(len(p)), np.zeros(len(p)))
    base = _hard(S, p, pdg, col, M, n, v1)
    P = p[:, 0] + p[:, 1]
    s = np.abs(_dot(P, P))
    if len(pdg) < 4 or len(col) > 5:
        return base
    E = _dot(p, P[:, None]) / np.sqrt(s)[:, None]
    lim, near, got = lf.limit_terms(p, np.asarray(pdg), s, col, M), 1.0, []
    for group in (("soft", "coll"), ("gap",)):
        g = [k for k in lim if k[0] in group]
        for name, i, j, v, v0, _ in g:
            w = near * _w(v, v0) / sum((v * k[4] / (v0 * k[3])) ** 2 for k in g)
            on = np.broadcast_to(w > 1e-9, (len(p),))
            if not on.any():
                continue
            c, u = (lambda x: x[on]), None if v1 is None else v1[on]
            So = _Setup(S.G, S.catani, S.t[on])
            down = lambda f: None if u is None else u - 2 * np.real(f.x1)
            if name == "gap":
                r = _gap(So, c(p), pdg, col, c(M), n, u, i)
            elif name == "soft":
                f, R = _soft(So, c(p), pdg, col, c(M), i)
                keep = [k for k in range(len(pdg)) if k != i]
                r = f + _node(So, c(p)[:, keep], [pdg[k] for k in keep], [keep.index(k) for k in col if k != i], R, n - 1, down(f))
            else:
                f, red, m = _collinear(So, c(p), pdg, col, c(M), i, j, c(E), c(s))
                r = f + _node(So, *red, n - m, down(f))
            got.append((on, np.broadcast_to(w, (len(p),))[on], r))
        near = 1.0 - np.max([_w(k[3], k[4]) for k in g], 0) if g else 1.0
    full = lambda x: np.array(np.broadcast_to(x, (len(p),)), complex)
    F = lambda r: (r.x1, r.x2, r.sq, r.it - np.imag(r.x1) ** 2)
    out = [full(x) for x in F(base)]
    b0 = [x.copy() for x in out]
    for on, w, r in got:
        for o, b, x in zip(out, b0, F(r)):
            o[on] += w * (x - b[on])
    return _Part(out[0], out[1], out[2].real, out[3].real + out[0].imag ** 2)


def _orderings(ty):
    """The leading-colour orderings of the coloured legs ty (read as outgoing): open strings quark, gluons, antiquark (a quark pair of one
    line joined by a string only where there is one line), or rings of gluons; each as its list of neighbouring pairs."""
    q, Q, g = ([i for i, x in enumerate(ty) if x == k] for k in "qQg")
    if not q:
        return [[(o[i], o[(i + 1) % len(o)]) for i in range(len(o))] for r in itertools.permutations(g[1:])
                for o in [(g[0],) + r] if len(o) < 3 or r[0] < r[-1]]
    out = []
    for ends in itertools.permutations(Q):
        for o in itertools.permutations(g):
            for cut in itertools.combinations_with_replacement(range(len(g) + 1), len(q) - 1):
                c, pairs = (0,) + cut + (len(g),), []
                for a, (x, y) in enumerate(zip(q, ends)):
                    chain = (x,) + o[c[a]:c[a + 1]] + (y,)
                    pairs += list(zip(chain, chain[1:]))
                out.append(pairs)
    return out


def twoloop_u(particles, pdg_ids, *, scheme, squared, mu2=None, colour="full", cc=None, cc_legs=None, v1=None, unit="4pi",
              loops_above_born=2, n_f=5, born_gs=None):
    """U_2 per event (N,), signed, in the target's own units: what a target V_2/B takes off. particles (N, 4n) flat momenta, incoming legs
    first; pdg_ids (N, n), one process.
    scheme   the finite part's infrared scheme: 'msbar' (minimal, arXiv:0901.0722) or 'catani' (hep-ph/9802439); no default: two
             schemes differ by powers of ln(mu^2/s_ij), so an unknown one is refused
    squared  whether the target holds |M_1|^2 beside 2 Re <M_0|M_2>
    mu2      mu^2 per event in GeV^2 (None: s_hat); colour 'full' or 'leading'
    cc, cc_legs   the pool's colour-correlated Borns as loop_factor takes them, needed for four or more coloured legs in full
             colour; leading colour takes each ordering's share of the Born from its poles, prod 1/s_ij over neighbours
    v1       2 Re <M_0|M_1>/B per event, same scheme, scale and units; None: a constant times a logarithm squared stays
    unit     the expansion parameter: '4pi', '2pi' or '1' for alpha_s/(4 pi), alpha_s/(2 pi), alpha_s
    loops_above_born   1 for the first correction of a loop-induced process: U_1 in this scheme comes back
    born_gs  the power of g_s in the Born amplitude (None: coloured legs - 2, a quark line pair in a colour singlet has no gluon)"""
    if scheme not in ("msbar", "catani"):
        raise ValueError(f"twoloop_u: scheme={scheme!r}: name the infrared scheme of the file, 'msbar' or 'catani'")
    assert colour in ("full", "leading") and loops_above_born in (1, 2), (colour, loops_above_born)
    fac = {"4pi": 1.0, "2pi": 0.5, "1": 1 / (4 * np.pi)}[unit]
    p = np.asarray(particles, np.float64).reshape(len(particles), -1, 4)
    pdg = np.asarray(pdg_ids)
    assert (pdg == pdg[0]).all(), "twoloop_u: one process per pool"
    pdg = np.where(np.abs(pdg[0]) == 6, np.sign(pdg[0]) * HEAVY, pdg[0])
    if len(p) > CHUNK:
        cut = lambda x, i: x if x is None or np.ndim(x) == 0 else x[i:i + CHUNK]
        return np.concatenate([twoloop_u(p[i:i + CHUNK].reshape(-1, p.shape[1] * 4), pdg_ids[i:i + CHUNK], scheme=scheme, squared=squared,
                                         mu2=cut(mu2, i), colour=colour, cc=cut(cc, i), cc_legs=cc_legs, v1=cut(v1, i), unit=unit,
                                         loops_above_born=loops_above_born, n_f=n_f, born_gs=born_gs) for i in range(0, len(p), CHUNK)])
    s = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    G = _Group(n_f, colour == "leading")
    S = _Setup(G, scheme == "catani", np.log(np.broadcast_to(s if mu2 is None else mu2, (len(p),)).astype(float)))
    v = None if v1 is None else np.asarray(v1, np.float64) / fac
    col = [i for i in range(len(pdg)) if _massless_type(pdg[i])]
    if G.leading:
        ty = "".join(_type(pdg, i) for i in col)
        parts, wt = [], []
        q = _logs(p, pdg, s).real
        for o in _orderings(ty) if len(col) > 1 else ():
            M = np.zeros((len(p), len(col), len(col))) + np.diag([G.C[_massless_type(pdg[i])] for i in col])
            for i, j in o:
                M[:, i, j] -= G.CA / 2
                M[:, j, i] -= G.CA / 2
            parts.append(_node(S, p, pdg, col, M, _born_gs(pdg, col, M, G) if born_gs is None else born_gs, v))
            wt.append(-sum(q[col[i], col[j]] for i, j in o))
        r = _mix(parts, np.array(wt)) if parts else _Part(0 * s, 0 * s)
    else:
        try:
            col, M = (lf._heavy_matrix(pdg, p) if HEAVY in np.abs(pdg) else lf.colour_matrix(pdg)) if cc is None else lf.cc_matrix(pdg, cc, cc_legs)
        except (ValueError, AssertionError) as e:
            if cc is not None or len(col) == 2:
                if cc is not None:
                    raise
                M = np.array([[1.0, -1.0], [-1.0, 1.0]]) * G.C[_massless_type(pdg[col[0]])]
            elif len(col) == 3:
                M = np.full((3, 3), -G.CA / 2) + np.eye(3) * 3 * G.CA / 2
            else:
                raise ValueError(f"twoloop_u: {list(pdg)} has several colour structures: give cc (tools/colour_born.py) or colour='leading'") from e
        M = np.array(np.broadcast_to(M, (len(p),) + M.shape[-2:]))
        r = _node(S, p, pdg, col, M, _born_gs(pdg, col, M, G) if born_gs is None else born_gs, v)
    one = 2 * np.real(r.x1)
    if loops_above_born == 1:
        return np.broadcast_to(one * fac, (len(p),)).copy()
    v = one if v is None else v
    u = v ** 2 / 2 + 2 * r.sq if squared else v ** 2 / 4 + r.it - np.imag(r.x1) ** 2
    return (u + 2 * np.real(r.x2)) * fac ** 2


CHUNK = 20000


def _born_gs(pdg, col, M, G):
    """The power of g_s in the Born amplitude: coloured legs - 2, less two times the singlet share of a quark line in a four-quark Born"""
    n = len(col) - 2
    if [_massless_type(pdg[i]) for i in col].count("q") != 4:
        return n
    out = [int(pdg[i]) * (1 if i > 1 else -1) for i in col]
    share = [np.clip((G.CF + M[:, a, b]) / (G.CA / 2), 0, 1) for a, b in itertools.combinations(range(len(col)), 2) if out[a] == -out[b] and abs(out[a]) < 9]
    return n - 2 + 2 * np.max(share, 0) if share else n - 2


def _mix(parts, logw):
    """Orderings as an incoherent sum of weights exp(logw)"""
    w = np.exp(logw - logw.max(0))
    w = w / w.sum(0)
    f = lambda g: sum(a * g(r) for a, r in zip(w, parts))
    x1 = f(lambda r: r.x1)
    re2, im2 = f(lambda r: np.real(r.x1) ** 2), f(lambda r: np.imag(r.x1) ** 2)
    sq = f(lambda r: r.sq) + re2 - np.real(x1) ** 2
    return _Part(x1, f(lambda r: r.x2), sq, f(lambda r: r.it) + re2 - np.real(x1) ** 2 - im2 + np.imag(x1) ** 2)

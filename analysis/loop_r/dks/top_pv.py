"""loop_r step 27 rev 15c (design_step27.txt): the one-loop QCD virtual of b b~ -> W+W- assembled from scalar integrals
by tensor reduction on our own momenta, at mpmath precision (the Gram determinants of order s |u| (s + u) lose ~
(s/|u|)^3 digits at rank 3), checked point by point against MadLoop's c0 (data/top_heldout.json, forward_synth_all.json).

Graphs (Feynman gauge, massless b, V_tb = 1, no Higgs: y_b = 0), all on one propagator set D_k = (q + r_k)^2 - m_k^2,
r = (0, p1, p1 - k2, -p2), masses (0, 0, m_t, 0) (gluon, b, top, b):
  the box (gluon between the b lines, top in the u channel), the two b-W-top vertex triangles, the top self-energy,
  the on-shell top mass counterterm, and the s-channel (gamma, Z) b b~ vertex correction; interfered with the full
  tree Born (top exchange + s-channel gamma/Z), summed over spins, colours and W polarizations.
Scalar integrals: Ellis-Zanderighi 0712.1851 (given/ellis_zanderighi_qcdloop_0712.1851.txt): eq. (4.28) Box 8 for
I4(0,0,MW^2,MW^2; s,u; 0,0,0,m^2), Triangle 1 and Triangle 3 (eq. tri3), the bubbles and the tadpole; the one finite
triangle C0(MW^2, MW^2, s; 0, m, 0) by a 1-d Feynman-parameter integral (inner integral done analytically).
Tensor reduction: q = q_par + q_perp per subset (dual vectors of the subset's momenta, 2 q.p_k = D_k - D_0 - f_k,
q_perp^a q_perp^b -> g_perp^ab q_perp^2 / (D - n)), with the numerator algebra in 4 dimensions and D = 4 - 2 eps only
in the integrals ("4-dim numerator" scheme; its difference from MadLoop's scheme is universal, a constant in c0).
On-shell mass counterterm in the same scheme: delta m = -m kappa (3/eps + 5 + 3 ln(mu^2/m^2)) (HV: 4 for 5).
Normalisation: c0 = 2 Re(M1 M0*) / |M0|^2 / (alpha_s/2pi) at mu^2 = s, the eps^0 coefficient with (4 pi)^eps r_Gamma
pulled out (= MadLoop's (4 pi)^eps / Gamma(1 - eps) to O(eps^2)), as tools/nlo_madloop.evaluate defines c0.
Widths: the tree top propagator (also inside the loop graphs' tree parts) carries the build's WT as MadGraph's
Breit-Wigner; without it c0 misses MadLoop by up to 0.11 at 1 TeV, with it by < 1e-4. Loop propagators are real.
    .venv-cpu/bin/python analysis/loop_r/dks/top_pv.py selftest
    .venv-cpu/bin/python analysis/loop_r/dks/top_pv.py compare   # every stored MadLoop point -> data/top_pv.json + read
    .venv-cpu/bin/python analysis/loop_r/dks/top_pv.py report    # the read (data/top_pv_read.txt) and rev 15b's bar
    .venv-cpu/bin/python analysis/loop_r/dks/top_pv.py forward   # leading-power DA(u), DB(u) -> data/top_pv_forward.json
    .venv-cpu/bin/python analysis/loop_r/dks/top_pv.py dps       # dps 60 against 100 -> data/top_pv_dps.txt
    .venv-cpu/bin/python analysis/loop_r/dks/top_pv.py point m_t sqrt_s v [--dps N]
"""
import functools
import json
import os
import sys

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
mp.mp.dps = 60
# electroweak inputs as the loop_sm param card (tools/nlo_conventions.py item 5): MW derived in the G_mu scheme
MZ, WZ, MW = mp.mpf("91.188"), mp.mpf("2.441404"), mp.mpf("80.419")
QB, T3B = mp.mpf(-1) / 3, mp.mpf(-1) / 2
CF = mp.mpf(4) / 3
NL = 3   # Laurent orders kept: eps^-2, eps^-1, eps^0


@functools.lru_cache(None)
def width(mt):
    """the build's tree top width: V4_WT at 172.5, else round(top_width_lo(mt), 6), as top_heldout.new_entry patches"""
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))
    import mg5_pipeline_final as mg
    return mg.V4_WT if float(mt) == mg.V4_MT else round(mg.top_width_lo(float(mt)), 6)

# ---------------------------------------------------------------- Dirac algebra (Dirac representation, g = +---)
I2, Z2 = np.eye(2, dtype=object), np.zeros((2, 2), dtype=object)
_sig = [np.array([[0, 1], [1, 0]], dtype=object), np.array([[0, -1j], [1j, 0]], dtype=object),
        np.array([[1, 0], [0, -1]], dtype=object)]


def _blk(a, b, c, d):
    return np.block([[a, b], [c, d]]).astype(object)


def _mpc(M):
    return np.vectorize(lambda x: mp.mpc(complex(x)), otypes=[object])(M)


GAM = [_mpc(_blk(I2, Z2, Z2, -I2))] + [_mpc(_blk(Z2, s, -s, Z2)) for s in _sig]
METRIC = [1, -1, -1, -1]
GLOW = [GAM[a] * METRIC[a] for a in range(4)]          # gamma_alpha (lower index)
G5 = mp.mpc(0, 1) * GAM[0].dot(GAM[1]).dot(GAM[2]).dot(GAM[3])
ONE = _mpc(np.eye(4))
PL, PR = (ONE - G5) / 2, (ONE + G5) / 2
ZERO4 = _mpc(np.zeros((4, 4)))


def dot(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def slash(p):
    return sum((GLOW[a] * p[a] for a in range(4)), ZERO4.copy())


def bar(M):
    """gamma0 M^dagger gamma0"""
    return GAM[0].dot(np.vectorize(mp.conj, otypes=[object])(M.T)).dot(GAM[0])


# ---------------------------------------------------------------- Laurent series: axis 0 = (eps^-2, eps^-1, eps^0)
def lz(shape=()):
    return np.full((NL,) + shape, mp.mpc(0), dtype=object)


def lser(c2, c1, c0):
    return np.array([mp.mpc(c2), mp.mpc(c1), mp.mpc(c0)], dtype=object)


def smul(c, X):
    """(c0 + c1 eps + c2 eps^2) * X, truncated at eps^0"""
    out = np.empty_like(X)
    for k in range(NL):
        out[k] = sum((c[j] * X[k - j] for j in range(k + 1)), X[0] * 0)
    return out


def inv_dim(n):
    """1/(D - n), D = 4 - 2 eps, as (c0, c1, c2)"""
    a = mp.mpf(4 - n)
    return [1 / a, 2 / a ** 2, 4 / a ** 3]


# ---------------------------------------------------------------- scalar integrals (EZ normalisation, mu^2 explicit)
def cli2(x, sgn):
    """Li2(x + sgn i0) for real x"""
    x = mp.mpf(x)
    if x <= 1:
        return mp.polylog(2, x)
    return mp.pi ** 2 / 3 - mp.log(x) ** 2 / 2 - mp.polylog(2, 1 / x) + sgn * mp.mpc(0, 1) * mp.pi * mp.log(x)


def lnm(x):
    """ln(-x - i0) for real x"""
    x = mp.mpf(x)
    return mp.log(-x) if x < 0 else mp.log(x) - mp.mpc(0, 1) * mp.pi


def A0(m2, mu2):
    return lser(0, m2, m2 * (1 + mp.log(mu2 / m2)))


def B0_0m(p2, m2, mu2):
    """B0(p^2; 0, m), p^2 < m^2"""
    return lser(0, 1, 2 + mp.log(mu2 / m2) + (m2 - p2) / p2 * mp.log((m2 - p2) / m2))


def B0_00(p2, mu2):
    return lser(0, 1, 2 - lnm(p2) + mp.log(mu2))


def tri1(p2, mu2):
    """I3(0, 0, p^2; 0, 0, 0)"""
    L = lnm(p2) - mp.log(mu2)
    return lser(1, -L, L ** 2 / 2) / p2


def tri3(p2, p3, m2, mu2):
    """I3(0, p2^2, p3^2; 0, 0, m^2), both below m^2 (EZ eq. tri3)"""
    c1 = mp.log((m2 - p3) / (m2 - p2))
    c0 = (mp.polylog(2, p2 / m2) - mp.polylog(2, p3 / m2) + mp.log((m2 - p2) / m2) ** 2
          - mp.log((m2 - p3) / m2) ** 2)
    return lser(0, c1, c0 + c1 * mp.log(mu2 / m2)) / (p2 - p3)


def box8(s, u, p3, p4, m2, mu2):
    """I4(0, 0, p3^2, p4^2; s12 = s + i0, s23 = u; 0, 0, 0, m^2), EZ eq. (4.28); u, p3^2, p4^2 < m^2"""
    Ls = lnm(s) - mp.log(mu2)                     # ln(-s/mu^2)
    Lsm = lnm(s) - mp.log(m2)                     # ln(-s/m^2)
    c1 = -(Ls + mp.log((m2 - u) ** 2 / ((m2 - p3) * (m2 - p4))))
    x = 1 + (m2 - p3) * (m2 - p4) / (s * m2)
    c0 = (-2 * mp.polylog(2, 1 - (m2 - p3) / (m2 - u)) - 2 * mp.polylog(2, 1 - (m2 - p4) / (m2 - u))
          - cli2(x, -1 if s > 0 else 1) - mp.pi ** 2 / 6 + Ls ** 2 / 2 - Lsm ** 2 / 2
          + 2 * Ls * mp.log((m2 - u) / m2)
          - mp.log((m2 - p3) / mu2) * mp.log((m2 - p3) / m2) - mp.log((m2 - p4) / mu2) * mp.log((m2 - p4) / m2))
    return lser(1, c1, c0) / (s * (u - m2))


_C0F = {}


def c0_inner(t, s, mw2, m2):
    """int_0^1 dxi / (A - B xi (1 - xi) - i0), A = t (m^2 - (1-t) MW^2) > 0, B = (1-t)^2 s; roots xi = (1 +- beta)/2"""
    A, B = t * (m2 - (1 - t) * mw2), (1 - t) ** 2 * s
    if B == 0:
        return 1 / A
    d = 1 - 4 * A / B
    if d == 0:              # the integrable 1/sqrt point itself, hit only by quadrature nodes at the working precision
        return mp.mpf(0)
    if B > 0 and d > 0:     # two real roots in (0, 1): the -i0 adds + i pi
        b = mp.sqrt(d)
        return 2 / (B * b) * (mp.log(4 * A / B) - 2 * mp.log(1 + b) + mp.mpc(0, 1) * mp.pi)   # 1 - b = (4A/B)/(1 + b)
    if B > 0:               # complex-conjugate roots: the log's phase runs through 2 (pi - 2 atan b)
        b = mp.sqrt(-d)
        return 4 * mp.atan(1 / b) / (B * b)
    b = mp.sqrt(d)          # B < 0: real roots outside [0, 1]
    return 2 / (B * b) * (mp.log(-4 * A / B) - 2 * mp.log(b + 1))


def c0_fin(s, mw2, m2):
    """C0(MW^2, MW^2, s; 0, m, 0) for s > 0 (+ i0) or s < 0, m^2 > MW^2: -int dt (1-t) c0_inner(t)"""
    key = (mp.nstr(s, 40), mp.nstr(mw2, 40), mp.nstr(m2, 40), mp.mp.dps)
    if key in _C0F:
        return _C0F[key]
    f = lambda t: -(1 - t) * c0_inner(t, s, mw2, m2)
    if s > 0:   # t* where B = 4A, an integrable 1/sqrt point
        # (1-t)^2 s - 4 t (m^2 - (1-t) MW^2) = (s - 4MW^2) t^2 - bq t + s: the smaller root, in its stable form
        bq = 2 * s + 4 * m2 - 4 * mw2
        ts = 2 * s / (bq + mp.sqrt(bq ** 2 - 4 * s * (s - 4 * mw2)))
        assert 0 < ts < 1
        r = mp.quad(f, [0, ts, 1])
    else:
        r = mp.quad(f, [0, 1])
    _C0F[key] = r
    return r


# ---------------------------------------------------------------- tensor integrals on one propagator set
class Loops:
    """tensor integrals int q^a1..q^aj / prod_{k in S} D_k (EZ normalisation) for every subset S of the propagator
    set D_k = (q + r_k)^2 - m_k^2; returned in the global q frame, Laurent axis first, upper indices"""

    def __init__(self, r, m2, scal):
        self.r, self.m2, self.scal, self.memo = r, m2, scal, {}

    def __call__(self, S, P):
        S = tuple(sorted(S))
        if S in self.memo and len(self.memo[S]) > P:
            return self.memo[S]
        sc = self.scal(S)
        if sc is None:   # scaleless: every rank vanishes in dim reg
            out = [lz((4,) * j) for j in range(P + 1)]
        else:
            a = self.r[S[0]]
            out = shift(self._base(S, P, a, sc), [-x for x in a])
        self.memo[S] = out
        return out

    def _sub(self, S, P, a):
        """sub-integral S in the frame q' = q + a"""
        return shift(self(S, P), a)

    def _base(self, S, P, a, sc):
        k0, ks = S[0], S[1:]
        n, m0 = len(ks), self.m2[k0]
        J = [sc.reshape((NL,))]
        if P == 0:
            return J
        assert n >= 1, "tadpole tensors of rank >= 1 are not needed here"
        p = [[self.r[k][i] - a[i] for i in range(4)] for k in ks]
        G = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                G[i, j] = dot(p[i], p[j])
        Gi = G ** -1
        v = [[sum(Gi[i, j] * p[j][al] for j in range(n)) for al in range(4)] for i in range(n)]
        Ppar = np.array([[sum(v[i][al] * p[i][be] for i in range(n)) for be in range(4)] for al in range(4)],
                        dtype=object)
        gmet = np.diag([mp.mpf(x) for x in METRIC]).astype(object)
        gperp = gmet - Ppar
        Plow = np.array([[Ppar[al, be] * METRIC[al] * METRIC[be] for be in range(4)] for al in range(4)],
                        dtype=object)
        f = [dot(p[i], p[i]) - self.m2[k] + m0 for i, k in enumerate(ks)]
        sub0 = self._sub(ks, P - 1, a)                     # S without k0
        subk = [self._sub(tuple(x for x in S if x != k), P - 1, a) for k in ks]
        idim = inv_dim(n)
        for j in range(1, P + 1):
            Jpar = lz((4,) * j)
            for i in range(n):
                R = (subk[i][j - 1] - sub0[j - 1] - f[i] * J[j - 1]) / 2
                Jpar += np.multiply.outer(np.array(v[i], dtype=object), R).transpose(
                    (1, 0) + tuple(range(2, j + 1)))
            if j == 1:
                J.append(Jpar)
            elif j == 2:
                W2 = sub0[0] + m0 * J[0] - np.tensordot(Jpar, Plow, axes=([1, 2], [0, 1]))
                J.append(Jpar + smul(idim, np.multiply.outer(W2, gperp)))
            elif j == 3:
                V = sub0[1] + m0 * J[1] - np.tensordot(Jpar, Plow, axes=([1, 2], [0, 1]))
                gV = np.multiply.outer(V, gperp)                                  # (k, c, a, b)
                t = gV.transpose((0, 2, 3, 1)) + gV.transpose((0, 2, 1, 3))      # g^{a b} V^c + g^{a c} V^b
                J.append(Jpar + smul(idim, t))
            else:
                raise ValueError("rank > 3")
        return J


def shift(T, b):
    """tensors of q -> tensors of q + b (symmetric tensors up to rank 3)"""
    b = np.array([mp.mpf(x) if not isinstance(x, mp.mpc) else x for x in b], dtype=object)
    out = [T[0]]
    if len(T) > 1:
        out.append(T[1] + np.multiply.outer(T[0], b))
    if len(T) > 2:
        t1b = np.multiply.outer(T[1], b)
        out.append(T[2] + t1b + t1b.transpose((0, 2, 1)) + np.multiply.outer(T[0], np.multiply.outer(b, b)))
    if len(T) > 3:
        t2b = np.multiply.outer(T[2], b)                                          # (k, a, b, c) with b at c
        t1bb = np.multiply.outer(T[1], np.multiply.outer(b, b))                   # T1 at a
        out.append(T[3] + t2b + t2b.transpose((0, 1, 3, 2)) + t2b.transpose((0, 3, 1, 2))
                   + t1bb + t1bb.transpose((0, 2, 1, 3)) + t1bb.transpose((0, 2, 3, 1))
                   + np.multiply.outer(T[0], np.multiply.outer(b, np.multiply.outer(b, b))))
    return out


# ---------------------------------------------------------------- Dirac strings polynomial in q
def string(factors):
    """factors: matrices, or ('q', C) for q-slash + C. Returns {rank j: array (4,)*j + (4, 4)}"""
    poly = {0: ONE.copy()}
    for fct in factors:
        new = {}
        if isinstance(fct, tuple):
            C = fct[1]
            for j, N in poly.items():
                new[j] = new.get(j, 0) + np.matmul(N, C)
                add = np.stack([np.matmul(N, GLOW[al]) for al in range(4)], axis=-3)
                new[j + 1] = new.get(j + 1, 0) + add
        else:
            for j, N in poly.items():
                new[j] = np.matmul(N, fct)
        poly = new
    return poly


def gluon_sandwich(inner):
    """gamma^mu [inner] gamma_mu (4 dim): inner is a list of factors"""
    out = None
    for mu in range(4):
        pol = string([GAM[mu]] + inner + [GLOW[mu]])
        out = pol if out is None else {j: out[j] + pol[j] for j in out}
    return out


def integrate(poly, T):
    """sum_j T^(j) . N_j -> Laurent matrix (NL, 4, 4)"""
    res = lz((4, 4))
    for j, N in poly.items():
        res += np.tensordot(T[j], N, axes=(list(range(1, j + 1)), list(range(j)))) if j else np.multiply.outer(T[0], N)
    return res


# ---------------------------------------------------------------- the process
def kinematics(sqrts, v):
    """forward_synth.events on the u side: p1 = b (+z), p2 = b~ (-z), k1 = W+, k2 = W- with (p1 - k2)^2 = -v s"""
    rs, v = mp.mpf(sqrts), mp.mpf(v)
    s, E = rs ** 2, rs / 2
    EX = rs / 2
    P = mp.sqrt(EX ** 2 - MW ** 2)
    c = (EX - (MW ** 2 + v * s) / (2 * E)) / P
    sn = mp.sqrt(1 - c ** 2)
    p1, p2 = [E, 0, 0, E], [E, 0, 0, -E]
    k2 = [EX, P * sn, mp.mpf(0), P * c]
    k1 = [rs - EX, -P * sn, mp.mpf(0), -P * c]
    return s, p1, p2, k1, k2


def polvecs(k):
    E, kx, kz = k[0], k[1], k[3]
    kk = mp.sqrt(kx ** 2 + kz ** 2)
    nx, nz = kx / kk, kz / kk
    return [[mp.mpf(0), nz, mp.mpf(0), -nx], [mp.mpf(0)] * 2 + [mp.mpf(1), mp.mpf(0)],
            [kk / MW, E * nx / MW, mp.mpf(0), E * nz / MW]]


def triple(q, ka, ea, kb, eb):
    """Yang-Mills vertex (momenta incoming) contracted with ea, eb: open index rho returned (upper)"""
    return [(dot(ea, eb) * (ka[r] - kb[r]) + eb[r] * dot(kb, ea) - eb[r] * dot(q, ea)
                         + ea[r] * dot(q, eb) - ea[r] * dot(ka, eb)) for r in range(4)]


class Point:
    def __init__(self, sqrts, v, mt, width_tree=0.0, eta=(-1, -1), mu2=None):
        self.s, p1, p2, k1, k2 = kinematics(sqrts, v)
        self.p1, self.p2, self.k1, self.k2 = p1, p2, k1, k2
        s, mt = self.s, mp.mpf(mt)
        self.mt, self.m2 = mt, mt ** 2
        self.u = dot([p1[i] - k2[i] for i in range(4)], [p1[i] - k2[i] for i in range(4)])
        self.mu2 = s if mu2 is None else mp.mpf(mu2)
        cw = MW / MZ
        sw2 = 1 - cw ** 2
        self.e = mp.mpf(1)          # overall electroweak normalisation cancels in c0
        g = self.e / mp.sqrt(sw2)
        self.gw, self.gz, self.sw2, self.cw = g / mp.sqrt(2), g / cw, sw2, cw
        self.eta = eta
        self.wt = mp.mpf(width_tree)
        r = [[mp.mpf(0)] * 4, p1, [p1[i] - k2[i] for i in range(4)], [-x for x in p2]]
        self.r = r
        m2v = [mp.mpf(0), mp.mpf(0), self.m2, mp.mpf(0)]
        self.loops = Loops(r, m2v, self.scal)

    def scal(self, S):
        s, u, m2, mu2, mw2 = self.s, self.u, self.m2, self.mu2, MW ** 2
        if S in ((0,), (1,), (3,), (0, 1), (0, 3)):
            return None
        return {(2,): lambda: A0(m2, mu2), (0, 2): lambda: B0_0m(u, m2, mu2), (1, 2): lambda: B0_0m(mw2, m2, mu2),
                (2, 3): lambda: B0_0m(mw2, m2, mu2), (1, 3): lambda: B0_00(s, mu2),
                (0, 1, 2): lambda: tri3(mw2, u, m2, mu2), (0, 2, 3): lambda: tri3(mw2, u, m2, mu2),
                (0, 1, 3): lambda: tri1(s, mu2), (1, 2, 3): lambda: lser(0, 0, c0_fin(s, mw2, m2)),
                (0, 1, 2, 3): lambda: box8(s, u, mw2, mw2, m2, mu2)}[S]()

    def tree(self, e1, e2):
        """i M0 = top exchange M0t + s channel Xs (4x4 between vbar(p2) .. u(p1)), with the W vertices V1, V2 and the
        top propagator numerator Pm and denominator dtree"""
        I = mp.mpc(0, 1)
        r, m, m2 = self.r, self.mt, self.m2
        e1s, e2s = slash(e1), slash(e2)
        V1, V2 = -I * self.gw * e1s.dot(PL), -I * self.gw * e2s.dot(PL)       # W+ at the p2 end, W- at the p1 end
        Pm = slash(r[2]) + m * ONE
        dtree = self.u - m2 + I * m * self.wt
        Stop = I * Pm / dtree
        M0t = V1.dot(Stop).dot(V2)
        # s channel: gamma and Z, triple vertex with the outgoing W's (incoming momenta -k)
        q = [self.p1[i] + self.p2[i] for i in range(4)]
        J = triple(q, [-x for x in self.k2], e2, [-x for x in self.k1], e1)
        Jlow = [J[i] * METRIC[i] for i in range(4)]
        Js = sum((GAM[i] * Jlow[i] for i in range(4)), ZERO4.copy())          # gamma^rho J_rho
        ga = (-I * self.e * QB) * (-I / self.s) * (-I * self.e) * self.eta[0]
        zc = (-I * self.gz) * (-I / (self.s - MZ ** 2 + I * MZ * WZ)) * (-I * self.gz * self.cw ** 2) * self.eta[1]
        Xs = ga * Js + zc * Js.dot(T3B * PL - QB * self.sw2 * ONE)
        return M0t + Xs, M0t, Xs, V1, V2, Pm, dtree

    def amplitudes(self, e1, e2, parts=False):
        """(i M0 as 4x4 matrix between vbar(p2) .. u(p1), i M1 Laurent (NL,4,4)) for W+ polarisation e1, W- e2;
        g_s = 1, C_F included"""
        I = mp.mpc(0, 1)
        r, m, m2 = self.r, self.mt, self.m2
        M0, M0t, Xs, V1, V2, Pm, dtree = self.tree(e1, e2)
        Stop = I * Pm / dtree
        # loops: common factor (i/16pi^2) (-i)^2 i^3 (-i) C_F (box, triangles, self-energy) ; s vertex i^2 (-i)
        pre = I / (16 * mp.pi ** 2) * (-1) * (I ** 3) * (-I) * CF
        pres = I / (16 * mp.pi ** 2) * (-1) * (I ** 2) * (-I) * CF
        L = self.loops
        q1, q2, q3 = ("q", slash(r[1])), ("q", slash(r[2]) + m * ONE), ("q", slash(r[3]))
        box = integrate(gluon_sandwich([q3, V1, q2, V2, q1]), L((0, 1, 2, 3), 3))
        tri_a = integrate(gluon_sandwich([q2, V2, q1]), L((0, 1, 2), 2))
        tri_b = integrate(gluon_sandwich([q3, V1, q2]), L((0, 2, 3), 2))
        se = integrate(gluon_sandwich([q2]), L((0, 2), 1))
        P = Pm / dtree
        lap = lambda A, X, B: np.matmul(np.matmul(A, X), B)
        pieces = {"box": pre * box, "tri_a": pre * lap(V1.dot(P), tri_a, ONE), "tri_b": pre * lap(ONE, tri_b, P.dot(V2)),
                  "se": pre * lap(V1.dot(P), se, P.dot(V2))}
        M1 = sum(pieces.values())
        # on-shell mass counterterm: vbar V1 iS (-i dm) iS V2 u, dm = -m kappa (3/eps + 5 + 3 ln(mu^2/m^2))
        kappa = CF / (16 * mp.pi ** 2)
        dm = -m * kappa * lser(0, 3, 5 + 3 * mp.log(self.mu2 / m2))
        ct = np.multiply.outer(-I * dm, V1.dot(Stop).dot(Stop).dot(V2))
        sv = pres * integrate(gluon_sandwich([q3, Xs, q1]), L((0, 1, 3), 2))
        M1 = M1 + ct + sv
        if parts:
            return M0, M1, dict(pieces, ct=ct, sv=sv, M0t=M0t, Xs=Xs)
        return M0, M1

    def c0(self, proj=None):
        """(c2, c1, c0) = Laurent coefficients of 2 Re(M1 M0*) / |M0|^2 / (alpha_s / 2pi) in this file's 4-dim-numerator
        scheme, and R = {s: Re(M0_s M0*) / |M0|^2, t: the same for the top-exchange Born}; proj: quark chirality"""
        num, den, R = lser(0, 0, 0), mp.mpf(0), {"s": mp.mpf(0), "t": mp.mpf(0)}
        p1s, p2s = slash(self.p1), slash(self.p2)
        if proj is not None:
            p1s = proj.dot(p1s)
        for e1 in polvecs(self.k1):
            for e2 in polvecs(self.k2):
                M0, M1, pc = self.amplitudes(e1, e2, parts=True)
                B = bar(M0)
                tr = lambda X: np.trace(X.dot(p1s).dot(B).dot(p2s))
                den += mp.re(tr(M0))
                R["s"] += mp.re(tr(pc["Xs"]))
                R["t"] += mp.re(tr(pc["M0t"]))
                for k in range(NL):
                    num[k] += tr(M1[k])
        # alpha_s = g_s^2 / 4 pi = 1 / 4 pi  ->  / (alpha_s / 2 pi) = * 8 pi^2
        return [mp.re(2 * x / den) * 8 * mp.pi ** 2 for x in num], {k: x / den for k, x in R.items()}


def to_hv(c0, R):
    """'t Hooft-Veltman c0 from this scheme's: the D-dim gluon-index and loop-momentum algebra adds, per UV-divergent
    subgraph, -8 eps C00 -> -2 kappa x (tree) for each quark-current vertex (the s-channel one, both b-W-t ones) and
    +kappa (Pslash - m) to the renormalised top self-energy (delta m: 5 -> 4), +kappa x the top Born; so
    M1_HV = M1 + kappa (-2 M0_s - 3 M0_t), c0_HV = c0 + C_F (-2 R_s - 3 R_t). The s-channel part alone is checked
    against the known form factor (selftest 6)"""
    return c0 + float(CF) * (-2 * R["s"] - 3 * R["t"]) if isinstance(c0, float) else c0 + CF * (-2 * R["s"] - 3 * R["t"])


# ---------------------------------------------------------------- checks and comparison
def born_LL(sqrts, v, mt, proj, eta=(-1, -1)):
    """|M0|^2 summed over spins for two longitudinal W's, quark chirality proj"""
    pt = Point(sqrts, v, mt, eta=eta)
    M0 = pt.tree(polvecs(pt.k1)[2], polvecs(pt.k2)[2])[0]
    return mp.re(np.trace(M0.dot(proj.dot(slash(pt.p1))).dot(bar(M0)).dot(slash(pt.p2))))


def selftest():
    # 1. tree: gauge cancellation of the longitudinal growth, each b chirality. It fixes eta = (-1, -1), the sign of
    #    triple() against the fermion vertices: b_R needs gamma and Z alike, b_L the s channel against the top
    for proj, nm in ((PL, "b_L"), (PR, "b_R")):
        a, b = born_LL(1e4, 0.3, 172.5, proj), born_LL(1e7, 0.3, 172.5, proj)
        assert abs(b / a - 1) < 0.05, (nm, a, b)
        bad = born_LL(1e7, 0.3, 172.5, proj, eta=(-1, 1)) / born_LL(1e4, 0.3, 172.5, proj, eta=(-1, 1))
        assert bad > 1e3, (nm, bad)      # the wrong relative sign grows as (s/MW^2)^2
    # 2. the finite triangle: its inner integral against direct quadrature (s + i delta), the whole against a 2-d
    #    Feynman-parameter integral at s < 0
    with mp.workdps(20):
        m2, mw2 = mp.mpf(172.5) ** 2, MW ** 2
        for s in (mp.mpf(3e5), mp.mpf(-3e5), mp.mpf(1e10)):
            for t in (mp.mpf("0.05"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.999")):
                A, B = t * (m2 - (1 - t) * mw2), (1 - t) ** 2 * mp.mpc(s, 1e-9 * abs(s))
                br = [0, 1] if mp.re(1 - 4 * A / B) <= 0 or s < 0 else \
                    [0, (1 - mp.sqrt(1 - 4 * A / s / (1 - t) ** 2)) / 2, (1 + mp.sqrt(1 - 4 * A / s / (1 - t) ** 2)) / 2, 1]
                num = mp.quad(lambda x: 1 / (A - B * x * (1 - x)), br)
                ref = c0_inner(t, s, mw2, m2)
                assert abs(num - ref) < 1e-6 * abs(ref), (s, t, num, ref)
    with mp.workdps(15):
        s = mp.mpf(-3e5)
        Delta = lambda t, xi: t * (m2 - (1 - t) * mw2) - (1 - t) ** 2 * xi * (1 - xi) * s
        d2 = mp.quad(lambda t, xi: -(1 - t) / Delta(t, xi), [0, 1], [0, 1])
        assert abs(d2 - c0_fin(s, mw2, m2)) < 1e-12 * abs(d2), d2
    # 3. self-energy from the tensor engine against B0, B1: -2 (B0 + B1) Pslash + 4 m B0
    pt = Point(1e4, 1e-2, 172.5)
    se = integrate(gluon_sandwich([("q", slash(pt.r[2]) + pt.mt * ONE)]), pt.loops((0, 2), 1))
    b0 = B0_0m(pt.u, pt.m2, pt.mu2)
    b1 = (-A0(pt.m2, pt.mu2) - (pt.u - pt.m2) * b0) / (2 * pt.u)
    ref = np.multiply.outer(-2 * (b0 + b1), slash(pt.r[2])) + np.multiply.outer(4 * pt.mt * b0, ONE)
    assert max(abs(x) for x in (se - ref).ravel()) < mp.mpf(10) ** (-40)
    # 4. rank-2 triangle tensor contracted with g (4-dim) + its l~^2 part: q^2 = D0 -> int q^2/(D0 D1 D2) = B0(D1 D2)
    T = pt.loops((0, 1, 2), 2)
    gmet = np.diag([mp.mpf(x) for x in METRIC]).astype(object)
    q2_4 = np.tensordot(T[2], gmet, axes=([1, 2], [0, 1]))
    # int q^2 = int q_4^2 + int q~^2 and int q~^2 = (D - 4) C00, C00 = the g_perp coefficient: check only the pole,
    # whose 4-dim part must equal B0(1,2)'s pole (UV): coefficient of 1/eps of g_ab T^ab is 4 * 1/4 = 1
    # and the finite part: int q_4^2 = B0 - (D - 4) C00 = B0 + 1/2 (C00's UV pole 1/(4 eps))
    b12 = B0_0m(MW ** 2, pt.m2, pt.mu2)
    assert abs(q2_4[0]) + abs(q2_4[1] - 1) + abs(q2_4[2] - b12[2] - mp.mpf(1) / 2) < mp.mpf(10) ** (-40), q2_4
    # 5. universal poles of the full virtual: c2 = -2 C_F, c1 = -3 C_F, at both masses and in the forward region
    for sq, v, mt in ((1e3, 0.3, 172.5), (1e5, 1e-6, 300.0)):
        (c2, c1, c0), R = Point(sq, v, mt).c0()
        assert abs(R["s"] + R["t"] - 1) < 1e-40, R
        assert abs(c2 + 2 * CF) < 1e-20 and abs(c1 + 3 * CF) < 1e-15, (sq, v, mt, c2, c1)
    # 6. s-channel alone (top coupling off): the massless form factor, C_F (-8 + pi^2) in HV, -6 + pi^2 in this scheme
    pt = Point(1e3, 0.3, 172.5)
    pt.gw = mp.mpf(0)
    (c2, c1, c0), R = pt.c0()
    assert abs(c0 - CF * (-6 + mp.pi ** 2)) < 1e-20 and abs(to_hv(c0, R) - CF * (-8 + mp.pi ** 2)) < 1e-20, c0
    # 7. the tree widths as the builds patch them (top_heldout.json's 172.5 and 300; top_heldout.new_entry's 100)
    assert (width(172.5), width(300.0), width(100.0)) == (1.4915, 8.729709, 0.093931)
    print("selftest ok")


def stored():
    """{(m_t, sqrt s): (v, c0)} of MadLoop on b b~ -> W+W- u side"""
    out = {}
    d = json.load(open(os.path.join(DATA, "top_heldout.json")))
    for key, mt in (("v4_bbx_wpwm_nlo:u", 172.5), ("v4_bbx_wpwm_mt300_nlo:u", 300.0)):
        for rs, rec in d[key].items():
            if rs.isdigit():
                out[(mt, float(rs))] = (np.array(rec["v"]), np.array(rec["c0"], float))
    f = json.load(open(os.path.join(DATA, "forward_synth_all.json")))["v4_bbx_wpwm_nlo:u"]
    for rs, rec in f.items():
        if rs.isdigit() and (172.5, float(rs)) not in out:
            out[(172.5, float(rs))] = (np.array(rec["v"]), np.array(rec["c0"], float))
    return out


def compute(mt, rs, v, width_tree=None, dps=None):
    """(c0 in HV, R_s, R_t) at one point; the tree top propagator carries the build's width (MadGraph's Breit-Wigner);
    dps: working digits (default the module's 60)"""
    w = width(mt) if width_tree is None else width_tree
    with mp.workdps(dps or mp.mp.dps):
        (c2, c1, c0), R = Point(rs, v, mt, width_tree=w).c0()
        return float(to_hv(c0, R)), float(R["s"]), float(R["t"])


def pieces_c0(mt, rs, v, mu2=None, dps=None):
    """each graph's eps^0 share of c0 (HV), at mu^2 (default s): box, tri_a (p1 vertex), tri_b, se, ct, sv, and r2 =
    C_F (-2 R_s - 3 R_t) (the HV rational terms); they sum to c0"""
    w = width(mt)
    with mp.workdps(dps or mp.mp.dps):
        return _pieces(mt, rs, v, mu2, w)


def _pieces(mt, rs, v, mu2, w):
    pt = Point(rs, v, mt, width_tree=w, mu2=mu2)
    acc, den, R = {}, mp.mpf(0), {"s": mp.mpf(0), "t": mp.mpf(0)}
    p1s, p2s = slash(pt.p1), slash(pt.p2)
    for e1 in polvecs(pt.k1):
        for e2 in polvecs(pt.k2):
            M0, M1, pc = pt.amplitudes(e1, e2, parts=True)
            B = bar(M0)
            tr = lambda X: np.trace(X.dot(p1s).dot(B).dot(p2s))
            den += mp.re(tr(M0))
            R["s"] += mp.re(tr(pc["Xs"]))
            R["t"] += mp.re(tr(pc["M0t"]))
            for k in ("box", "tri_a", "tri_b", "se", "ct", "sv"):
                acc[k] = acc.get(k, 0) + tr(pc[k][2])
    out = {k: float(mp.re(2 * x / den) * 8 * mp.pi ** 2) for k, x in acc.items()}
    out["r2"] = float(CF * (-2 * R["s"] - 3 * R["t"]) / den)
    return out


def _pjob(a):
    return pieces_c0(*a)


def forward(us=None, sq=(1e8, 1e9), mts=(172.5, 300.0), mu2=1.0, workers=None):
    """leading-power Dc0(s, u) = DA(u) + DB(u) ln(s / GeV^2) read from the tool at sqrt s = 1e8, 1e9 GeV (v = |u|/s
    ~ 3e-9 at the largest |u| = 1e3 m_t(172.5)^2 and sqrt s 1e8; the power terms, read as check_3e9, reach 3e-7), per graph at a fixed mu^2 = 1 GeV^2 (the pieces'
    mu dependence cancels in the sum, which is mu-independent), with a third energy as the leading-power check"""
    from concurrent.futures import ProcessPoolExecutor
    us = us or [float(x) for x in 10.0 ** np.arange(-3, 3.01, 0.25) * 172.5 ** 2]
    allsq = tuple(sq) + (3e9,)
    tasks = [(mt, rs, u / rs ** 2, mu2) for mt in mts for rs in allsq for u in us]
    [width(mt) for mt in mts]   # cached before the fork
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        res = dict(zip(tasks, ex.map(_pjob, tasks, chunksize=1)))
    rows = []
    for u in us:
        d = {rs: {k: res[(mts[1], rs, u / rs ** 2, mu2)][k] - res[(mts[0], rs, u / rs ** 2, mu2)][k]
                  for k in res[(mts[0], rs, u / rs ** 2, mu2)]} for rs in allsq}
        tot = {rs: sum(d[rs].values()) for rs in allsq}
        l1, l2, l3 = (np.log(rs ** 2) for rs in allsq)
        DB = (tot[sq[1]] - tot[sq[0]]) / (l2 - l1)
        DA = tot[sq[0]] - DB * l1
        pred3 = DA + DB * l3
        DBp = {k: (d[sq[1]][k] - d[sq[0]][k]) / (l2 - l1) for k in d[sq[0]]}
        rows.append({"u": u, "DA": DA, "DB": DB, "check_3e9": tot[allsq[2]] - pred3, "DB_by_graph": DBp})
    return rows


def _job(a):
    return compute(*a)


def compare(out=os.path.join(DATA, "top_pv.json"), workers=None):
    """every stored MadLoop point: c0 from this tool (HV) against MadLoop's; Dc0 = c0(300) - c0(172.5) on the same
    momenta (top_heldout.json) against MadLoop's Dc0"""
    from concurrent.futures import ProcessPoolExecutor
    st = stored()
    keys = sorted(st)
    tasks = [(mt, rs, float(v)) for mt, rs in keys for v in st[(mt, rs)][0]]
    [width(mt) for mt, _ in keys]   # cached before the fork
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        res = list(ex.map(_job, tasks, chunksize=1))
    rec, i = {}, 0
    for mt, rs in keys:
        v, ml = st[(mt, rs)]
        r = res[i:i + len(v)]
        i += len(v)
        rec[f"{mt:g}:{int(rs)}"] = {"v": v.tolist(), "c0_madloop": [None if not np.isfinite(x) else x for x in ml],
                                 "c0_pv": [x[0] for x in r], "R_s": [x[1] for x in r], "R_t": [x[2] for x in r]}
    json.dump(rec, open(out, "w"), indent=1)
    return rec


def report(rec):
    """per (m_t, sqrt s): max and median |c0_pv - c0_madloop|; per sqrt s: the same for Dc0; the deviations above 0.01
    listed with v, which MadLoop's unstable points (n_bad, NaN) can produce"""
    lines = []
    for k, r in rec.items():
        ml = np.array([np.nan if x is None else x for x in r["c0_madloop"]])
        d = np.array(r["c0_pv"]) - ml
        ok = np.isfinite(d)
        big = [(f"{v:.1e}", f"{x:+.3g}") for v, x in zip(np.array(r["v"])[ok], d[ok]) if abs(x) > 0.01]
        lines.append(f"c0  m_t:sqrt s {k}: {ok.sum()} points, max |dev| {np.abs(d[ok]).max():.2e}, median "
                     f"{np.median(np.abs(d[ok])):.2e}; |dev| > 0.01 at {big}")
        # the onset: the largest v where |dev| first passes 0.01 and 0.05 (MadLoop's departure, read from above)
        on = [next((f"{v:.1e} ({x:+.3g})" for v, x in sorted(zip(np.array(r["v"])[ok], d[ok]), reverse=True)
                    if abs(x) > t), "none") for t in (1e-2, 5e-2)]
        lines.append(f"    onset: |dev| > 0.01 first at v {on[0]}, > 0.05 at v {on[1]}")
    for rs in ("100000", "300000", "1000000"):
        a, b = rec.get(f"172.5:{rs}"), rec.get(f"300:{rs}")
        if not (a and b):
            continue
        mla = np.array([np.nan if x is None else x for x in a["c0_madloop"]])
        mlb = np.array([np.nan if x is None else x for x in b["c0_madloop"]])
        d = (np.array(b["c0_pv"]) - np.array(a["c0_pv"])) - (mlb - mla)
        ok = np.isfinite(d)
        big = [(f"{v:.1e}", f"{x:+.3g}") for v, x in zip(np.array(a["v"])[ok], d[ok]) if abs(x) > 0.01]
        lines.append(f"Dc0 sqrt s {rs}: {ok.sum()} points, max |dev| {np.abs(d[ok]).max():.2e}, median "
                     f"{np.median(np.abs(d[ok])):.2e}; |dev| > 0.01 at {big}")
    return "\n".join(lines)


def bar_15b(rec):
    """rev 15b's bar, written before this tool: DB(u) (d Dc0 / d ln s at fixed |u|, top_dmt.s_slope, 100 -> 1000 TeV)
    within 0.05 of the data at every |u| >= 0.01 m_t(172.5)^2, and c_loc(v) (top_dmt.local_slopes, 1000 TeV, v = 2e-3
    .. 1e-4, |u| >= 3 m_t(300)^2) within 0.05 of MadLoop's. The same readers on the tool's c0 and on MadLoop's"""
    sys.path.insert(0, HERE)
    import top_dmt as T
    A = {rs: {"v": rec[f"172.5:{rs}"]["v"], "c0": rec[f"172.5:{rs}"]["c0_pv"]} for rs in ("100000", "1000000")}
    B = {rs: {"v": rec[f"300:{rs}"]["v"], "c0": rec[f"300:{rs}"]["c0_pv"]} for rs in ("100000", "1000000")}
    nan = lambda x: [np.nan if y is None else y for y in x]
    Am = {rs: {"v": A[rs]["v"], "c0": nan(rec[f"172.5:{rs}"]["c0_madloop"])} for rs in A}
    Bm = {rs: {"v": B[rs]["v"], "c0": nan(rec[f"300:{rs}"]["c0_madloop"])} for rs in B}
    tool = {round(u, 6): b for u, b, _, _ in T.s_slope(A, B, "100000", "1000000")}
    # the tool on MadLoop's finite points only (both masses' NaN removed): separates the reader's interpolation over
    # MadLoop's failed points from a difference of the amplitudes
    msk = {rs: np.isnan(Am[rs]["c0"]) | np.isnan(Bm[rs]["c0"]) for rs in A}
    Ak = {rs: {"v": A[rs]["v"], "c0": np.where(msk[rs], np.nan, A[rs]["c0"]).tolist()} for rs in A}
    Bk = {rs: {"v": B[rs]["v"], "c0": np.where(msk[rs], np.nan, B[rs]["c0"]).tolist()} for rs in B}
    masked = {round(u, 6): b for u, b, _, _ in T.s_slope(Ak, Bk, "100000", "1000000")}
    data = {round(u, 6): b for u, b, _, _ in T.s_slope(Am, Bm, "100000", "1000000")}
    rows, ok_db = [], True
    for u in sorted(set(tool) & set(data)):
        if u < 0.01 * T.M1 ** 2:
            continue
        good = abs(tool[u] - data[u]) <= 0.05
        ok_db &= good
        rows.append(f"{u / T.M1 ** 2:.2e}:{data[u]:+.3f}/{tool[u]:+.3f}{'' if good else ' FAIL'}"
                    + ("" if good else f" (tool on MadLoop's finite points {masked.get(u, np.nan):+.3f})"))
    s = 1e12
    out = {}
    for nm, (a, b) in (("tool", (A, B)), ("data", (Am, Bm))):
        v = np.array(a["1000000"]["v"])
        dc = np.array(b["1000000"]["c0"], float) - np.array(a["1000000"]["c0"], float)
        vm, um, c = T.local_slopes(v, dc, s, T.M1, T.M2)
        out[nm] = {round(float(x), 12): (float(y), float(z)) for x, y, z in zip(vm, um, c)}
    cl, ok_c = [], True
    for x in sorted(set(out["tool"]) & set(out["data"])):
        um, ct = out["tool"][x]
        if not (1e-4 / 1.3 <= x <= 2e-3 * 1.3 and um >= 3 * T.M2 ** 2):
            continue
        cd = out["data"][x][1]
        good = abs(ct - cd) <= 0.05
        ok_c &= good
        cl.append(f"{x:.1e}:{cd:+.3f}/{ct:+.3f}{'' if good else ' FAIL'}")
    return (f"DB(u), |u|/m_t(172.5)^2 : MadLoop / tool (all points), bar 0.05: {'PASS' if ok_db else 'FAIL'}\n  " + " ".join(rows)
            + f"\nc_loc(v) at 1000 TeV, v : MadLoop / tool, bar 0.05: {'PASS' if ok_c else 'FAIL'}\n  " + " ".join(cl))


def dps_check(tol=1e-6):
    """precision independence: dps 60 against dps 100 on the v = 1e-11 points at 1000 TeV (compute) and at forward()'s
    corner (smallest |u| 1e-3 m_t(172.5)^2 ~ 30 GeV^2, sqrt s 3e9 GeV, mu^2 = 1: pieces_c0), both masses; every
    returned number within tol"""
    u0 = 1e-3 * 172.5 ** 2
    lines, ok = [], True
    for mt in (172.5, 300.0):
        for nm, f, a in (("1000 TeV v 1e-11, compute", compute, (mt, 1e6, 1e-11)),
                         ("forward corner, pieces_c0", pieces_c0, (mt, 3e9, u0 / 9e18, 1.0))):
            r60, r100 = f(*a, dps=60), f(*a, dps=100)
            r60, r100 = (list(r.values()) if isinstance(r, dict) else list(r) for r in (r60, r100))
            dev = max(abs(x - y) for x, y in zip(r60, r100))
            ok &= dev < tol
            lines.append(f"m_t {mt:g} {nm}: max |dps 60 - dps 100| {dev:.1e} over {len(r60)} numbers "
                         f"(c0 or first piece {r60[0]:+.8f})")
    # control: the working precision does reach the numbers (dps 25 at the corner is below the Gram cancellation)
    a = (300.0, 3e9, u0 / 9e18, 1.0)
    lo = max(abs(x - y) for x, y in zip(pieces_c0(*a, dps=25).values(), pieces_c0(*a, dps=100).values()))
    lines.append(f"control, m_t 300 forward corner: max |dps 25 - dps 100| {lo:.1e} (must be nonzero)")
    ok &= lo > 0
    return f"dps 60 against 100, bar {tol:g}: {'PASS' if ok else 'FAIL'}\n" + "\n".join(lines)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "point":
        # point m_t sqrt_s v [--dps N]
        mt, rs, v = map(float, sys.argv[2:5])
        dps = int(sys.argv[6]) if sys.argv[5:6] == ["--dps"] else None
        c, rs_, rt = compute(mt, rs, v, dps=dps)
        print(f"c0 HV {c:.10f}  R_s {rs_:.6f} R_t {rt:.6f}")
    elif cmd == "compare":
        print(report(compare()))
    elif cmd == "forward":
        rows = forward()
        json.dump(rows, open(os.path.join(DATA, "top_pv_forward.json"), "w"), indent=1)
        for r in rows:
            print(f"|u|/m_t(172.5)^2 {r['u'] / 172.5 ** 2:9.3e}  DB {r['DB']:+.5f}  DA {r['DA']:+.4f}  "
                  f"(3e9 check {r['check_3e9']:+.1e})  DB by graph " +
                  " ".join(f"{k} {x:+.3f}" for k, x in r["DB_by_graph"].items()))
    elif cmd == "dps":
        txt = dps_check()
        open(os.path.join(DATA, "top_pv_dps.txt"), "w").write(txt + "\n")
        print(txt)
    elif cmd == "report":
        rec = json.load(open(os.path.join(DATA, "top_pv.json")))
        print(report(rec))
        print(bar_15b(rec))

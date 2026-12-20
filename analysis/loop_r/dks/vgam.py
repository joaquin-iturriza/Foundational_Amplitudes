import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# loop_r step 27 rev 5: q q~ -> V gamma V/B from DKS hep-ph/9803250 eqs. 4.4-4.7 (60-digit dkshp), the one-mass box against 1/2(L^2 - ln^2(1 + M^2/|t|)); python vgam.py 91.19 > vgam_91.txt
from dkshp import *  # the 60-digit version of the same formulas (dks.py, its float twin, dropped as a duplicate)
def ReLs1(r1, r2):  # Re Ls_{-1}(r1,r2), r real (possibly negative): Re[ln r1 ln r2] = ln|r1| ln|r2| - pi^2 [both neg]
    v = ReLi2(1-r1) + ReLi2(1-r2) + mp.log(abs(r1))*mp.log(abs(r2)) - mp.pi**2/6
    if r1 < 0 and r2 < 0: v -= mp.pi**2
    return v
def amps(q):
    Ta, Tb, Fa_, Fb_ = amps_ab(q)
    return Ta+Tb, {k: Fa_[k]+Fb_[k] for k in Fa_}
def amps_ab(q):  # (4.4)-(4.7): A^a_gamma (photon on the leg-2 side) and A^b_gamma apart, photon +
    a, b, ab = q.a, q.b, q.ab
    s12, s34, s15, s25 = q.S(1,2), q.S(3,4), q.S(1,5), q.S(2,5)
    Ta = -1j*a(1,3)**2*b(1,5)/(a(3,4)*a(2,5)*(s12-s34))
    Tb = -1j*a(1,3)**2*b(2,5)/(a(3,4)*a(1,5)*(s12-s34))
    Fa_ = {'box': a(1,3)**2/(a(1,5)*a(3,4)*a(2,5))*ReLs1(s25/s34, s12/s34),
           'rest': 0.5*a(1,2)*a(3,5)*b(4,5)*b(2,5)/a(2,5)*L1(s34/s12)/s12**2
                   - 1.5*a(1,3)*b(4,5)/a(2,5)*L0(s34/s12)/s12
                   - 0.5*b(2,4)*b(4,5)/(b(1,2)*b(3,4)*a(2,5))}
    Fb_ = {'box': a(1,2)**2*a(3,5)**2/(a(3,4)*a(1,5)*a(2,5)**3)*ReLs1(s12/s34, s15/s34),
           'rest': -0.5*a(2,3)**2*b(2,5)**2*a(1,5)/(a(3,4)*a(2,5))*L1(s34/s15)/s15**2
                   + a(2,3)*b(2,5)*(a(1,2)*a(3,5)+a(1,3)*a(2,5))/(a(3,4)*a(2,5)**2)*L0(s34/s15)/s15
                   - 0.5*a(1,2)**2*a(3,5)**2*b(2,5)/(a(3,4)*a(1,5)*a(2,5)**2)*(s15*L1(s34/s12)/s12**2 + 3*L0(s34/s12)/s12)
                   - 0.5*a(2,3)*b(2,5)*a(3,5)/(b(1,2)*a(3,4)*a(2,5)**2)
                   - 0.5*b(1,4)*b(2,5)*b(4,5)/(b(1,2)*b(3,4)*b(1,5)*a(2,5))}
    return Ta, Tb, Fa_, Fb_
FLIP2 = {1:2, 2:1, 3:4, 4:3, 5:5}
def event_Vg(rs, t, M):  # dup-ok: the 2 -> V gamma event, one decay, not the V V one
    # t = s25 = (p2in - k5)^2 ; photon along incoming 2 when t->0
    s = rs**2; pin = rs/2; E5 = (s-M**2)/(2*rs)
    c = 1 + t/(2*pin*E5)   # t = -2 pin E5 (1-c)
    sn = mp.sqrt(max(0, 1-c*c))
    p1in = np.array([pin,0,0,pin]); p2in = np.array([pin,0,0,-pin])
    k5 = np.array([E5, E5*sn, 0, -E5*c]); P = p1in+p2in-k5
    k3, k4 = decay(P, M); R = rot()
    K = {1:-p1in, 2:-p2in, 3:k3, 4:k4, 5:k5}
    return {i: np.array([v[0], *(R@v[1:])]) for i, v in K.items()}
def X_Vg(rs, t, M, N=300):
    num = {}; den = 0
    for _ in range(N):
        K = event_Vg(rs, t, M)
        for q in (Sp(K), Sp(K, swap=True, perm=FLIP2)):  # photon + and photon - (flip2)
            A0, F = amps(q); w = abs(A0)**2; den += w
            for k, v in F.items(): num[k] = num.get(k, 0) + w*mp.re(1j*v/A0)
    return {k: float(mp.re(v/den)) for k, v in num.items()}
if __name__ == '__main__':
    rs, M = 1e5, float(sys.argv[1]) if len(sys.argv) > 1 else 91.19
    s = rs**2
    for at in [1e9, 1e8, 1e7, 1e6, 1e5, 1e4, 1e3, 1e2, 10, 1, 0.1, 0.01]:
        r = X_Vg(rs, -at, M)
        L = np.log(s/at); lam = np.log(1+M**2/at)
        guess = 0.5*(L**2 - lam**2)
        print(f"|t|={at:8.1e} L={L:6.2f} X={sum(r.values()):9.3f} box={r['box']:9.3f} rest={r['rest']:8.3f}  1/2(L^2-ln^2(1+M^2/|t|))={guess:9.3f}")

# W gamma (DKS sec. 4.3, (4.13)-(4.15)): Q_2 A^a_gamma + Q_1 A^b_gamma, Q_1 = 2/3 the u line (leg 1), Q_2 = -1/3 the
# d line (leg 2); photon - from flip2 with a <-> b exchanged (4.2). u d~ -> W+ gamma is the CP image of u~ d -> W- gamma
# (overall sign of the charges only). side 'u' (photon near the d~, s25 = t) on event_Vg as is; side 't' (photon near
# the u, s15 = t) with legs 1, 2 swapped.
Q1, Q2 = mp.mpf(2)/3, -mp.mpf(1)/3
def amp_Wg(K):
    out = []
    for q, sw in ((Sp(K), False), (Sp(K, swap=True, perm=FLIP2), True)):
        Ta, Tb, Fa_, Fb_ = amps_ab(q)
        if sw: Ta, Tb, Fa_, Fb_ = Tb, Ta, Fb_, Fa_   # (4.2): A^a(5-) = flip2 A^b(5+), A^b(5-) = flip2 A^a(5+)
        out.append((Q2*Ta + Q1*Tb, {k: Q2*Fa_[k] + Q1*Fb_[k] for k in Fa_}))
    return out
def X_Wg(rs, t, M, side, N=300):
    num = {}; den = 0
    for _ in range(N):
        K = event_Vg(rs, t, M)
        if side == 't': K = {**K, 1: K[2], 2: K[1]}
        for A0, F in amp_Wg(K):
            den += abs(A0)**2
            for k, v in F.items(): num[k] = num.get(k, 0) + mp.re(1j*v*mp.conj(A0))
    return {k: float(mp.re(v/den)) for k, v in num.items()}
def check_Wg(rs=1000., t=-3e5, m=1e-20, seed=4):
    """DKS (4.8): as the virtual photon's leptons 5 || 6 (W gamma*, the 6-point primitives of sec. 2),
    A^a + s12/(s12 - s34) A^b -> z/[56] A^a_gamma(P+) + (1-z)/<56> A^a_gamma(P-), A^a_gamma(P-) = flip2 A^b_gamma(P+);
    tree and finite part (F^b = 0). Returns (lhs/rhs) for tree and loop; both -> 1 as m -> 0."""
    import dkshp as D
    D.rng = np.random.default_rng(seed)
    K = D.event_VV_hp(rs, t, mp.mpf('80.419'), mp.mpf(m))
    q = Sp(K); qf = Sp(K, swap=True, perm={k: FLIP1[k] for k in K})
    s12, s34 = q.S(1, 2), q.S(3, 4)
    lt = treea(q) + s12/(s12 - s34)*D.treeb(q); ll = sum(Fa(q, qf).values())
    p = K[5][1:] + K[6][1:]; P = np.array([mp.sqrt(sum(p*p)), *p], dtype=object)
    z = K[5][0]/(K[5][0] + K[6][0])
    K5 = {1: K[1], 2: K[2], 3: K[3], 4: K[4], 5: P}
    ap = amps_ab(Sp(K5)); am = amps_ab(Sp(K5, swap=True, perm=FLIP2))
    rt = z/q.b(5, 6)*ap[0] + (1 - z)/q.a(5, 6)*am[1]
    rl = z/q.b(5, 6)*sum(ap[2].values()) + (1 - z)/q.a(5, 6)*sum(am[3].values())
    return complex(lt/rt), complex(ll/rl)
def check_Wg_equal_charges(rs=1e4, t=-3980., M=80.419, N=20, seed=11):
    """design step 27 rev 12 (C): with Q_1 = Q_2, X_Wg (side u) is X_Vg's charge-blind sum on the same decay angles;
    returns max relative difference over the primitives' sum"""
    global Q1, Q2
    import dkshp as D
    q = Q1, Q2
    try:
        Q1 = Q2 = mp.mpf(1)
        D.rng = np.random.default_rng(seed); a = sum(X_Vg(rs, t, M, N=N).values())
        D.rng = np.random.default_rng(seed); b = sum(X_Wg(rs, t, M, 'u', N=N).values())
    finally:
        Q1, Q2 = q
    return abs(a - b) / max(1, abs(a))

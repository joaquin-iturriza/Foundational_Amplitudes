# Numerical evaluation of DKS hep-ph/9803250 eqs (2.8),(2.14)-(2.20) [q qbar -> V1 V2, primitive a]
# and (4.4)-(4.7) [q qbar -> V gamma]. Real parts of the integral functions only (= average over parity pair).
import numpy as np, mpmath as mp
rng = np.random.default_rng(1)

def lam(k):
    E = k[0]; f = 1.0
    if E < 0: k = -k; f = 1j
    kp = k[0] + k[3]; r = mp.sqrt(kp + 0j)
    return f*np.array([r, (k[1]+1j*k[2])/r]), f*np.array([r, (k[1]-1j*k[2])/r])

def dot(p, q): return p[0]*q[0]-p[1]*q[1]-p[2]*q[2]-p[3]*q[3]

class Sp:
    def __init__(s, K, swap=False, perm=None):
        # K: dict label->momentum ; perm: label->label relabelling ; swap: <>,[] exchanged (flip)
        s.K = K; s.perm = perm or {i: i for i in K}; s.swap = swap
        s.L = {i: lam(K[i]) for i in K}
    def _a(s, i, j):
        li, lj = s.L[s.perm[i]][0], s.L[s.perm[j]][0]; return li[0]*lj[1]-li[1]*lj[0]
    def _b(s, i, j):
        li, lj = s.L[s.perm[i]][1], s.L[s.perm[j]][1]; return -(li[0]*lj[1]-li[1]*lj[0])
    def a(s, i, j): return s._b(i, j) if s.swap else s._a(i, j)
    def b(s, i, j): return s._a(i, j) if s.swap else s._b(i, j)
    def ab(s, i, J, j): return sum(s.a(i, l)*s.b(l, j) for l in J)
    def aa(s, i, L, M, j): return sum(s.a(i, l)*s.b(l, m)*s.a(m, j) for l in L for m in M)
    def bb(s, i, L, M, j): return sum(s.b(i, l)*s.a(l, m)*s.b(m, j) for l in L for m in M)
    def P(s, *I): return sum(s.K[s.perm[i]] for i in I)
    def S(s, *I): p = s.P(*I); return mp.re(dot(p, p))

def ReLi2(x): return mp.re(mp.polylog(2, x))
def L0(r): return mp.log(abs(r))/(1-r)
def L1(r): return (L0(r)+1)/(1-r)

def Ls2mh(s, t, m1, m2):  # Re of (2.17) second function, without constants from Im*Im
    return (-ReLi2(1-m1/t) - ReLi2(1-m2/t) - 0.5*(mp.log(abs(s/t))**2 - mp.pi**2)
            + 0.5*mp.log(abs(s/m1))*mp.log(abs(s/m2)))

def I3m(s12, s34, s56):
    d56 = s56-s12-s34; D = s12**2+s34**2+s56**2-2*s12*s34-2*s12*s56-2*s34*s56
    x, y = s12/s56, s34/s56; rho = 2*s56/(d56+mp.sqrt(D))
    v = 2*(mp.polylog(2, -rho*x)+mp.polylog(2, -rho*y)) + mp.log(rho*x)*mp.log(rho*y) \
        + mp.log(y/x)*mp.log((1+rho*y)/(1+rho*x)) + mp.pi**2/3
    return -mp.re(v)/mp.sqrt(D)

def bracket(q):
    s12, s34, s56, t134 = q.S(1,2), q.S(3,4), q.S(5,6), q.S(1,3,4)
    t234 = q.S(2,3,4)
    d12, d34, d56 = s12-s34-s56, s34-s12-s56, s56-s12-s34
    D = s12**2+s34**2+s56**2-2*s12*s34-2*s12*s56-2*s34*s56
    a, b, ab, aa, bb = q.a, q.b, q.ab, q.aa, q.bb
    g = ab(2,[5,6],1)
    lnx = mp.log(abs(t134*s12/s34**2))
    terms = {}
    terms['L1'] = 0.5*ab(6,[1],4)**2*t134/(b(3,4)*a(5,6)*g) * L1(s34/t134)/t134**2
    terms['L0'] = (2*ab(6,[1],4)*ab(6,[2,5],4)/(b(3,4)*a(5,6)*g)
                   - a(1,6)*a(2,6)*b(1,4)**2*t134/(b(3,4)*a(5,6)*g**2)) * L0(t134/s34)/s34
    terms['lnx'] = (-0.5*a(2,6)*b(1,4)*ab(6,[2,5],4)/(b(3,4)*a(5,6)*g**2)
                    - 0.75*ab(6,[2,5],4)**2/(b(3,4)*a(5,6)*t134*g)) * lnx
    lc = (1.5*d56*(t134-t234)*ab(3,[1,2],4)*ab(6,[1,2],5)/(g*D**2)
          + 1.5*a(3,6)*bb(4,[1,2],[3,4],5)/(g*D)
          + 0.5*ab(3,[4],5)*bb(4,[5,6],[1,2],5)/(b(5,6)*g*D)
          + b(1,4)*a(2,6)*t134*(a(3,6)*d12 - 2*aa(3,[4],[5],6))/(a(5,6)*g**2*D)
          + 0.5*t134/(g*D)*(a(3,4)*b(4,5)**2/b(5,6) + b(3,4)*a(3,6)**2/a(5,6) - 2*a(3,6)*b(4,5))
          + (ab(3,[1,4],5)/b(5,6) - a(3,4)*b(1,4)*a(2,6)/g)*(b(4,5)*d12 - 2*bb(4,[3],[6],5))/(g*D)
          + 4*(ab(3,[4],5)*ab(6,[1,3],4) + ab(6,[3],4)*ab(3,[2,4],5))/(g*D)
          + 2*d12/(g*D)*(b(4,5)*ab(3,[2,4],5)/b(5,6) - a(3,6)*ab(6,[1,3],4)/a(5,6)))
    terms['lc'] = lc*mp.log(abs(s34/s12))
    return terms

def Fa(q, qf):
    s12, s34, s56, t134, t234 = q.S(1,2), q.S(3,4), q.S(5,6), q.S(1,3,4), q.S(2,3,4)
    d12, d34, d56 = s12-s34-s56, s34-s12-s56, s56-s12-s34
    D = s12**2+s34**2+s56**2-2*s12*s34-2*s12*s56-2*s34*s56
    a, b, ab = q.a, q.b, q.ab
    g = ab(2,[5,6],1); gb = ab(1,[5,6],2)
    out = {}
    out['box'] = (a(1,3)**2*b(2,5)**2/(a(3,4)*b(5,6)*t134*gb)
                  - ab(2,[5,6],4)**2*ab(6,[2,5],1)**2/(b(3,4)*a(5,6)*t134*g**3)) * Ls2mh(s12, t134, s34, s56)
    tb, tf = bracket(q), bracket(qf)
    for k in tb: out[k] = tb[k] - tf[k]
    T = (1.5*s12*d12*(t134-t234)*ab(6,[1,2],5)*ab(3,[1,2],4)/(g*D**2)
         - 0.5*(3*s12+2*t134)*ab(6,[1,2],5)*ab(3,[1,2],4)/(g*D)
         + t134/(g**2*D)*(b(1,4)*a(2,6)*(ab(3,[6],5)*d56 - ab(3,[4],5)*d34)
                          - b(1,5)*a(2,3)*(ab(6,[5],4)*d56 - ab(6,[3],4)*d34))
         + a(3,6)*b(4,5)*s12*t134/(g*D)
         - a(3,4)*b(5,6)*ab(6,[1,2],4)**2/(g*D)
         + 2*a(1,6)*b(2,4)*(ab(6,[5],4)*d56 - ab(6,[3],4)*d34)/(b(3,4)*a(5,6)*D)
         + 2*ab(6,[2,5],4)/(g*D)*((ab(6,[5],2)*ab(2,[1],4)*d56 - ab(6,[2],1)*ab(1,[3],4)*d34
                                   + ab(6,[2,5],4)*s12*d12)/(b(3,4)*a(5,6)) + 2*ab(3,[2,6],5)*s12)
         - b(1,4)*a(2,6)*ab(3,[2,6],5)/g**2
         + 2*b(1,5)*a(2,3)*ab(6,[2,5],4)/g**2
         - b(1,4)*a(2,6)*ab(6,[2,5],4)*d12/(b(3,4)*a(5,6)*g**2)
         + 0.5/g*(3*ab(6,[2],4)*ab(6,[1],4)/(b(3,4)*a(5,6)) + ab(3,[2],5)*ab(3,[1],5)/(a(3,4)*b(5,6))
                  + b(1,4)*a(1,6)*b(4,5)/b(3,4) - b(2,4)*a(2,6)*a(3,6)/a(5,6)
                  + a(2,3)*b(2,5)*a(3,6)/a(3,4) - a(1,3)*b(1,5)*b(4,5)/b(5,6) + 4*a(3,6)*b(4,5))
         + 0.5/gb*(a(1,6)**2*b(2,4)**2/(b(3,4)*a(5,6)) - a(1,3)**2*b(2,5)**2/(a(3,4)*b(5,6)))
         - 0.5*b(1,4)**2*a(2,6)**2*(t134*d12 + 2*s34*s56)/(b(3,4)*a(5,6)*g**3))
    out['I3'] = T*I3m(s12, s34, s56)
    out['rat'] = (0.5*(t234*d12 + 2*s34*s56)/(g*D)*(b(4,5)**2/(b(3,4)*b(5,6)) + a(3,6)**2/(a(3,4)*a(5,6)))
                  + a(3,6)*b(4,5)*(t134-t234)/(g*D)
                  - 0.5*ab(6,[2,5],4)**2/(b(3,4)*a(5,6)*t134*g))
    return out

def treea(q):
    return 1j*q.a(1,3)*q.b(2,5)*q.ab(6,[2,5],4)/(q.S(3,4)*q.S(5,6)*q.S(1,3,4))

FLIP1 = {1:2, 2:1, 3:5, 5:3, 4:6, 6:4}

def rot():
    A = rng.normal(size=(3,3)); Q, _ = np.linalg.qr(A); return Q

def decay(P, M):  # dup-ok: float kinematics; decay_hp is the 60-digit twin the Z Z box cancellation (10^10) needs
    # isotropic two-body massless decay of P (mass M)
    c = rng.uniform(-1,1); ph = rng.uniform(0,2*mp.pi); s = mp.sqrt(1-c*c)
    k = 0.5*M*np.array([1, s*np.cos(ph), s*np.sin(ph), c])
    # boost rest frame -> P
    E, p = P[0], P[1:]; bvec = p/E; b2 = bvec@bvec; gam = E/M
    bp = bvec@k[1:]
    E2 = gam*(k[0]+bp)
    v = k[1:] + ((gam-1)*bp/b2 + gam*k[0])*bvec if b2 > 0 else k[1:]
    return np.array([E2, *v]), P - np.array([E2, *v])

def event_VV(rs, t, M1, M2):  # dup-ok: float twin of event_VV_hp, used by X_VV and the self check
    s = rs**2
    pin = rs/2
    E1 = (s+M1**2-M2**2)/(2*rs); pf = mp.sqrt((s-(M1+M2)**2)*(s-(M1-M2)**2))/(2*rs)
    # t = (p1in - P34)^2 = M1^2 - 2(pin E1 - pin pf cos)
    c = (M1**2 - t - 2*pin*E1)/(-2*pin*pf)
    sn = mp.sqrt(max(0, 1-c*c))
    R = rot()
    p1in = np.array([pin, 0, 0, pin]); p2in = np.array([pin, 0, 0, -pin])
    P34 = np.array([E1, pf*sn, 0, pf*c]); P56 = p1in + p2in - P34
    k3, k4 = decay(P34, M1); k5, k6 = decay(P56, M2)
    K = {1: -p1in, 2: -p2in, 3: k3, 4: k4, 5: k5, 6: k6}
    return {i: np.array([v[0], *(R@v[1:])]) for i, v in K.items()}

def X_VV(rs, t, M1, M2, N=400, lep_swap=False):
    num, den, parts = 0, 0, {}
    for _ in range(N):
        K = event_VV(rs, t, M1, M2)
        perm = {1:1,2:2,3:4,4:3,5:6,6:5} if lep_swap else None
        q = Sp(K, perm=perm)
        qf = Sp(K, swap=True, perm={k: (perm or {i:i for i in K})[FLIP1[k]] for k in K})
        A0 = treea(q); F = Fa(q, qf); w = abs(A0)**2
        for k, v in F.items():
            parts[k] = parts.get(k, 0) + w*(1j*v/A0).real
        den += w
    return {k: v/den for k, v in parts.items()}

if __name__ == '__main__':
    import sys
    K = event_VV(1000., -5000., 91., 80.)
    q = Sp(K)
    for i, j in [(1,2),(3,4),(1,5)]:
        print(i, j, q.a(i,j)*q.b(j,i), 2*dot(K[i],K[j]))

mp.mp.dps = 60
def rot_hp():
    a, b, c = [mp.mpf(x) for x in rng.uniform(0, 2*np.pi, 3)]
    def Rz(x): return mp.matrix([[mp.cos(x), -mp.sin(x), 0], [mp.sin(x), mp.cos(x), 0], [0, 0, 1]])
    def Rx(x): return mp.matrix([[1, 0, 0], [0, mp.cos(x), -mp.sin(x)], [0, mp.sin(x), mp.cos(x)]])
    return Rz(a)*Rx(b)*Rz(c)
def V(*x): return np.array([mp.mpf(v) if not isinstance(v, mp.mpf) else v for v in x], dtype=object)
def decay_hp(P, M):  # dup-ok: 60-digit twin of decay
    c = mp.mpf(rng.uniform(-1, 1)); ph = mp.mpf(rng.uniform(0, 2*np.pi)); s = mp.sqrt(1-c*c)
    k = M/2*V(1, s*mp.cos(ph), s*mp.sin(ph), c)
    E, p = P[0], P[1:]; bvec = p/E; b2 = sum(bvec*bvec); gam = E/M
    bp = sum(bvec*k[1:])
    E2 = gam*(k[0]+bp)
    v = k[1:] + ((gam-1)*bp/b2 + gam*k[0])*bvec
    k3 = np.array([E2, *v], dtype=object); return k3, P - k3
def event_VV_hp(rs, t, M1, M2):  # dup-ok: 60-digit twin of event_VV
    rs, t, M1, M2 = [mp.mpf(x) for x in (rs, t, M1, M2)]
    s = rs**2; pin = rs/2
    E1 = (s+M1**2-M2**2)/(2*rs); pf = mp.sqrt((s-(M1+M2)**2)*(s-(M1-M2)**2))/(2*rs)
    c = (M1**2 - t - 2*pin*E1)/(-2*pin*pf); sn = mp.sqrt(1-c*c)
    R = rot_hp()
    p1in = V(pin, 0, 0, pin); p2in = V(pin, 0, 0, -pin)
    P34 = V(E1, pf*sn, 0, pf*c); P56 = p1in + p2in - P34
    k3, k4 = decay_hp(P34, M1); k5, k6 = decay_hp(P56, M2)
    K = {1: -p1in, 2: -p2in, 3: k3, 4: k4, 5: k5, 6: k6}
    def rr(v):
        w = R*mp.matrix(list(v[1:])); return np.array([v[0], w[0], w[1], w[2]], dtype=object)
    return {i: rr(v) for i, v in K.items()}
def dot(p, q): return p[0]*q[0]-p[1]*q[1]-p[2]*q[2]-p[3]*q[3]
def lam(k):
    E = k[0]; f = 1
    if E < 0: k = -k; f = 1j
    kp = k[0] + k[3]; r = mp.sqrt(mp.mpc(kp))
    return [f*r, f*(k[1]+1j*k[2])/r], [f*r, f*(k[1]-1j*k[2])/r]

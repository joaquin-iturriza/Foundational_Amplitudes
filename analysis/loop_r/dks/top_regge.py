"""loop_r step 27 rev 15d (i) (design_step27.txt): the forward (Regge) expansion of b b~ -> W+W-'s top-exchange side,
Dc0 = c0(m_t = m2) - c0(m_t = m1) = DA(u) + DB(u) ln s at fixed u, |u| << s, derived, then checked on dks/top_pv.py.

Derivation (ours; the inputs are Bogdan-Grabovsky hep-ph/0701144 eq. (5), given/bogdan_grabovsky_hep-ph_0701144.txt):
 1. The one-loop massive-quark trajectory is a Dirac matrix, delta(q) ~ g^2 C_F (m - q/) int d^(D-2)r / ((m - r/)(q-r)^2)
    (q, r transverse). With Feynman parameters, int (m + r/) / ((m^2 + r^2)(q - r)^2) = m I0 + q/ I1,
    I_n = int_0^1 dx x^n [(1-x)(x|u| + m^2)]^(-1-eps), so delta = a + b q/ with a = m^2 I0 + |u| I1, b = m (I1 - I0).
 2. The Reggeon sits between (q/ + m)/(u - m^2) and the two b-W-t vertices: (q/ + m)(a + b q/) = (a + b m) q/ + (a m - b |u|).
    With massless b and left-handed W couplings, a gauge vertex keeps the top's chirality and a Goldstone (longitudinal
    W, Yukawa ~ m_t) vertex flips it. So TT and LL (both W's transverse, or both longitudinal) pick the q/ part and TL /
    LT pick the scalar part; the projections are omega_V = (m^2 + |u|) I1 and omega_S = (m^2 + |u|) I0. Their finite parts
    (the 1/eps pole is m-independent and cancels in Dc0):
      omega_V = ln(m^2 + |u|) - (m^2/|u|) ln(1 + |u|/m^2),      omega_S = 2 ln(m^2 + |u|) - ln m^2   (KLPV eq. (1.3)).
 3. Born weights per W-helicity class at leading power (r = m^2/M_W^2, x = |u|/m^2):  TT : LL : TL+LT = 1 : r^2/4 : r/x
    (checked against top_pv's tree: equal to 8 digits at every |u|). So f_S = (r/x)/(1 + r^2/4 + r/x), f_V = 1 - f_S.
 4. The ln s coefficient is -2 C_F times the trajectory (normalised by the massless cross term -2 C_F ln s ln|u| of C_F L^2):
      DB(u) = -2 C_F D[f_V omega_V + f_S omega_S],     D = (value at m2) - (value at m1).
 5. DA in the light regime |u| >> m^2: TT decouples (D A_TT -> 0); LL is a Yukawa process whose coupling runs from
    m_t to |u|: A_LL - A_TT -> -6 C_F ln(|u|/m^2) + kappa (kappa = 2 C_F, derived in rev 17 below), so
      DA -> D[f_LL (-6 C_F ln(|u|/m^2) + kappa)],  f_LL -> r^2/(4 + r^2),
    and the single log's m_t dependence at fixed s, c = (dDc0/dL)/ln(m2^2/m1^2) -> 6 C_F D[r^2/(4 + r^2)] / ln(m2^2/m1^2).
Rev 17 (below) closes DA at every |u| (zero width); rev 17b closes the build's tree top width (MadGraph's Breit-Wigner in
a spacelike propagator) in every class (lp_total_width). The width breaks the universality of the poles at
O((Gamma/m)^2 |u|/(|u| + m^2)) and so puts extra ln s and ln^2 s terms into c0 at mu^2 = s (MadLoop's convention).
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py selftest
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py check      # closed form vs top_pv -> data/top_regge_check.txt
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py scanpred   # rev 16: top_pv on the m_t 100/500 scan's points
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py deep       # rev 14e's deep windows on top_pv's c0
    .venv-cpu/bin/python analysis/loop_r/dks/top_regge.py lp         # rev 17/17b: the whole LP closed form -> data/top_regge_lp.txt
"""
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CF, MW2 = 4 / 3, 80.419 ** 2
CLS = {"TT": ((0, 0), (0, 1), (1, 0), (1, 1)), "LL": ((2, 2),), "S": ((0, 2), (1, 2), (2, 0), (2, 1))}


# ---------------------------------------------------------------- the closed form
def omega_v(u, m2):
    return math.log(m2 + u) - (m2 / u) * math.log1p(u / m2)


def omega_s(u, m2):
    return 2 * math.log(m2 + u) - math.log(m2)


def weights(u, m2):
    """leading-power Born fractions (TT, LL, S = TL + LT), r = m^2/M_W^2, x = |u|/m^2"""
    r, x = m2 / MW2, u / m2
    w = np.array([1.0, r * r / 4, r / x])
    return w / w.sum()


def B_of(u, m2):
    """-2 C_F (f_V omega_V + f_S omega_S): the m-dependent part of the ln s coefficient at one mass"""
    f = weights(u, m2)
    return -2 * CF * ((f[0] + f[1]) * omega_v(u, m2) + f[2] * omega_s(u, m2))


def DB(u, m1, m2):
    """|u| in GeV^2, m1, m2 top masses in GeV"""
    return B_of(u, m2 ** 2) - B_of(u, m1 ** 2)


def DA_light(u, m1, m2, kappa=2 * CF):
    g = lambda m: weights(u, m * m)[1] * (-6 * CF * math.log(u / (m * m)) + kappa)
    return g(m2) - g(m1)


def c_inf(m1, m2):
    f = lambda m: (m ** 2 / MW2) ** 2 / (4 + (m ** 2 / MW2) ** 2)
    return 6 * CF * (f(m2) - f(m1)) / math.log(m2 ** 2 / m1 ** 2)



# ---------------------------------------------------------------- rev 17: the whole leading-power c0 per class (zero width)
# Derivation (ours; m = mu = 1 units, x = |u|/m^2, w = M_W^2/m^2, c0 = A + B ln(s/m^2) at mu^2 = m^2):
#  - eps_L = k/M_W + delta, delta = -(2 M_W/s) k_other: the k/ part is, by the Ward identity, the Goldstone (Yukawa)
#    amplitude Y (scheme constant -15 C_F for LL, -9 C_F for S, -3 C_F for TT, with the on-shell Yukawa counterterm);
#    delta has no Born but survives in the loops (Goldstone equivalence fails at O(M_W^2/m^2) in the Regge limit).
#  - the box splits exactly by gamma^mu (l/-p2/) .. (l/+p1/) gamma_mu = 4(l-p2).(l+p1) + rest into an eikonal box (rank 1,
#    reduced here with the 3x3 Gram of p1, p2, q at leading power: needs s C(0,1,3), s C(1,2,3) -> ln^2(-s/m^2)/2 + pi^2/3
#    + 2 Li2(w), and the box8 limit) and two vertex triangles 2 X/(D0 D1 D2) (b_v); "rest" is nonzero only Yukawa-Yukawa
#    (= 4 C_F (1+x) C2) and for delta (-4 C_F w (1+x)(C2 + C12)), both derived in rev 17c (box_rest below).
#  - triangles (rank-2 PV on p1, q), self-energy and mass counterterm in closed form; the Dirac projections per class are
#    rational: TT: q/, p1/ -> (u - 1), p2/ -> -(u - 1); YY: q/ -> (u - 1); TY: 1 -> (u - 1)/m.
#  - delta's pieces sum to Phi_k = -4 C_F w (C2 + C12) (LL, each end) and Phi_T = 4 C_F w x (C2 + C12) (S).
#  - light limit: A_LL - A_TT -> -6 C_F ln x + 2 C_F (kappa = 2 C_F, derived: 4 C_F (1+x)(C0+C1+C2) -> 4 C_F (2 - ln x),
#    tri_YY - tri_TT -> C_F (3 - ln x), Phi_k -> 0).
import mpmath as _mp
mp = _mp
CF_ = _mp.mpf(4) / 3
def Li2(z): return mp.polylog(2,z)
def beik(x,w):
    """b_eik shares per class, as (A,B) in ln(s/m^2)"""
    u=-x; sig=x+w
    L1,Lw=mp.log(1+x),mp.log(1-w)
    C012=(Li2(w)-Li2(-x)+Lw**2-L1**2)/(w+x)
    # box*s*(u-m2) = (1, c1, c0): ln(-s) = l - i pi; at mu=m: Ls=Lsm, c1 = -(Ls + 2 ln((1+x)/(1-w)))
    # c0 = -4Li2((x+w)/(1+x)) - pi^2/3 + 2 Ls L1 - 2 Lw^2  (Re, A and B parts)
    box={0:(-4*Li2((x+w)/(1+x))-mp.pi**2/3-2*Lw**2, 2*L1)}
    tri1={0:(-mp.pi**2/2, 0, 1/mp.mpf(2))}   # s*C013 = L^2/2, L = l - i pi -> Re: l^2/2 - pi^2/2 (A, B, B2)
    c123=(-mp.pi**2/2+mp.pi**2/3+2*Li2(w), 0, 1/mp.mpf(2))   # Re s C123: l^2/2 - pi^2/2 + pi^2/3 + 2Li2(w)
    # s c + s D = [sC013 - sC123 - box - 2 sig C012]/(2u) + box/(u-1); the l^2 parts cancel between C013 and C123
    A_sc=(tri1[0][0]-c123[0]-box[0][0]-2*sig*C012)/(2*u)+box[0][0]/(u-1)
    B_sc=(-box[0][1])/(2*u)+box[0][1]/(u-1)
    TT=(2*CF_*(u-1)*(2*C012-A_sc), -2*CF_*(u-1)*B_sc)
    YY=(-2*CF_*(u-1)*A_sc, -2*CF_*(u-1)*B_sc)
    TY=(-2*CF_*box[0][0], -2*CF_*box[0][1])
    return {"TT":TT,"YY":YY,"TY":TY}
def bv_(x,w):
    u=-x; L1,Lw=mp.log(1+x),mp.log(1-w)
    sig=x+w
    C0=(Li2(w)-Li2(-x)+Lw**2-L1**2)/(w+x)
    B0u=2+(1-u)/u*mp.log(1-u)     # B0(u;0,m) finite at mu=m
    B0w=2+(1-w)/w*mp.log(1-w)
    R1=B0u-B0w; R2=-B0w+(1-u)*C0
    C2=-R1/sig; C1=-R2/sig-2*u*R1/sig**2
    return {"TT":2*CF_*(u-1)*(C1+C2+C0),"YY":2*CF_*(u-1)*(C2+C0),"TY":2*CF_*(u-1)*C0}
def sect(x):
    u=-x
    B0=2+(1-u)/u*mp.log(1-u); A0=1
    B1=(-A0-(u-1)*B0)/(2*u)
    a,b=-2*(B0+B1),4*B0
    v=CF_*(a*(u+1)+2*b)/(u-1); s=CF_*(2*a*u+b*(u+1))/(u-1)
    return {"se_v":v,"se_s":s,"ct_v":10*CF_/(1+x),"ct_s":5*CF_*(1-x)/(1+x)}

# ---------------- Laurent helpers: [c_-2, c_-1, c_0]
def L(a,b,c): return [mp.mpf(a),mp.mpf(b),mp.mpf(c)]
def ladd(*xs): return [sum(x[k] for x in xs) for k in range(3)]
def lsc(c,X): return [c*v for v in X]
def lmulD(f,X):
    """(f0 + f1 eps + f2 eps^2) * X"""
    return [f[0]*X[0], f[0]*X[1]+f[1]*X[0], f[0]*X[2]+f[1]*X[1]+f[2]*X[0]]
def scal_tri(x,w):
    """p1-side triangle family (m = mu = 1): B0u, B0w, B1u, B1w, A0, C0 (Laurent), p1.q, u"""
    u,p=-mp.mpf(x),mp.mpf(w)
    B0=lambda p2: L(0,1,2+(1-p2)/p2*mp.log(1-p2))
    A0=L(0,1,1)
    B0u,B0w=B0(u),B0(p)
    B1=lambda p2,b0: lsc(1/(2*p2), ladd(lsc(-1,A0), lsc(-(p2-1),b0)))
    C0=lsc(1/(p-u), L(0, mp.log((1-u)/(1-p)), Li2(p)-Li2(u)+mp.log(1-p)**2-mp.log(1-u)**2))
    return dict(B0u=B0u,B0w=B0w,B1u=B1(u,B0u),B1w=B1(p,B0w),A0=A0,C0=C0,pq=(u-p)/2,u=u)
def pv_tri(x,w):
    S=scal_tri(x,w); pq,u=S["pq"],S["u"]
    R1=ladd(S["B0u"],lsc(-1,S["B0w"])); R2=ladd(lsc(-1,S["B0w"]),lsc(1-u,S["C0"]))
    C2=lsc(1/(2*pq),R1); C1=lsc(1/pq,ladd(lsc(0.5,R2),lsc(-u,C2)))
    C22=lsc(1/(2*pq),ladd(S["B1u"],lsc(-1,S["B1w"])))
    C00=lmulD([mp.mpf(1)/2,mp.mpf(1)/2,mp.mpf(1)/2],lsc(-1,ladd(S["B1w"],lsc(u,C22))))
    C12=lsc(1/(2*pq),ladd(S["B1w"],S["B0w"],lsc(-2,C00)))
    C11=lsc(1/(2*pq),ladd(S["B1w"],S["B0w"],lsc(1-u,C1),lsc(-2*u,C12)))
    return dict(S,C1=C1,C2=C2,C00=C00,C11=C11,C12=C12,C22=C22)
def tri(x,w):
    """vertex-triangle share at the p1 end: T vertex (classes TT: other end T; YT: other end Y), Y vertex (YY, TY)"""
    P=pv_tri(x,w); u,pq,mw2=P["u"],P["pq"],mp.mpf(w)
    sumC=ladd(P["C12"],P["C1"],P["C2"],P["C0"])
    out={}
    for c,rS4 in (("TT",mp.mpf(1)/2),("YT",u/2)):
        N=ladd(lsc(-2,ladd(lsc(-2,P["C00"]),lsc(mw2,sumC))),lsc(4*rS4,ladd(P["C1"],P["C2"],P["C0"])))
        out[c]=CF_*N[2]
    # Y: 4[B0w + 2 eps C00 + (C1+C2+C0) pq + C2 u] - 2 C2 rho(Y2)
    l4=ladd(P["B0w"],[0,2*P["C00"][0],2*P["C00"][1]])
    for c,rY2 in (("YY",mp.mpf(1)),("TY",u)):
        N=ladd(lsc(4,ladd(l4,lsc(pq,ladd(P["C1"],P["C2"],P["C0"])),lsc(u,P["C2"]))),lsc(-2*rY2,P["C2"]))
        out[c]=CF_*N[2]
    return out

def delta(x,w):
    """W_L remainder eps_L - k/M_W = -(2 M_W/s) k_other (+ O(M_W^2/s)) at the p1 end, one loop, per LL/S Born"""
    P=pv_tri(x,w); w=mp.mpf(w); x=mp.mpf(x)
    e0=lambda X: X[2]
    beik=-4*CF_*w*(1+x)*e0(P["C0"])
    bv1=-4*CF_*w*(1+x)*e0(P["C1"])
    tri=4*CF_*w*(x*e0(ladd(P["C12"],P["C1"],P["C2"],P["C0"]))+e0(ladd(P["C1"],P["C0"])))
    return dict(b_eik=beik,b_v1=bv1,tri_a=tri)

def box_rest(x, w):
    """rev 17c: the box's non-eikonal remainder per class Born, derived, term by term (t0 = p1 - k2; D0..D3 the gluon,
    b(p1), top, b(p2) propagators; a = q - p2, b = q + p1, t = q + t0; C_i = the (0,1,2) triangle's PV coefficients on
    (p1, t0), the (0,2,3) one equal by p1 <-> -p2; only the t0/ component survives between vbar(p2) .. u(p1)).
    Rest = gamma^mu a/ V/ b/ gamma_mu - 4 (a.b) V/ = -2 (b.V) a/ - 2 (V.a) b/ - 2 (a.b) V/ + eps(b, V, a), and an
    eps(b, V, a) term with coefficient c of eps(p1, k2, p2) projects to -s c (Gram(p1, k2, p2) / Born trace = s/4, exact).
    YY (V = t): 2 b.t = D1 + D2 + m^2 - M_W^2, 2 t.a = D2 + D3 + m^2 - M_W^2, 2 a.b = D1 + D3 - s. The triangles give
      -2 (2 C2 + C0); s t/ on the box gives s (D0 + D2); eps gives -s (D0 + D1 + D2 + D3); the (0,1,3) pieces have no t0
      part; the (m^2 - M_W^2) box pieces are O(1/s). The 3x3 Gram at leading power: s D1 = s D3 = -C0, so the box adds
      2 C0, and rest = C_F (u - 1) (-4 C2) = 4 C_F (1 + x) C2.
    delta (V2 = delta2 -> -(2 M_W/s) k1, the other end k1/ M_W): the inner string is -(2/s) k1/ t/ k1/ = -(2/s)(2 (k1.t) k1/
      - M_W^2 t/); the t/ part is O(1/s) x the YY rest; 2 k1.t = D2 - D3 + m^2 + M_W^2, and only the D3 cancellation
      (the (0,1,2) triangle) survives: (2/s) [-2 (b.k1) a/ -> -s (C2 + C12); -2 (k1.a) b/ -> -s C12; -2 (a.b) k1/ ->
      s (C0 + C1); eps -> -s (C0 + C1 + C2)] = -4 (C2 + C12); per the LL Born (= minus the Goldstone Born) that is
      -4 C_F w (1 + x)(C2 + C12) at each end.  Each term is checked on top_pv's tensor engine (selftest 7)."""
    P = pv_tri(x, w); e = lambda k: P[k][2]; u, w = -mp.mpf(x), mp.mpf(w)
    yy = -2 * (2 * e("C2") + e("C0")) + 2 * e("C0")
    dl = 2 * (-(e("C2") + e("C12")) - e("C12") + (e("C0") + e("C1")) - (e("C0") + e("C1") + e("C2")))
    return {"YY": CF_ * (u - 1) * yy, "dk": -CF_ * w * (u - 1) * dl}

def classes_lp(x,w):
    """LP (A, B) per W-helicity class at mu^2 = m^2, m = 1, c0 = A + B ln(s/m^2); TT, LL, S (= TL + LT)"""
    x,w=mp.mpf(x),mp.mpf(w)
    be,bv,tr,se,d,rb=beik(x,w),bv_(x,w),tri(x,w),sect(x),delta(x,w),box_rest(x,w)
    TT=be["TT"][0]+2*bv["TT"]+2*tr["TT"]+se["se_v"]+se["ct_v"]-3*CF_
    YY=be["YY"][0]+2*bv["YY"]+rb["YY"]+2*tr["YY"]+se["se_v"]+se["ct_v"]
    dk=d["b_eik"]+d["b_v1"]+d["tri_a"]+rb["dk"]
    dT=d["b_eik"]+d["b_v1"]+d["tri_a"]
    LL=YY-15*CF_+2*dk
    S=be["TY"][0]+2*bv["TY"]+tr["TY"]+tr["YT"]+se["se_s"]+se["ct_s"]-9*CF_+dT
    return {"TT":(TT,be["TT"][1]),"LL":(LL,be["YY"][1]),"S":(S,be["TY"][1])}

def lp_total(u, mt):
    """(A, B): c0 = A + B ln(s/GeV^2) at mu^2 = 1 GeV^2, zero width, Born-weighted over the classes; |u| in GeV^2"""
    m2 = mp.mpf(mt) ** 2
    c = classes_lp(mp.mpf(u) / m2, mp.mpf(MW2) / m2)
    f, lm = weights(float(u), float(m2)), mp.log(m2)
    A = sum(fi * (c[k][0] - c[k][1] * lm + 3 * CF_ * lm + CF_ * lm ** 2) for fi, k in zip(f, ("TT", "LL", "S")))
    B = sum(fi * (c[k][1] - 2 * CF_ * lm) for fi, k in zip(f, ("TT", "LL", "S")))
    return float(A), float(B)


def DA_lp(u, m1, m2):
    return lp_total(u, m2)[0] - lp_total(u, m1)[0]


def width_TT(x, w, g):
    """the TT class's width term at mu^2 = m^2 (MadGraph's Breit-Wigner in the tree propagator only, g = Gamma/m): the
    box (no tree propagator) gains (1 + i gam), the self-energy and counterterm 1/(1 + i gam), gam = -g/(1 + x);
    Im box = -2 pi C_F ln(1+x)(1-x)/x.  Returns dA"""
    x = mp.mpf(x); gam = -mp.mpf(g) / (1 + x)
    s = sect(x)
    return float(gam * 2 * mp.pi * CF_ * mp.log(1 + x) * (1 - x) / x - gam ** 2 / (1 + gam ** 2) * (s["se_v"] + s["ct_v"]))


# ---------------------------------------------------------------- rev 17b: the width term of every class
# Graphs grouped by their number n of tree top propagators (box + s-channel vertex: n = 0; the two vertex triangles: 1;
# self-energy + mass counterterm: 2), b_n their zero-width shares per class Born, as Laurent series [eps^-2, eps^-1,
# eps^0], each entry (A, B) with A at ln(s/m^2) = 0, B per ln(s/m^2), mu = m = 1. With the tree Breit-Wigner,
# 1/(u - m^2) -> z/(u - m^2), z = 1/(1 + i gam), gam = -(Gamma/m)/(1 + x), the Born per class goes as z (TT) and as
# (1 + x) - x z = (1 - i g) z (LL, S: the s channel carries 1 + x, the top exchange -x), g = Gamma/m. So
#   c_k(Gamma) = Re[(b0 (1 + i gam) + b1 + b2 / (1 + i gam)) F] (+ r2 at eps^0),  F = 1 (TT), (1 + i g)/(1 + g^2) (LL, S),
#   r2 = -3 C_F (TT), C_F (R_s - 3) with R_s = (1 + x)(1 - g gam)/(1 + g^2) (LL, S),
# and the class Born weights become f_TT, f_L (1 + g^2) (a common 1/(1 + gam^2) drops).
#  - b2 = (se_v + ct_v) (TT), -x (se_v + ct_v) (LL, S): self-energy and on-shell counterterm, closed (sect_L).
#  - b1: the vertex triangles (tri_L). The W_L vertex inside the loop is eps_L = k/M_W + delta; its k/ part by the Ward
#    identity k2/ = b/ - t/ (b, t the loop bottom and top): (t/ + m) k2/ P_L b/ = (t/ + m) P_R D_b - D_t P_L b/ - m (t/ + m) P_L b/,
#    i.e. the Goldstone (Yukawa) triangle (tri 'TY' in the W-Born normalisation) + the top two-point piece
#    C_F (-2 x (B0 + B1) - 4 B0) (its Dirac projections on the LL / S Born are t/ P_L -> x, P_L -> -1/m) + the
#    4-dim-numerator rational, derived in rev 17c: in the 4-dim numerator b_4^2 = D_b - q~^2 and t_4^2 = D_t + m^2 - q~^2,
#    so the split leaves q~^2 (k2/ - m) P_R; gamma^mu .. gamma_mu makes it q~^2 (-2 k2/ - 4 m) P_L, and
#    int q~^2 / (D0 D1 D2) = -1/2 (top_pv's selftest 4), so the rational is (k2/ + 2 m) P_L exactly (any kinematics,
#    any mu; selftest 7); k2/ = p1/ - t0/ next to u(p1), so it projects to C_F (-x - 2).
#  - b0: c2 = -2 C_F all in b0; Re c1 = -3 C_F + 2 C_F ln(s/m^2) at zero width (universal), so Re b0[-1] = that - b1 - b2;
#    Im b0 = -2 pi C_F at eps^-1 and -pi B_class at eps^0 (each from ln(-s) = ln s - i pi in the box and the s-channel
#    vertex); Re b0[0] = the zero-width class value (classes_lp) - r2(0) - b1 - b2.
def _B0B1(x):
    u = -mp.mpf(x)
    B0 = L(0, 1, 2 + (1 - u) / u * mp.log(1 - u))
    return B0, lsc(1 / (2 * u), ladd(lsc(-1, L(0, 1, 1)), lsc(-(u - 1), B0)))


def tri_L(x, w):
    """vertex-triangle shares at the p1 end, Laurent: T vertex in the loop (TT: other end T; YT: other end Y), Y vertex
    (YY, TY), kW (W_L vertex, its k/ part), cS (S class, T vertex in the loop, the outer L vertex's contact term), dl
    (delta = eps_L - k/M_W in the loop)"""
    P = pv_tri(x, w); u, pq, mw2, x = P["u"], P["pq"], mp.mpf(w), mp.mpf(x)
    sumC = ladd(P["C12"], P["C1"], P["C2"], P["C0"]); out = {}
    for c, rS4 in (("TT", mp.mpf(1) / 2), ("YT", u / 2)):
        out[c] = lsc(CF_, ladd(lsc(-2, ladd(lsc(-2, P["C00"]), lsc(mw2, sumC))), lsc(4 * rS4, ladd(P["C1"], P["C2"], P["C0"]))))
    l4 = ladd(P["B0w"], [0, 2 * P["C00"][0], 2 * P["C00"][1]])
    for c, rY2 in (("YY", mp.mpf(1)), ("TY", u)):
        out[c] = lsc(CF_, ladd(lsc(4, ladd(l4, lsc(pq, ladd(P["C1"], P["C2"], P["C0"])), lsc(u, P["C2"]))), lsc(-2 * rY2, P["C2"])))
    B0, B1 = _B0B1(x)
    out["kW"] = ladd(out["TY"], lsc(CF_, ladd(lsc(-2 * x, ladd(B0, B1)), lsc(-4, B0))), L(0, 0, CF_ * (-x - 2)))   # (k2/ + 2 m) P_L
    out["cS"] = lsc(CF_ * (u - 1), ladd(lsc(4, P["C00"]), lsc(-2 * mw2, sumC)))
    out["dl"] = lsc(4 * CF_ * mw2, ladd(lsc(-u, sumC), P["C1"], P["C0"]))
    return out


def sect_L(x):
    """top self-energy (Dirac q/ projection, se_v) and on-shell mass counterterm (ct_v), Laurent, per TT Born"""
    u = -mp.mpf(x)
    B0, B1 = _B0B1(x)
    a, b = lsc(-2, ladd(B0, B1)), lsc(4, B0)
    return dict(se_v=lsc(CF_ / (u - 1), ladd(lsc(u + 1, a), lsc(2, b))), ct_v=lsc(-2 * CF_ / (u - 1), L(0, 3, 5)))


def groups_lp(x, w):
    """{class: [b0, b1, b2]}, each a Laurent list of (A, B), zero width, mu = m = 1 (see the block above)"""
    x, w = mp.mpf(x), mp.mpf(w)
    t, s, c0 = tri_L(x, w), sect_L(x), classes_lp(x, w)
    se = ladd(s["se_v"], s["ct_v"])
    b1 = {"TT": lsc(2, t["TT"]), "LL": lsc(2, ladd(t["kW"], t["dl"])), "S": ladd(t["kW"], t["YT"], t["cS"], t["dl"])}
    b2 = {"TT": se, "LL": lsc(-x, se), "S": lsc(-x, se)}
    out = {}
    for c in ("TT", "LL", "S"):
        r20 = -3 * CF_ if c == "TT" else CF_ * (x - 2)
        A, B = c0[c]
        b0 = [(-2 * CF_, 0), (-3 * CF_ - b1[c][1] - b2[c][1] - 2j * mp.pi * CF_, 2 * CF_),
              (A - r20 - b1[c][2] - b2[c][2] - 1j * mp.pi * B, B)]
        out[c] = [b0, [(v, 0) for v in b1[c]], [(v, 0) for v in b2[c]]]
    return out


def classes_width(x, w, g):
    """{class: [(A, B) at eps^-2, eps^-1, eps^0]} at width g = Gamma/m, mu = m = 1, HV (r2 in eps^0)"""
    x, g = mp.mpf(x), mp.mpf(g)
    gam = -g / (1 + x)
    out = {}
    for c, (b0, b1, b2) in groups_lp(x, w).items():
        F = 1 if c == "TT" else (1 + 1j * g) / (1 + g * g)
        r2 = -3 * CF_ if c == "TT" else CF_ * ((1 + x) * (1 - g * gam) / (1 + g * g) - 3)
        out[c] = [tuple(float(mp.re((b0[k][p] * (1 + 1j * gam) + b1[k][p] + b2[k][p] / (1 + 1j * gam)) * F))
                        + (float(r2) if (k, p) == (2, 0) else 0) for p in (0, 1)) for k in range(3)]
    return out


def lp_total_width(u, mt, G):
    """(A, B): c0 = A + B ln(s/GeV^2) at mu^2 = 1 GeV^2, HV, tree top width G, Born-weighted over the classes. The
    mu^2 = m^2 -> 1 shift uses the width's own poles: c0(mu) = c0 + c1 l + c2 l^2/2, l = -ln m^2"""
    m2 = float(mt) ** 2
    g = float(G) / float(mt)
    c = classes_width_mu1(u, mt, G)
    f = weights(float(u), m2) * np.array([1.0, 1 + g * g, 1 + g * g])
    f /= f.sum()
    return tuple(sum(fi * c[k][p] for fi, k in zip(f, ("TT", "LL", "S"))) for p in (0, 1))


def classes_width_mu1(u, mt, G):
    """{class: (A, B)} per class Born, c = A + B ln(s/GeV^2) at mu^2 = 1 GeV^2, HV, tree top width G; |u| in GeV^2"""
    m2 = float(mt) ** 2
    lm = math.log(m2)
    out = {}
    for k, ((c2, _), (c1A, c1B), (c0A, c0B)) in classes_width(u / m2, MW2 / m2, float(G) / float(mt)).items():
        out[k] = (c0A - c0B * lm - c1A * lm + c1B * lm * lm + c2 * lm * lm / 2, c0B - c1B * lm)
    return out


def lp_check(m1=172.5, m2=300.0):
    """closed form against top_pv: per class at zero width (four masses); DA, DB on top_pv_forward.json's rows at zero
    width (read_AB) and at the build widths (the file); the TT width term at m_t 300"""
    lines = ["per class A at mu^2 = m^2, zero width, closed form - top_pv (|u|/m^2 : TT LL S):"]
    for mt in (120.0, 172.5, 300.0, 500.0):
        xs = (1e-3, 0.05, 1.0, 6.0, 60.0)
        z = read_AB([x * mt * mt for x in xs], (mt,), 0.0)
        cells = []
        for x in xs:
            c = classes_lp(x, MW2 / mt ** 2)
            # top_pv's A is at mu^2 = 1 GeV^2 (read_AB); shift the closed form's mu^2 = m^2 value
            lm = math.log(mt * mt)
            r = [z[(k, mt, x * mt * mt)][0] - float(c[k][0] - c[k][1] * lm + 3 * CF * lm + CF * lm ** 2) for k in ("TT", "LL", "S")]
            cells.append(f"{x:g}:" + ",".join(f"{v:+.0e}" for v in r))
        lines.append(f"  m_t {mt:g}: " + " ".join(cells))
    fw = json.load(open(os.path.join(DATA, "top_pv_forward.json")))
    us = [r["u"] for r in fw]
    z = read_AB(us, (m1, m2), 0.0)
    lines.append(f"DA, DB (m_t {m1:g} -> {m2:g}, mu^2 = 1), |u|/m1^2 : closed form zero width | top_pv zero width (residual) | "
                 "top_pv build widths (top_pv_forward.json; minus zero width = the width term) | closed form at the build "
                 f"widths {width(m1):g} / {width(m2):g} GeV (rev 17b; residual top_pv - closed)")
    for u, r in zip(us, fw):
        (a1, b1), (a2, b2) = lp_total(u, m1), lp_total(u, m2)
        da, db = a2 - a1, b2 - b1
        (w1, v1), (w2, v2) = lp_total_width(u, m1, width(m1)), lp_total_width(u, m2, width(m2))
        za = z[("all", m2, u)][0] - z[("all", m1, u)][0]
        zb = z[("all", m2, u)][1] - z[("all", m1, u)][1]
        lines.append(f"  {u / m1 ** 2:9.3e}: DA {da:+.5f} DB {db:+.5f} | {za - da:+.1e} {zb - db:+.1e} | "
                     f"DA {r['DA']:+.4f} ({r['DA'] - da:+.4f}) DB {r['DB']:+.4f} ({r['DB'] - db:+.4f}) | "
                     f"DA {w2 - w1:+.5f} ({r['DA'] - w2 + w1:+.1e}) DB {v2 - v1:+.5f} ({r['DB'] - v2 + v1:+.1e})")
    return "\n".join(lines)

# ---------------------------------------------------------------- top_pv per W-helicity class
def width(mt):
    return _tp().width(mt)


def _tp():
    sys.path.insert(0, HERE)
    import top_pv
    return top_pv


def classes(mt, rs, v, width=None, mu2=1.0):
    """{class: (|M0|^2, 2 Re(M1 M0*) eps^0 in HV, in c0 units x |M0|^2)} from top_pv's amplitudes; the HV rational term
    C_F (-2 R_s - 3 R_t) = C_F (R_s - 3) is taken per class"""
    T = _tp()
    import mpmath as mp
    pt = T.Point(rs, v, mt, width_tree=T.width(mt) if width is None else width, mu2=mu2)
    p1s, p2s = T.slash(pt.p1), T.slash(pt.p2)
    per = {}
    for i, e1 in enumerate(T.polvecs(pt.k1)):
        for j, e2 in enumerate(T.polvecs(pt.k2)):
            M0, M1, pc = pt.amplitudes(e1, e2, parts=True)
            B = T.bar(M0)
            tr = lambda X: np.trace(X.dot(p1s).dot(B).dot(p2s))
            den = mp.re(tr(M0))
            per[(i, j)] = (float(den), float(mp.re(2 * tr(M1[2])) * 8 * mp.pi ** 2 + T.CF * (mp.re(tr(pc["Xs"])) - 3 * den)))
    out = {c: tuple(sum(per[k][n] for k in ks) for n in (0, 1)) for c, ks in CLS.items()}
    out["all"] = tuple(sum(x[n] for x in per.values()) for n in (0, 1))
    return out


def _cj(a):
    return classes(*a)


def read_AB(us, mts, width, sq=(1e8, 1e9), workers=None):
    """{(class, m_t, |u|): (A, B)}: c_class = A + B ln(s/GeV^2) at mu^2 = 1 from two energies"""
    tasks = [(mt, rs, u / rs ** 2, width) for u in us for mt in mts for rs in sq]
    _tp().width(mts[0])
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        res = dict(zip(tasks, ex.map(_cj, tasks, chunksize=1)))
    L = [math.log(rs ** 2) for rs in sq]
    out = {}
    for u in us:
        for mt in mts:
            for c in ("TT", "LL", "S", "all"):
                y = [res[(mt, rs, u / rs ** 2, width)][c][1] / res[(mt, rs, u / rs ** 2, width)][c][0] for rs in sq]
                b = (y[1] - y[0]) / (L[1] - L[0])
                out[(c, mt, u)] = (y[0] - b * L[0], b)
    return out


def check(m1=172.5, m2=300.0):
    """the closed form against top_pv: per class at zero width; the total at the build widths (top_pv_forward.json, mu^2 =
    1); the light-regime DA; the zero-width c_loc at 1000 TeV against c_inf"""
    lines = []
    fw = json.load(open(os.path.join(DATA, "top_pv_forward.json")))
    xs = [r["u"] / m1 ** 2 for r in fw]
    us = [r["u"] for r in fw]
    z = read_AB(us, (m1, m2), 0.0)
    lines.append(f"DB(u), m_t {m1:g} -> {m2:g}, |u|/m1^2 : closed form | top_pv zero width: TT LL S all (residual all) | "
                 "build width (top_pv_forward.json, mu^2 = 1): DB (residual)")
    worst0 = 0.0
    for x, u, r in zip(xs, us, fw):
        p = DB(u, m1, m2)
        f = lambda c: z[(c, m2, u)][1] - z[(c, m1, u)][1]
        pv = {c: -2 * CF * ((omega_v if c in ("TT", "LL") else omega_s)(u, m2 ** 2)
                            - (omega_v if c in ("TT", "LL") else omega_s)(u, m1 ** 2)) for c in ("TT", "LL", "S")}
        worst0 = max(worst0, abs(f("all") - p), *(abs(f(c) - pv[c]) for c in pv))
        lines.append(f"  {x:9.3e}: {p:+.5f} | {f('TT'):+.5f} {f('LL'):+.5f} {f('S'):+.5f} {f('all'):+.5f} "
                     f"({f('all') - p:+.1e}) | {r['DB']:+.5f} ({r['DB'] - p:+.4f})")
    lines.append(f"  max |closed form - top_pv zero width| over classes and rows: {worst0:.1e}")
    # light regime: DA against its asymptote (zero width)
    ul = [x * m1 ** 2 for x in (1e2, 1e3, 1e4, 1e5)]
    zl = read_AB(ul, (m1, m2), 0.0, sq=(1e9, 3e9))
    lines.append("light regime, zero width, |u|/m1^2 : DA top_pv / D[f_LL(-6 C_F ln(|u|/m^2) + 2 C_F)] ; "
                 "A_LL - A_TT + 6 C_F ln(|u|/m1^2) at m1 (-> kappa)")
    for u in ul:
        da = zl[("all", m2, u)][0] - zl[("all", m1, u)][0]
        kap = zl[("LL", m1, u)][0] - zl[("TT", m1, u)][0] + 6 * CF * math.log(u / m1 ** 2)
        lines.append(f"  {u / m1 ** 2:7.0e}: {da:+.4f} / {DA_light(u, m1, m2):+.4f} ; kappa {kap:.4f}")
    # c_loc at 1000 TeV, zero width, top_pv's (mu^2 = s) c0 on the stored points
    T = _tp()
    sys.path.insert(0, HERE)
    import top_dmt as D
    P = json.load(open(os.path.join(DATA, "top_pv.json")))
    v = np.array(P["172.5:1000000"]["v"])
    vv = v[(v <= 5e-3) & (v >= 5e-5)]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        r = list(ex.map(_comp, [(mt, 1e6, float(x), 0.0) for mt in (m1, m2) for x in vv]))
    dc = np.array(r[len(vv):]) - np.array(r[:len(vv)])
    vm, um, c = D.local_slopes(vv, dc, 1e12, m1, m2)
    lines.append(f"c_loc at 1000 TeV, zero width, v : c (c_inf = 6 C_F D[r^2/(4+r^2)]/ln(m2^2/m1^2) = {c_inf(m1, m2):.4f}):")
    lines.append("  " + " ".join(f"{a:.1e}:{b:+.3f}" for a, b in zip(vm, c)))
    return "\n".join(lines)


def _comp(a):
    return _tp().compute(*a)[0]


# ---------------------------------------------------------------- rev 16: top_pv's prediction on the scan's points
SCAN_MT, SCAN_SQ = (100.0, 172.5, 500.0), (1e6, 3e6)


def scan_points():
    for d in (ROOT, os.path.join(ROOT, "tools")):
        sys.path.insert(0, d)
    from analysis.loop_r.forward_synth import events
    from analysis.loop_r.top_heldout import V, MW
    return {rs: events(rs, "u", MW, MW, V) for rs in SCAN_SQ}


def scanpred(out=os.path.join(DATA, "top_scan_pred.json")):
    """top_pv's c0 (HV, mu^2 = s, build widths) on top_heldout.collect --mt 100,500 --sqrts 1e6,3e6's momenta, laid
    out as top_heldout.json (c0, Urun.dl) so dks/top_chk.py and dks/top_dmt.py read it unchanged"""
    pts = scan_points()   # puts the repo root and tools/ on the path
    from loop_factor import loop_factor
    from analysis.loop_r.forward_synth import US_STEP26
    from analysis.loop_r.top_heldout import name, OLD_NLO
    T = _tp()
    [T.width(mt) for mt in SCAN_MT]
    tasks = [(mt, rs, float(x)) for mt in SCAN_MT for rs in SCAN_SQ for x in pts[rs][1]]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = dict(zip(tasks, ex.map(_comp, tasks, chunksize=1)))
    rec = {}
    for mt in SCAN_MT:
        key = OLD_NLO + ":u" if mt == 172.5 else name(mt) + "_nlo:u"
        e = rec[key] = {"m_t": mt, "width": T.width(mt), "source": "dks/top_pv.compute"}
        for rs in SCAN_SQ:
            p, v = pts[rs]
            r = {"v": v.tolist(), "c0": [res[(mt, rs, float(x))] for x in v]}
            for tag, kw in US_STEP26[:1]:
                parts = {}
                loop_factor(p, np.broadcast_to(np.asarray([5, -5, 24, -24]), (len(p), 4)), parts=parts, **kw)
                r[f"{tag}.dl"] = np.broadcast_to(np.asarray(parts["dl"], float), (len(p),)).tolist()
            e[str(int(rs))] = r
    json.dump(rec, open(out, "w"), indent=1)
    return rec


def scan_read(path=os.path.join(DATA, "top_scan_pred.json")):
    """per build and window: fwd_top's a (rev 14e's reader, dks/top_chk.main); per pair 100 -> 172.5, 172.5 -> 500:
    DB(u) from 1000 -> 3000 TeV (top_dmt.s_slope) beside the zero-width closed form, and c_loc's plateau"""
    import contextlib
    for p in (HERE, ROOT, os.path.join(ROOT, "tools")):
        sys.path.insert(0, p)
    import top_dmt as D
    from analysis.loop_r.dks.top_chk import main as chk
    d = json.load(open(path))
    lines = []
    keys = {e["m_t"]: k for k, e in d.items()}
    for mt in SCAN_MT:
        with contextlib.redirect_stdout(io.StringIO()):
            o = chk(path, keys[mt], mt)
        cells = [f"{rs[:-3]}TeV k{k} {w['regime'][:5]} a{w['fwd_top'][0]:+.3f}({w['fwd_top'][1]:.3f})"
                 for rs, ws in o.items() for k, w in ws.items() if w["regime"] != "wide"]
        lines.append(f"m_t {mt:g}: fwd_top a per window (top_pv): " + "; ".join(cells))
    for m1, m2 in ((100.0, 172.5), (172.5, 500.0)):
        A, B = d[keys[m1]], d[keys[m2]]
        r = D.s_slope(A, B, "1000000", "3000000")
        lines.append(f"pair {m1:g} -> {m2:g}: DB(u) 1000 -> 3000 TeV, |u|/m1^2 : top_pv / closed form (zero width, mu^2 = 1)")
        lines.append("  " + " ".join(f"{u / m1 ** 2:.1e}:{b:+.3f}/{DB(u, m1, m2):+.3f}" for u, b, *_ in r))
        for rs in ("1000000", "3000000"):
            v = np.array(A[rs]["v"])
            dc = np.array(B[rs]["c0"]) - np.array(A[rs]["c0"])
            vm, um, c = D.local_slopes(v, dc, float(rs) ** 2, m1, m2)
            p = D.plateau(vm, um, c, m2)
            sel = (vm <= 1.2e-2) & (um >= 3 * m2 ** 2)
            lines.append(f"  c_loc {rs[:-3]} TeV v:c " + " ".join(f"{a:.0e}:{x:+.3f}" for a, x in zip(vm[sel], c[sel]))
                         + f"; plateau (v <= 1e-3, |u| >= 1e3 m2^2) {'none' if p is None else '%.3f (%.3f..%.3f, %d)' % p}"
                         f"; c_inf {c_inf(m1, m2):.3f}")
    return "\n".join(lines)


def deep_pv():
    """rev 15d (ii): rev 14e's deep-window rule (fwd_top |a| <= max(3 d, 0.05), no verdict at 3 d >= 7/12) read by
    dks/top_chk.main on top_heldout.json as stored (MadLoop) and with c0 replaced by top_pv's c0 on the same points"""
    import contextlib
    import tempfile
    for d in (ROOT, os.path.join(ROOT, "tools")):
        sys.path.insert(0, d)
    from analysis.loop_r.dks.top_chk import main as chk
    from analysis.loop_r.top_heldout import NOV, FLOOR
    src = os.path.join(DATA, "top_heldout.json")
    H, P = json.load(open(src)), json.load(open(os.path.join(DATA, "top_pv.json")))
    keys = (("v4_bbx_wpwm_nlo:u", 172.5, "172.5"), ("v4_bbx_wpwm_mt300_nlo:u", 300.0, "300"))
    for key, _, tag in keys:
        for rs in (k for k in H[key] if k.isdigit()):
            p = P[f"{tag}:{rs}"]
            assert np.allclose(p["v"], H[key][rs]["v"], rtol=1e-12)
            H[key][rs]["c0"] = p["c0_pv"]
    lines = []
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(H, f)
    try:
        for nm, path in (("MadLoop", src), ("top_pv", f.name)):
            for key, mt, _ in keys:
                with contextlib.redirect_stdout(io.StringIO()):
                    o = chk(path, key, mt)
                for rs, ws in o.items():
                    for k, w in ws.items():
                        if w["regime"] == "deep":
                            a, d = w["fwd_top"][:2]
                            v = "no verdict" if 3 * d >= NOV else ("ok" if abs(a) <= max(3 * d, FLOOR) else "FAIL")
                            lines.append(f"{nm:7s} m_t {mt:5g} {int(rs) // 1000:4d} TeV k{k}: a {a:+.4f} d {d:.4f} {v}")
    finally:
        os.unlink(f.name)
    return "\n".join(lines)


# ---------------------------------------------------------------- checks
def selftest():
    from scipy.integrate import quad
    # 1. the two projections' eps-expansions: (m^2+|u|) int x^n [(1-x)(x|u|+m^2)]^(-1-eps) = -1/eps + omega + O(eps)
    #    (mu = 1 GeV), by Richardson at eps = 1e-5, 2e-5, at |u| << m^2, ~ m^2, >> m^2
    m2 = 172.5 ** 2
    for u in (1e-3 * m2, m2, 1e3 * m2):
        for n, om in ((1, omega_v), (0, omega_s)):
            def I(e):
                g = lambda x: (m2 + u) * x ** n * (x * u + m2) ** (-1 - e)
                return -g(1) / e + quad(lambda x: (g(x) - g(1)) * (1 - x) ** (-1 - e), 0, 1, limit=200)[0]
            fin = 2 * (I(1e-5) + 1e5) - (I(2e-5) + 5e4)
            assert abs(fin - om(u, m2)) < 1e-4 * max(1, abs(om(u, m2))), (u, n, fin, om(u, m2))
    # 2. the projection algebra: (q/ + m)(a + b q/) with q/^2 = -|u| has q/ part a + b m = (m^2 + |u|) I1 and scalar
    #    part a m - b |u| = m (m^2 + |u|) I0, for numbers I0, I1
    m, uu, I0, I1 = 1.7, 0.9, 0.31, 0.47
    a, b = m * m * I0 + uu * I1, m * (I1 - I0)
    assert abs(a + b * m - (m * m + uu) * I1) < 1e-12 and abs(a * m - b * uu - m * (m * m + uu) * I0) < 1e-12
    # 3. the Born weights against top_pv's tree (sqrt s 1e9 GeV, two |u|, two masses)
    T = _tp()
    import mpmath as mp
    for mt in (172.5, 500.0):
        for x in (1e-2, 30.0):
            pt = T.Point(1e9, x * mt ** 2 / 1e18, mt)
            p1s, p2s = T.slash(pt.p1), T.slash(pt.p2)
            W = {}
            for i, e1 in enumerate(T.polvecs(pt.k1)):
                for j, e2 in enumerate(T.polvecs(pt.k2)):
                    M0 = pt.tree(e1, e2)[0]
                    W[(i, j)] = float(mp.re(np.trace(M0.dot(p1s).dot(T.bar(M0)).dot(p2s))))
            tot = sum(W.values())
            got = np.array([sum(W[k] for k in CLS[c]) / tot for c in ("TT", "LL", "S")])
            assert np.allclose(got, weights(x * mt ** 2, mt ** 2), rtol=1e-6), (mt, x, got)
    # 4. limits: deep DB -> -2 C_F ln(m2^2/m1^2); DB -> 0 and DA_light's L-slope -> c_inf at |u| >> m^2
    assert abs(DB(1e-6, 172.5, 300.0) + 2 * CF * math.log(300 ** 2 / 172.5 ** 2)) < 1e-5
    assert abs(DB(1e14, 172.5, 300.0)) < 1e-6
    ua, ub = 1e14, 1e15
    sl = -(DA_light(ub, 172.5, 300.0) - DA_light(ua, 172.5, 300.0)) / math.log(ub / ua) / math.log(300 ** 2 / 172.5 ** 2)
    assert abs(sl - c_inf(172.5, 300.0)) < 1e-6, sl
    # 5. rev 17: the closed form against top_pv per class (zero width, one point); kappa -> 2 C_F; the TT width term
    mt, x = 300.0, 3.0
    z = read_AB([x * mt * mt], (mt,), 0.0, workers=2)
    c, lm = classes_lp(x, MW2 / mt ** 2), math.log(mt * mt)
    for k in ("TT", "LL", "S"):
        a = float(c[k][0] - c[k][1] * lm + 3 * CF * lm + CF * lm ** 2)
        assert abs(z[(k, mt, x * mt * mt)][0] - a) < 1e-5 and abs(z[(k, mt, x * mt * mt)][1] - float(c[k][1]) + 2 * CF * lm) < 1e-6, k
    c = classes_lp(1e12, 0.2)
    assert abs(c["LL"][0] - c["TT"][0] + 6 * CF * math.log(1e12) - 2 * CF) < 1e-8
    g, u = width(mt) / mt, x * mt * mt
    def A_TT(wd):   # TT's A at mu^2 = m^2 from two energies
        y = [(lambda r: r["TT"][1] / r["TT"][0])(classes(mt, rs, u / rs ** 2, wd, mt * mt)) for rs in (1e8, 1e9)]
        lg = [math.log(rs ** 2) for rs in (1e8, 1e9)]
        return y[0] - (y[1] - y[0]) / (lg[1] - lg[0]) * lg[0]
    assert abs(A_TT(width(mt)) - A_TT(0.0) - width_TT(x, MW2 / mt ** 2, g)) < 1e-6
    # 6. rev 17b: every class at a large width (G = 0.2 m, where a wrong b1 of 0.1 shows at 1e-3), mu^2 = 1, against
    #    top_pv; the W_L loop vertex's k/ part (Ward split) is what the wide check needs right
    G = 0.2 * mt
    z, cw = read_AB([u], (mt,), G, workers=2), classes_width_mu1(u, mt, G)
    for k in ("TT", "LL", "S"):
        assert abs(z[(k, mt, u)][0] - cw[k][0]) < 1e-5 and abs(z[(k, mt, u)][1] - cw[k][1]) < 1e-6, (k, z[(k, mt, u)], cw[k])
    assert all(abs(a - b) < 1e-12 for a, b in zip(lp_total_width(u, mt, 0.0), lp_total(u, mt)))
    # 7. rev 17c: the derived pieces on top_pv's tensor engine (mu = m, sqrt s 1e8, x = 3, m_t 300)
    _check_17c(T, mt, x)
    print("selftest ok")


def _check_17c(T, mt, x, rs=1e8):
    """box_rest (YY, delta) against the box minus its eikonal part, and s (D1 + D3) = -2 C0, on top_pv's tensors; the
    kW rational: the W_L-vertex triangle minus its Ward pieces = (k2/ + 2 m) P_L as a matrix, at a non-forward point"""
    import mpmath as mp
    pt = T.Point(rs, x * mt ** 2 / rs ** 2, mt, mu2=mt ** 2)
    r, m, L, M = pt.r, pt.mt, pt.loops, T.MW
    q1, q2, q3 = ("q", T.slash(r[1])), ("q", T.slash(r[2]) + m * T.ONE), ("q", T.slash(r[3]))
    X0 = T.slash(r[2]).dot(T.PL)                     # the Goldstone Born's Dirac structure
    B, p1s, p2s = T.bar(X0), T.slash(pt.p1), T.slash(pt.p2)
    proj = lambda I: mp.re(np.trace(I[2].dot(p1s).dot(B).dot(p2s)) / np.trace(X0.dot(p1s).dot(B).dot(p2s)))
    g = np.diag([mp.mpf(v) for v in T.METRIC]).astype(object)
    Tb = L((0, 1, 2, 3), 3)
    def rest(V1, V2):                                # box - 4 (a.b) x inner string
        tp = T.string([V1, q2, V2])
        s13 = np.array([(r[1][i] + r[3][i]) * T.METRIC[i] for i in range(4)], dtype=object)
        ab = [np.tensordot(Tb[j + 2], g, axes=([1, 2], [0, 1])) + np.tensordot(Tb[j + 1], s13, axes=([1], [0]))
              + T.dot(r[1], r[3]) * Tb[j] for j in (0, 1)]
        eik = 4 * (np.multiply.outer(ab[0], tp[0]) + np.tensordot(ab[1], tp[1], axes=([1], [0])))
        return T.integrate(T.gluon_sandwich([q3, V1, q2, V2, q1]), Tb) - eik
    m2, wq = mp.mpf(mt) ** 2, MW2 / mt ** 2
    rb = box_rest(x, wq)
    yy = T.CF * (pt.u - m2) * proj(rest(T.PR, T.PL))
    d2 = [a - b / M for a, b in zip(T.polvecs(pt.k2)[2], pt.k2)]
    dk = -T.CF * (pt.u - m2) * M / m2 * proj(rest(T.slash(pt.k1).dot(T.PL), T.slash(d2).dot(T.PL)))   # per LL Born
    assert abs(yy - rb["YY"]) < 1e-7 and abs(dk - rb["dk"]) < 1e-7, (yy, rb["YY"], dk, rb["dk"])
    G = mp.matrix([[T.dot(a, b) for b in r[1:]] for a in r[1:]])
    D = mp.lu_solve(G, mp.matrix([T.dot(a, list(Tb[1][2])) for a in r[1:]]))
    assert abs(pt.s * (D[0] + D[2]) * m2 + 2 * pv_tri(x, wq)["C0"][2]) < 1e-7
    pt = T.Point(1e4, 0.3 * mt ** 2 / 1e8, mt, mu2=1.7 * mt ** 2)
    r, m, L = pt.r, pt.mt, pt.loops
    q1, q2 = ("q", T.slash(r[1])), ("q", T.slash(r[2]) + m * T.ONE)
    K2 = T.slash(pt.k2).dot(T.PL)
    rem = (T.integrate(T.gluon_sandwich([q2, K2, q1]), L((0, 1, 2), 2))
           - T.integrate(T.gluon_sandwich([q2, -m * T.PL, q1]), L((0, 1, 2), 2))
           - T.integrate(T.gluon_sandwich([q2, T.PR]), L((0, 2), 1)))
    assert max(abs(v) for v in np.concatenate([rem[0].ravel(), rem[1].ravel(), (rem[2] - K2 - 2 * m * T.PL).ravel()])) < 1e-25


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "check":
        txt = check()
        open(os.path.join(DATA, "top_regge_check.txt"), "w").write(txt + "\n")
        print(txt)
    elif cmd == "scanpred":
        scanpred()
        txt = scan_read()
        open(os.path.join(DATA, "top_scan_pred_read.txt"), "w").write(txt + "\n")
        print(txt)
    elif cmd == "lp":
        txt = lp_check()
        open(os.path.join(DATA, "top_regge_lp.txt"), "w").write(txt + "\n")
        print(txt)
    elif cmd == "scanread":
        print(scan_read())
    elif cmd == "deep":
        txt = deep_pv()
        open(os.path.join(DATA, "top_regge_deep.txt"), "w").write(txt + "\n")
        print(txt)

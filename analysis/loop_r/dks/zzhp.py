"""loop_r step 27 design rev 5, FIX 1: q q~ -> V V' (Z Z, W Z masses) V/B from Dixon-Kunszt-Signer hep-ph/9803250's own
formulas (dkshp.py, 60 digits; eqs. 2.8, 2.14-2.20, 3.15), averaged over decay angles and parity at sqrt s = 100 TeV, per
|t|: X = the forward-relevant sum over 2 C_F, and the rev-5 form g = (L^2 - sum l_i^2)/2 - 3/2 (L - sum l_i),
l_i = ln(1 + M_i^2/|t|); X - g bounded is the claim. Run from this folder:
    python zzhp.py 91.19 91.19 1e4,1e2,1,0.03 > zz_9191.txt
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dkshp as D
from dkshp import *
P2 = {1:1, 2:2, 3:6, 4:5, 5:4, 6:3}
def X_s(rs, t, M1, M2, N=250, sym=True):
    num, den = {}, 0
    for _ in range(N):
        K = event_VV_hp(rs, t, M1, M2)
        A0 = 0; Fs = {}
        for perm in ((None, P2) if sym else (None,)):
            pm = perm or {i: i for i in range(1, 7)}
            q = Sp(K, perm=pm); qf = Sp(K, swap=True, perm={k: pm[FLIP1[k]] for k in pm})
            A0 += treea(q)
            for k, v in Fa(q, qf).items(): Fs[k] = Fs.get(k, 0) + v
        w = abs(A0)**2; den += w
        for k, v in Fs.items(): num[k] = num.get(k, 0) + w*mp.re(1j*v/A0)
    return {k: float(v/den) for k, v in num.items()}
if __name__ == '__main__':
    rs = 1e5; M1 = float(sys.argv[1]); M2 = float(sys.argv[2]); s = rs**2
    ts = [float(x) for x in sys.argv[3].split(',')]
    for at in ts:
        r = X_s(rs, -at, M1, M2)
        L = np.log(s/at); l1, l2 = np.log(1+M1**2/at), np.log(1+M2**2/at)
        g = 0.5*(L**2 - l1**2 - l2**2) - 1.5*(L - l1 - l2)
        X = sum(r.values())
        print(f"|t|={at:8.1e} L={L:6.2f} X={X:9.3f} box={r['box']:12.3f} rev5/2C_F={g:9.3f} X-rev5={X - g:7.3f}", flush=True)

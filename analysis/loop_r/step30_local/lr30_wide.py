"""step 30: k of each pair's form in bins of its angle variable at |s_ij|/s < .1 (nearest pair by |s_ij|, no soft gluon x_g<.3 unless the pair holds none)"""
from lr30_slope import *
C={}
for n,d in D.items():
    if len(d['pdg'])<5: continue
    q,pdg,s,col,M=setup(d); T=[t for t in LF.limit_terms(q,pdg,s,col,M)]; P=parts(d)
    co=[t for t in T if t[0]=='coll']; so=[t for t in T if t[0]=='soft']
    if not co: continue
    base=d['vb']-sum(P[k] for k in P if k not in('soft','coll'))
    Vs=np.stack([sij(d['p'],t[1],t[2])/s for t in co]); near=Vs.argmin(0); hard=np.ones(len(s),bool)
    for t in so: hard&=t[3]>.3
    for a,t in enumerate(co):
        for lo,hi in ((0,.05),(.05,.2),(.2,.5),(.5,1.01)):
            m=(near==a)&(Vs[a]<.1)&hard&(t[3]>=lo)&(t[3]<hi)
            if m.sum()>20: C.setdefault((cls(pdg,*t[:3]),hi),[]).append((base[m]-base[m].mean(),t[5][m]-t[5][m].mean(),(n[3:-4],)))
for k,v in sorted(C.items()):
    ks=[(x@y)/(x@x) for y,x,_ in v]; ee=[np.std(y-kk*x)/np.sqrt(x@x) for (y,x,_),kk in zip(v,ks)]
    w=1/(np.array(ee)**2+.1**2)
    print('%-18s angle<%.2f pools %2d n %5d k %.2f±%.2f  std before %.2f after %.2f'%(*k,len(v),sum(len(y) for y,_,_ in v),(w@ks)/w.sum(),w.sum()**-.5,np.sqrt(np.mean([y.var() for y,_,_ in v])),np.sqrt(np.mean([(y-x).var() for y,x,_ in v]))))

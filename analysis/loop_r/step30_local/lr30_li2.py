"""step 30: incoming pairs, k of the logs with the bounded published functions of z (Li_2) put back beside them, as known"""
from lr30_slope import *
from scipy.special import spence
li2=lambda x:np.where(x>1,np.pi**2/3-np.log(np.maximum(x,1))**2/2-spence(1-1/np.maximum(x,1)),spence(1-np.minimum(x,1)))
C={}
for n,d in D.items():
    if len(d['pdg'])<5: continue
    q,pdg,s,col,M=setup(d); T=[t for t in LF.limit_terms(q,pdg,s,col,M) if t[0]!='ff']; P=parts(d)
    if not T: continue
    PP=q[:,0]+q[:,1]; E=LF._dot(q,PP[:,None])/np.sqrt(s)[:,None]
    base=d['vb']-sum(P[k] for k in P if k not in('soft','coll'))
    Y=np.stack([t[3]/t[4] for t in T]); near=Y.argmin(0)
    for a,t in enumerate(T):
        if t[0]=='soft' or t[1]>1: continue
        i,j=t[1:3]; c=cls(pdg,*t[:3]); m=(near==a)&(Y[a]<.4)
        if m.sum()<8: continue
        x=np.clip(1-E[:,j]/E[:,i],1e-9,1-1e-9); C_=lambda k:LF.CAS.get(LF._massless_type(pdg[k]),0.)
        a_,b_=C_(i),C_(j); CP=CA if (LF._massless_type(pdg[i])==LF._massless_type(pdg[j])) else CF
        z=(CP+a_-b_)*li2(1-x)+(CP+b_-a_)*(li2(1/(1-x))+np.log(1-x)**2/2)
        C.setdefault(c,[]).append([v[m]-v[m].mean() for v in (base,t[5],z)])
for c,v in sorted(C.items()):
    y,x,z=[np.concatenate([u[i] for u in v]) for i in range(3)]
    f=lambda y,x:(x@y)/(x@x); A=np.linalg.lstsq(np.stack([x,z],1),y,rcond=None)[0]
    print('%-18s n %5d k logs only %.2f, with Li2 added %.2f; free fit logs %.2f Li2 %.2f | std %.2f -> %.2f -> %.2f'%(c,len(y),f(y,x),f(y-z,x),*A,y.std(),(y-x).std(),(y-x-z).std()))

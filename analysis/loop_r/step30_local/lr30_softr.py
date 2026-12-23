"""step 30: k of the soft form against x_g and against x_g s / smallest hard invariant, where the soft gluon is the nearest limit"""
from lr30_range import *
A={};B={}
ex=[0,.05,.1,.2,.3,.4,.5,.7,1]; ey=[0,.2,.5,1,2,4,8,1e9]
for n,d in D.items():
    if len(d['pdg'])<4: continue
    q,pdg,s,col,M=setup(d); T=LF.limit_terms(q,pdg,s,col,M); P=parts(d)
    if not any(t[0]=='soft' for t in T): continue
    base=d['vb']-sum(P[k] for k in P if k not in('soft','coll'))
    Y=np.stack([t[3]/t[4] for t in T]); near=Y.argmin(0)
    for a,t in enumerate(T):
        if t[0]!='soft': continue
        for C,v,e in ((A,t[3],ex),(B,yred_g(q,s,t[1]) if len(pdg)>4 else t[3],ey)):
            for lo,hi in zip(e[:-1],e[1:]):
                m=(near==a)&(v>=lo)&(v<hi)
                if m.sum()>=8: C.setdefault((len(pdg),len(col)-1,hi),[]).append((base[m]-base[m].mean(),t[5][m]-t[5][m].mean()))
for nm,C in(('x_g',A),('y_g',B)):
    for k,v in sorted(C.items()):
        x=np.concatenate([b for _,b in v]);y=np.concatenate([a for a,_ in v]); kk=(x@y)/(x@x)
        print(nm,'%d legs %d hard <%-5g n %5d k %.2f±%.2f  std before %.2f after %.2f'%(*k,len(x),kk,np.std(y-kk*x)/np.sqrt(x@x),y.std(),(y-x).std()))

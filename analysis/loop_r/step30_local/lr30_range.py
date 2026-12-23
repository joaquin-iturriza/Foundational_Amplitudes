"""step 30: k of each limit's form in bins of candidate range variables; y = |s_ij| / smallest invariant of the Born left"""
from lr30_slope import *
import itertools
def yred(q,s,i,j):
    n=q.shape[1]
    m=np.min([np.abs(2*LF._dot(q[:,a],q[:,b])) for a,b in itertools.combinations(range(n),2) if (a,b)!=(i,j)],0)
    return np.abs(2*LF._dot(q[:,i],q[:,j]))/m
def yred_g(q,s,g):
    L=[q[:,k] for k in range(q.shape[1]) if k!=g]
    m=np.min([np.abs(2*LF._dot(a,b)) for a,b in itertools.combinations(L,2)],0)
    return 2*LF._dot(q[:,g],q[:,0]+q[:,1])/m
if __name__=='__main__':
    C={}; ed=[0,.02,.05,.1,.2,.4,.8,1.6,3.2,1e9]
    for n,d in D.items():
        if len(d['pdg'])<5: continue
        q,pdg,s,col,M=setup(d); T=LF.limit_terms(q,pdg,s,col,M); P=parts(d)
        if not T: continue
        base=d['vb']-sum(P[k] for k in P if k not in('soft','coll'))
        Y=np.stack([yred_g(q,s,t[1])/4 if t[0]=='soft' else yred(q,s,t[1],t[2]) for t in T]); near=Y.argmin(0)
        for a,t in enumerate(T):
            for lo,hi in zip(ed[:-1],ed[1:]):
                m=(near==a)&(Y[a]>=lo)&(Y[a]<hi)
                if m.sum()>=8: C.setdefault((cls(pdg,*t[:3]),hi),[]).append((base[m]-base[m].mean(),t[5][m]-t[5][m].mean()))
    for k,v in sorted(C.items()):
        x=np.concatenate([b for _,b in v]);y=np.concatenate([a for a,_ in v]); kk=(x@y)/(x@x)
        print('%-18s y<%-6g n %5d k %.2f±%.2f  std before %.2f after %.2f'%(k[0],k[1],len(x),kk,np.std(y-kk*x)/np.sqrt(x@x),y.std(),(y-x).std()))

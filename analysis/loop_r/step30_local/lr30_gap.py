"""step 30, 2 -> 3 high-energy limit: one Reggeised gluon or quark across a gap (beam 0 + A | beam 1 + B). V/B - U_dl = side
constant - 1/2 sum_(cross I != J) <T_I.T_J>/B ln^2(|t|/s_IJ) + (n_g beta_0 - sum gamma) ln(s/|t|); k per class and y"""
from lr30_slope import *
import itertools
def gaps(q,pdg,s,col,M):
    n=len(pdg); inv={(i,j):np.abs(2*LF._dot(q[:,i],q[:,j])) for i in range(n) for j in range(i+1,n)}
    fin=range(2,n); out=[]
    for r in range(1,n-2):
        for A in itertools.combinations(fin,r):
            S0=(0,)+A; S1=tuple(k for k in range(1,n) if k not in S0)
            net={}
            for k in S0:
                a=int(pdg[k])
                if 1<=abs(a)<=5: net[abs(a)]=net.get(abs(a),0)+(1 if a>0 else -1)*(1 if k<2 else -1)
            nz={f:v for f,v in net.items() if v}; nq=sum(nz.values())
            c0=[k for k in S0 if k in col]; c1=[k for k in S1 if k in col]
            if not c0 or not c1: continue
            Tt=-sum(M[:,col.index(i),col.index(j)] for i in c0 for j in c1)
            if not nz: C=CA
            elif abs(nq)==1 and sum(abs(v) for v in nz.values())==1: C=CF
            else: continue
            if np.abs(np.median(Tt)-C)>.3: continue
            P=q[:,0]-q[:,list(A)].sum(1); t=np.abs(LF._dot(P,P))
            cross=[inv[tuple(sorted((i,j)))] for i in S0 for j in S1]
            side=[inv[tuple(sorted(x))] for S in (S0,S1) for x in itertools.combinations(S,2)]
            y=np.maximum(t,np.max(side,0))/np.min(cross,0)
            L=np.log(s/t)
            dl=-sum(M[:,col.index(i),col.index(j)]*np.log(t/inv[tuple(sorted((i,j)))])**2 for i in c0 for j in c1)
            ng=len([k for k in range(n) if k in col])-2
            b=ng*LF.GAM['g']-sum(LF.GAM[LF._massless_type(pdg[k])] for k in col)
            out.append(('g' if C==CA else 'q',A,y,dl+b*L,dl))
    return out
if __name__=='__main__':
    C={}
    for n,d in D.items():
        q,pdg,s,col,M=setup(d)
        if len(pdg)<5 or len(col)<2: continue
        G=gaps(q,pdg,s,col,M)
        if not G: continue
        T=[t for t in LF.limit_terms(q,pdg,s,col,M) if t[0]!='ff']; P=parts(d)
        base=d['vb']-sum(P[k] for k in P if k not in('soft','coll')); cur=d['vb']-sum(P.values())
        Yt=np.min([t[3]/t[4] for t in T],0) if T else np.full(len(s),9.)
        Y=np.stack([g[2] for g in G]); near=Y.argmin(0)
        for a,g in enumerate(G):
            for lo,hi in ((0,.05),(.05,.1),(.1,.2),(.2,.4),(.4,.8),(.8,1.6)):
                for tag,mm in (('hard',Yt>1),('sofcol',Yt<=1)):
                    m=(near==a)&(Y[a]>=lo)&(Y[a]<hi)&mm
                    if m.sum()>=8: mm=mm&(np.abs(base-np.median(base))<5*iqr(base)); m=m&mm; m.sum()>=8 and C.setdefault((g[0]+'-exch',tag,hi),[]).append([v[m]-v[m].mean() for v in (base,g[3],cur)]+[n[3:-4]])
    for k,v in sorted(C.items()):
        y,x,c=[np.concatenate([u[i] for u in v]) for i in range(3)]
        print('%-14s %-6s y<%-4g n %5d pools %2d k %.2f | std base %.2f with gap %.2f, current U %.2f (k of cur %.2f)'%(*k,len(y),len(v),(x@y)/(x@x),y.std(),(y-x).std(),c.std(),(x@c)/(x@x)))

"""step 30 rule R2 on the local sample: k of every limit's own term, by class of limit (exploratory)"""
from lr30_all import *
import warnings; warnings.filterwarnings('ignore')
FR=float(os.environ.get('FR','0.4'))
def setup(d):
    p,pdg,cc,legs=d['p'],d['pdg'],d.get('cc'),d.get('legs'); N=len(p); q=p.reshape(N,-1,4); s=sij(p,0,1)
    col,M=LF.colour_matrix(pdg) if cc is None else LF.cc_matrix(pdg,cc,legs)
    if M.ndim==2: M=np.broadcast_to(M,(N,)+M.shape)
    return q,pdg,s,col,M
def cls(pdg,n,i,j):  # dup-ok: exploratory original of published_check.limit_class, imported by six scripts here
    t=lambda k:(LF._massless_type(pdg[k]) or 'a')
    if n=='gap': return 'gap'
    if n=='soft': return 'soft g, %d hard'%(sum(LF._massless_type(x) is not None for x in pdg)-1)
    a,b=t(i),t(j); io='in-out' if i<2 else 'out-out'
    P='g*' if a==b=='q' else 'q' if 'q' in (a,b) else 'g'
    return '%s %s->%s%s'%(io,P,a,b)
def slopes(d):
    q,pdg,s,col,M=setup(d); T=[t for t in LF.limit_terms(q,pdg,s,col,M) if t[0]!='ff']; P=parts(d)
    if not T: return
    base=d['vb']-sum(P[k] for k in P if k not in('soft','coll','gap'))
    V=np.stack([t[3]/t[4] for t in T]); near=V.argmin(0)
    share=lambda t:1/sum((t[3]*k[4]/k[3]/t[4])**2 for k in T)
    for a,t in enumerate(T):
        m=(near==a)&(t[3]<FR*t[4])&(share(t)>.8)
        if m.sum()<25 or np.ptp(t[5][m])<.5: continue
        x,y=t[5][m],base[m]; r=np.random.default_rng(0)
        f=lambda i:np.polyfit(x[i],y[i],1)[0]
        k=f(np.arange(len(x))); e=np.std([f(r.integers(0,len(x),len(x))) for _ in range(100)])
        yield cls(pdg,*t[:3]),(t[0],str(t[1]),str(t[2])),m.sum(),k,e,np.std(y),np.std(y-x)
if __name__=='__main__':
    C={}
    for n,d in D.items():
        if len(d['pdg'])<5 : continue
        for c,w,m,k,e,sy,sr in slopes(d): C.setdefault(c,[]).append((n[3:-4],w[1:],m,k,e,sy,sr))
    for c,v in sorted(C.items()):
        k=np.array([x[3] for x in v]);e=np.array([x[4] for x in v])
        w=1/(e**2+.05**2)
        print('%-22s n=%3d  k mean %.2f median %.2f  std before/after %.2f'%(c,len(v),(k*w).sum()/w.sum(),np.median(k),np.exp(np.mean(np.log([x[6]/x[5] for x in v])))))
        if '-v' in sys.argv:
            for x in v: print('     %-18s %s n %d k %.2f±%.2f std %.2f->%.2f'%(x[0],x[1],*x[2:]))

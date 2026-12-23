from lr30_all import *
import warnings; warnings.filterwarnings('ignore')
LF.SW_Y=float(os.environ.get('SWY','1e3')); X0=float(os.environ.get('X0','1e3'))
def nearest(d):
    p,pdg,cc,legs=d['p'],d['pdg'],d.get('cc'),d.get('legs'); N=len(p); q=p.reshape(N,-1,4); s=sij(p,0,1)
    col,M=LF.colour_matrix(pdg) if cc is None else LF.cc_matrix(pdg,cc,legs)
    if M.ndim==2: M=np.broadcast_to(M,(N,)+M.shape)
    P=q[:,0]+q[:,1];E=LF._dot(q,P[:,None])/np.sqrt(s)[:,None]; T=[]
    for g in col:
        if g>1 and len(col)>2 and LF._massless_type(pdg[g])=='g': T.append(('soft%d'%g,2*LF._dot(q[:,g],P)/s))
    for i in range(len(pdg)):
        for j in range(max(i+1,2),len(pdg)):
            if LF._coll_limit(q,pdg,s,col,M,i,j,E) is not None: T.append(('c%d%d'%(i,j),sij(p,i,j)/s))
    V=np.stack([v for _,v in T]); return [n for n,_ in T],V.argmin(0),V.min(0)
if __name__=='__main__':
    for n in sys.argv[1:]:
        d=D[n]; P=parts(d); 
        P={}; N=len(d['p']); LF.loop_factor(d['p'],np.tile(d['pdg'],(N,1)),soft_x0=X0,forward='published',cc=d.get('cc'),cc_legs=d.get('legs'),parts=P)
        P={k:np.broadcast_to(np.asarray(v,float),(N,)) for k,v in P.items()}
        r=d['vb']-sum(P.values()); nm,k,v=nearest(d)
        print(n,list(map(int,d['pdg'])),'iqr %.2f'%iqr(r))
        for a,nn in enumerate(nm):
            o=[]
            for lo,hi in ((0,.0003),(.0003,.003),(.003,.02),(.02,.08),(.08,.5)):
                m=(k==a)&(v>=lo)&(v<hi)
                o.append('%4d: %6.1f±%4.1f (vb %6.1f)'%(m.sum(),np.median(r[m]),iqr(r[m]),np.median(d['vb'][m])) if m.sum()>7 else ' '*30)
            print('  %-6s'%nn,' '.join(o))

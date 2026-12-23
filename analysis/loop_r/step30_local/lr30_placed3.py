"""step 30: 2 -> 3 high-energy series of step 28 (data/step28_mov_points + step28_split_order.json, pure-QCD order: one gluon
between two quark lines, constant colour matrix): change of c0 - U from lambda 1e-3 to 1e-6, per series"""
from lr30_gap import *
import json
R=json.load(open('../data/step28_split_order.json'))['entries']
PD={'v4_db_bdz':[1,5,5,1,23],'v4_uc_cuz':[2,4,4,2,23],'v4_ub_buz':[2,5,5,2,23],'v4_ucx_cxuz':[2,-4,-4,2,23],'v4_dsx_dsxz':[1,-3,1,-3,23],'v4_db_abd':[1,5,22,5,1]}
def colour(pdg):
    col=[i for i in range(5) if LF._massless_type(pdg[i])]; out=lambda i:pdg[i]*(1 if i>1 else -1)
    M=np.zeros((4,4))
    for a,i in enumerate(col):
        for b,j in enumerate(col):
            same=abs(pdg[i])==abs(pdg[j]); ss=out(i)*out(j)>0
            M[a,b]=CF if a==b else 1/6 if same else (-1/3 if ss else -7/6)
    assert abs(M.sum(1)).max()<1e-9,M
    return col,M
if __name__=='__main__':
    for nm,pdg in PD.items():
        if nm=='v4_db_abd': continue
        z=np.load('../data/step28_mov_points/%s.npz'%nm); e=R[nm]; assert list(z['key'])==e['keys']
        so=e['split_orders']; q_=max(range(len(so)),key=lambda k:so[k].get('QCD',0))+1; c0=np.array([[np.nan if v is None else v for v in r] for r in e['c0']],float)[:,q_]
        p=z['p']; col,M=colour(pdg); N=len(p); cc=np.broadcast_to(M,(N,4,4)); P={}
        LF.loop_factor(p.reshape(N,-1),np.tile(pdg,(N,1)),soft_x0=.7,forward='published',cc=cc,cc_legs=col,parts=P)
        U=sum(np.broadcast_to(np.asarray(v,float),(N,)) for v in P.values()); s=2*LF._dot(p[:,0],p[:,1])
        G=gaps(p,np.array(pdg),s,col,cc); Y=np.stack([g[2] for g in G]); k=Y.argmin(0); gap=np.stack([g[3] for g in G])[k,np.arange(N)]; ymin=Y.min(0)
        lim=P.get('coll',0)+P.get('soft',0)+P.get('gap',0)
        ser={}
        for i,kk in enumerate(z['key']):
            a=kk.split(':'); ser.setdefault(':'.join(a[:4]),[]).append((float(a[4]),i))
        rows=[]
        for sk,v in ser.items():
            f=lambda x:[i for l,i in v if abs(l-x)<.05]
            if not f(-2) or not f(-4): continue
            i,j=f(-2)[0],f(-4)[0]; d=lambda x:x[j]-x[i]
            rows.append((sk,d(c0),d(c0-U),d(c0-U+lim-gap),d(c0-U+lim),ymin[j],G[k[j]][0]+str(G[k[j]][1])))
        if '-v' in sys.argv:
            for r in rows: print(nm,r[0],'dc0 %.1f d(c0-U) %.1f with gap for coll/soft %.1f, without either %.1f | y %.1e %s'%r[1:])
        a=np.array([[abs(x) for x in r[1:5]] for r in rows if np.isfinite(r[1:5]).all()]); g=np.array([r[5] for r in rows if np.isfinite(r[1:5]).all()])<1e-2
        print(nm,'series',len(a),'in a gluon/quark gap',g.sum(),'| median |change| c0 %.1f, c0-U %.2f, gap %.2f, U_dl+vp %.2f; in gap:'%tuple(np.median(a,0)),np.median(a[g],0).round(2),'max',a[g].max(0).round(1))

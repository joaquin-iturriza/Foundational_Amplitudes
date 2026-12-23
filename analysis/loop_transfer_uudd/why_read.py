"""loop_transfer_uudd step 44, the read of runs in hand (step44_design.txt (a)-(e)); exploratory, NOT yet reviewed, no file written.
Test predictions: loop_r step 9's 75 runs (data/transfer_read_loopr.npz); truth and U of the six pools: data/stu_corner.npz, rows
matched on V/B and s_hat. Run from anywhere:
    python analysis/loop_transfer_uudd/why_read.py u        # error of each arm, its share on a line in U
    python analysis/loop_transfer_uudd/why_read.py regions  # fine-tuned over from scratch per region, pooled over (D, seed)
    python analysis/loop_transfer_uudd/why_read.py gp       # no network: a Gaussian process with and without a parent's one-loop function (~1 h)"""
import numpy as np, json, sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0]=['.','analysis/loop_r','analysis/loop_transfer_uudd','analysis']
import matched as M
z=np.load('analysis/loop_transfer_uudd/data/transfer_read_loopr.npz',allow_pickle=True)
c=np.load('analysis/loop_transfer_uudd/data/stu_corner.npz')['uubar_ddbarg_qcdborn_nlo'].astype(float)
S=M.STEPS['9']; P='uubar_ddbarg_qcdborn_nlo'
g=lambda a,k,s,f: z[S['tags'][a](P,k,s)+'/'+f]
key=lambda s,v: (np.round(np.log(s),4), v)
def shat(m): 
    q=m[:,0]+m[:,1]; return q[:,0]**2-(q[:,1:]**2).sum(1)
def load(a,k,s):
    """V/B true, pred, U aligned to the corner's rows"""
    v=g(a,k,s,'vt')/g(a,k,s,'born'); vp=g(a,k,s,'vp')/g(a,k,s,'born')
    i=np.argsort(v); j=np.argsort(c[:,3]); inv=np.empty(5000,int); inv[j]=i
    v,vp=v[inv],vp[inv]; sh=shat(g(a,k,s,'mom').reshape(5000,-1,4))[inv]
    e=np.abs(v-c[:,3])/(np.abs(v)+1e-3)
    assert e.max()<1e-2,(e.max(),a,k,s)
    assert np.mean(np.abs(sh/c[:,0]-1)<1e-3)>.99,(np.median(np.abs(sh/c[:,0]-1)),)
    return v,vp,inv


if sys.argv[1] == 'u':
    v,vp,inv=load('vb',4,42); U=c[:,4]; T=v-U
    R2=lambda y,x: np.corrcoef(y,x)[0,1]**2
    print('V/B on U: R2',R2(v,U),'line',np.polyfit(U,v,1))
    print('D arm  med|ln|; med|d|; share of pred-truth variance on a line in U; slope of d on U; R2(pred,truth)')
    for k in range(4,9):
      for a in ('vb','ftvb','ftvb43','vbsu','ftvbsu'):
        o=[]
        for s in (42,43,44):
            v,vp,_=load(a,k,s); d=vp-v
            o.append([np.median(np.abs(np.log(np.abs(vp/v)))),np.median(np.abs(d)),R2(d,U),np.polyfit(U,d,1)[0],1-(d**2).mean()/v.var()])
        print(k,a.ljust(7),np.round(np.median(o,0),4),'seeds',np.round(np.array(o)[:,0],4))
elif sys.argv[1] == 'regions':
    import itertools
    U=c[:,4]
    A={}
    for a in ('vb','ftvb','ftvb43','vbsu','ftvbsu'):
        for k in range(4,9):
            for s in (42,43,44): 
                v,vp,inv=load(a,k,s); A[a,k,s]=np.abs(np.log(np.abs(vp/v)))
    m=g('vb',4,42,'mom').reshape(5000,-1,4)[load('vb',4,42)[2]]
    dot=lambda a,b: a[:,0]*b[:,0]-(a[:,1:]*b[:,1:]).sum(1)
    s=c[:,0]; y=np.min([np.abs(2*dot(m[:,4],m[:,j]))/s for j in range(4)],0); x=2*dot(m[:,4],m[:,0]+m[:,1])/s/2
    reg={'all':y>-1,'hard':(y>=.05)&(x>=.05),'coll':(y<.05)&(x>=.05),'soft':x<.05,'|U| low half':np.abs(U)<np.median(np.abs(U)),'|U| top 10%':np.abs(U)>np.quantile(np.abs(U),.9)}
    for r,mk in reg.items():
        print(r,mk.sum())
        for f,b in (('ftvb','vb'),('ftvb43','vb'),('ftvbsu','vbsu')):
            o=[]
            for k in range(4,9):
                F=[np.median(A[f,k,s][mk]) for s in (42,43,44)]; B=[np.median(A[b,k,s][mk]) for s in (42,43,44)]
                o.append('%.2f(%.2f)%s'%(np.median(F)/np.median(B),max(max(F)/min(F),max(B)/min(B)),'*' if max(F)<min(B) else ''))
            print('   ',f,'/',b,o)
    for f,b in (('ftvb','vb'),('ftvb43','vb'),('ftvbsu','vbsu')):
        r=np.array([[np.log(np.median(A[f,k,s])/np.median(A[b,k,s])) for s in (42,43,44)] for k in range(4,9)])
        print(f,'paired mean',r.mean().round(3),'SE',(r.std(ddof=1)/15**.5).round(3),'by D',r.mean(1).round(2),'without 42',r[:,1:].mean().round(3),(r[:,1:].std(ddof=1)/10**.5).round(3))
    # interaction with parent seeds pooled
    for k in range(4,9):
        d=lambda a: np.mean([np.log(np.median(A[a,k,s])) for s in (42,43,44)]); sd=lambda a: np.std([np.log(np.median(A[a,k,s])) for s in (42,43,44)],ddof=1)/3**.5
        print(k,'interaction ln', round((d('ftvbsu')-d('vbsu'))-(d('ftvb')-d('vb')),3),'+-',round(sum(sd(a)**2 for a in('ftvbsu','vbsu','ftvb','vb'))**.5,3))
elif sys.argv[1] == 'gp':
    import warnings; warnings.filterwarnings('ignore')
    from sklearn.gaussian_process import GaussianProcessRegressor as GP
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel as W, ConstantKernel as C
    v,vp,inv=load('vb',4,42); U=c[:,4]; T=v-U
    m=g('vb',4,42,'mom').reshape(5000,-1,4)[inv]
    dot=lambda a,b: a[:,0]*b[:,0]-(a[:,1:]*b[:,1:]).sum(1)
    s=2*dot(m[:,0],m[:,1]); sij={(i,j):2*np.abs(dot(m[:,i],m[:,j]))/s for i in range(5) for j in range(i+1,5)}
    q=np.load('analysis/loop_transfer_uudd/data/stu_corner.npz')
    from sklearn.preprocessing import StandardScaler as SS
    def fun(name,kind):
        a=q[name].astype(float); y=a[:,3]-(a[:,4] if kind=='T' else 0)
        F=lambda x,sh: np.c_[np.log(x),np.log1p(-x),np.log(sh)]
        X=F(np.clip(-a[:,1],1e-9,1-1e-9),a[:,0]); r=np.random.default_rng(0).permutation(5000); tr,te=r[:2000],r[2000:]
        mu,sd=X.mean(0),X.std(0); M=GP(C(1.)*RBF(np.ones(3)*2,(.05,1e3))+W(1e-4,(1e-9,1))).fit((X[tr]-mu)/sd,(y[tr]-y.mean())/y.std())
        h=lambda x,sh: M.predict((F(np.clip(x,1e-9,1-1e-9),sh)-mu)/sd)*y.std()+y.mean()
        print(name,kind,'R2 held out',1-((h(np.clip(-a[te,1],1e-9,1),a[te,0])-y[te])**2).mean()/y[te].var(),flush=True)
        return lambda x: h(x,SH)
    SH=c[:,0]
    eps=1e-9
    xs=[sij[0,2]/(sij[0,2]+sij[0,3]),sij[1,3]/(sij[1,3]+sij[1,2]),sij[0,2]/(sij[0,2]+sij[0,3]+sij[0,4]),sij[1,3]/(sij[1,3]+sij[1,2]+sij[1,4])]
    xs=[np.clip(x,eps,1-eps) for x in xs]
    base=np.stack([np.log(np.maximum(x,1e-9)) for k,x in sij.items() if k!=(0,1)]+[np.log(c[:,0])],1)
    def gp(F,y,n,seed):
        r=np.random.default_rng(seed); p=r.permutation(5000); tr,te=p[:n],p[2000:]
        mu,sd=F[tr].mean(0),F[tr].std(0)+1e-9; ym,ys=np.median(y[tr]),y[tr].std()
        k=C(1.)*RBF(np.full(F.shape[1],3.),(1e-1,1e3))+W(1e-3,(1e-8,1))
        M=GP(k,n_restarts_optimizer=0,normalize_y=False).fit((F[tr]-mu)/sd,(y[tr]-ym)/ys)
        return te,M.predict((F[te]-mu)/sd)*ys+ym
    import pickle; out={}
    for kind,y,off in (('V',v,0*v),('T',T,U)):
        fd,fz,fg=[fun(n,kind) for n in ('uubar_ddbar_qcdborn_nlo','uubar_ZZ_nlo','gg_ttbar_nlo')]
        sets={'base':base,'base+f(uudd)':np.column_stack([base]+[fd(x) for x in xs]),'base+f(uuZZ)':np.column_stack([base]+[fz(x) for x in xs])}
        if kind=='V': sets['base+U']=np.column_stack([base,U]); sets['base+U+f(uudd)']=np.column_stack([base,U]+[fd(x) for x in xs])
        for i,x in enumerate(xs): print(kind,'spearman/corr target, f(uudd)(x%d)'%i,np.corrcoef(y,fd(x))[0,1].round(3))
        for n in (100,316,1000):
            for a,F in sets.items():
                o=[]
                for sd in range(8 if n<1000 else 2):
                    te,p=gp(F,y,n,sd); p=p+off[te]; o.append([np.median(np.abs(np.log(np.abs(p/v[te])))),1-((p-v[te])**2).mean()/v.var()])
                o=np.array(o); print(kind,n,a.ljust(18),np.median(o,0).round(4),'min/max',o[:,0].min().round(3),o[:,0].max().round(3),flush=True)

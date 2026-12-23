"""step 30: soft wide-angle gluons (x_g < .1, no pair with g at angle variable < .1): k of the soft form and of the nearest coll form"""
from lr30_slope import *
ang=lambda q,P,s,i,j: np.abs(LF._dot(q[:,i],q[:,j]))*s/(2*LF._dot(q[:,i],P)*LF._dot(q[:,j],P))
if __name__=='__main__':
    for n,d in D.items():
        if len(d['pdg'])<5: continue
        q,pdg,s,col,M=setup(d); T=LF.limit_terms(q,pdg,s,col,M); P=parts(d); PP=q[:,0]+q[:,1]
        for t in T:
            if t[0]!='soft': continue
            g=t[1]; A=np.min([ang(q,PP,s,i,g) for i in col if i!=g],0)
            others=[k for k in T if k[0]=='coll' and g not in k[1:3]]
            m=(t[3]<.15)&(A>.05)
            for k in others: m&=k[3]>.02
            if m.sum()<20: continue
            base=(d['vb']-sum(P[k] for k in P if k not in('soft','coll')))[m]
            prs=[k for k in T if k[0]=='coll' and g in k[1:3]]
            V=np.stack([k[3][m] for k in prs]); C=np.stack([k[5][m] for k in prs])
            c=(C/V**2).sum(0)/(1/V**2).sum(0)
            f=lambda x:np.polyfit(x,base,1)[0]
            print('%-18s g%d n %3d  k soft %.2f  k coll %.2f | std before %.2f after soft %.2f after coll %.2f'%(n[3:-4],g,m.sum(),f(t[5][m]),f(c),base.std(),(base-t[5][m]).std(),(base-c).std()))

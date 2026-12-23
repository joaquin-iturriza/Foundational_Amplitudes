"""step 30: q q~ -> photon + colourless, photon collinear to a beam: V/B - U_dl on the published logs one by one"""
from lr30_slope import *
from scipy.special import spence
Z=[]
for n in ('v4_bbx_aepem_nlo','v4_bbx_ataptam_nlo','v4_bbx_avevex_nlo','v4_uux_epemg_nlo','v4_bbx_azz_nlo','v4_ddx_awpwm_nlo'):
    d=D[n]; 
    if 21 in d['pdg']: continue
    q,pdg,s,col,M=setup(d); T=LF.limit_terms(q,pdg,s,col,M); PP=q[:,0]+q[:,1]; E=LF._dot(q,PP[:,None])/np.sqrt(s)[:,None]
    Y=np.stack([t[3]/t[4] for t in T]); near=Y.argmin(0)
    for a,t in enumerate(T):
        i,j=t[1:3]
        if i>1: continue
        for m,l_ in ((near==a)&(Y[a]<.2),'y<.1'),((near==a)&(Y[a]<.4),'y<.2'):
            x=np.clip(1-E[:,j]/E[:,i],1e-9,1)[m]; v=t[3][m]; l=-np.log(v); y=d['vb'][m]
            Li=(l**2-np.log1p(x/v)**2)/2; dd=y-t[5][m]; 
            A=np.stack([2*CF*Li,3*CF*np.log(x),2*CF*spence(x),np.ones(len(x))],1)
            c,_,_,_=np.linalg.lstsq(A,y,rcond=None)
            print(n[3:-4],(i,j),l_,m.sum(),'coef Li %.2f 3CF ln x %.2f Li2 %.2f const %.1f'%tuple(c),'resid std %.2f'%(y-A@c).std(),'| y-U: std %.2f  with x range %.2g-%.2g, corr with lnx %.2f'%(dd.std(),x.min(),x.max(),np.corrcoef(dd,np.log(x))[0,1]))

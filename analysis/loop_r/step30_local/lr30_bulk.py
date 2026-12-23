from lr30_med import *
LF.SW_Y=1e3
for n,d in D.items():
    if len(d['pdg'])!=5: continue
    P={}; N=len(d['p']); LF.loop_factor(d['p'],np.tile(d['pdg'],(N,1)),soft_x0=1e3,forward='published',cc=d.get('cc'),cc_legs=d.get('legs'),parts=P)
    if 'coll' not in P: continue
    P={k:np.broadcast_to(np.asarray(v,float),(N,)) for k,v in P.items()}
    r=d['vb']-sum(P.values()); rb=d['vb']-P['dl']-P.get('vp',0)
    p,pdg=d['p'],d['pdg']; nm,k,v=nearest(d)
    col,M=LF.colour_matrix(pdg) if d.get('cc') is None else LF.cc_matrix(pdg,d['cc'],d['legs'])
    M=np.broadcast_to(M,(N,)+M.shape) if M.ndim==2 else M
    ip=np.pi**2*sum([M[:,col.index(a),col.index(b)] for a in range(5) for b in range(a+1,5) if (a<2)==(b<2) and a in col and b in col],np.zeros(N))
    b=v>np.quantile(v,.8)
    q=lambda x:"%6.1f±%4.1f"%(np.median(x),iqr(x))
    print("%-18s"%n[3:-4],'bulk(v>%.2f) nopi %s  allpi %s |limits'%(np.quantile(v,.8),q(rb[b]),q((rb+ip)[b])),' '.join('%s %s'%(nn,q(r[(k==a)&(v<.03)])) for a,nn in enumerate(nm) if ((k==a)&(v<.03)).sum()>15))

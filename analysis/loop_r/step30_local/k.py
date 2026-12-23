import sys; sys.path[:0]=['/home/joaquin/work/FA/analysis/loop_r/step30_local','/home/joaquin/work/FA']
from slope import *; import collections
pools=sys.argv[1:]
C=collections.defaultdict(list)
for n,d in D.items():
    if len(d['pdg'])!=5: continue
    if not any(abs(int(x)) in (23,24) for x in d['pdg']): continue
    if pools and n not in pools: continue
    q,pa,U=run(d,4.7 if not n.startswith('v4_') else 0.); pdg=np.array(d['pdg']); P=q[:,0]+q[:,1]; s=LF._dot(P,P)
    col,M=LF.cc_matrix(pdg,d['cc'],d['legs']) if d.get('cc') is not None else LF._heavy_matrix(pdg,q)
    M=np.broadcast_to(M,(len(q),)+np.shape(M)[-2:])
    for r in PC.slopes(q,pdg,s,col,M,d['vb'],pa):
        ij=eval(r[1]); v=[int(pdg[k]) for k in (ij if isinstance(ij[0],int) else ())]
        V=[abs(x) for x in v if abs(x) in (22,23,24)]
        key=r[0]+(f' V{V[0]}' if V else ''); C[key].append((n,r[1],v,r[2],round(r[3],2),round(r[4],2),round(r[5],2),round(r[6],2)))
for k,v in sorted(C.items()):
    kk=np.array([x[4] for x in v]); print(k,len(v),'median k %.2f'%np.median(kk),'std before/after %.2f %.2f'%(np.median([x[6] for x in v]),np.median([x[7] for x in v])))
    if pools or 'V2' in k:
        for x in v: print('    ',*x)

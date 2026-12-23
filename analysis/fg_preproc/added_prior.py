"""fg_preproc [14]: what the processes to add would supply: the 13 probes that gain a trained neighbour and the 14 that do not, their levels beside the added ones', the content fit with them, and the seed spread of the group medians. Prints. .venv-cpu/bin/python analysis/fg_preproc/added_prior.py (from the repo root)"""
import sys,json,glob,os
import numpy as np
sys.path.insert(0,'analysis/fg_preproc')
import fails as F, pair_why as W, seed_noise as S
from tg_read import species
rows,grp,M,off=W.level_data(); L=F.load()[2]; ga=W.gluon_added(rows,L)
ADD="v4_bbx_bbxgvevex v4_ddx_ddxgvevex v4_bbx_ddxgwpwm v4_ddx_bbxghh v4_ubx_bxghuz v4_bbx_ggtaptamz v4_bbx_ghhwpwm v4_bg_bguuxz v4_dbx_bxdddxg v4_dbx_bxgguwm v4_epem_bbxggh".split()
print('missing levels',[a for a in ADD if a not in L or 'T_g' not in L[a]])
A=[a for a in ADD if a in L and 'T_g' in L[a]]
P=[n for n in rows if grp[n]==2 and 21 in L[n]['pdgs']]
cls={}
for a in A: cls.setdefault(species(L[a]['pdgs']),[]).append(a)
W1=[n for n in P if species(L[n]['pdgs']) in cls or n=='v4_epem_ccxgvevex']; N1=[n for n in P if n not in W1]
print(len(W1),len(N1))
for n in W1: print(n,'Tg %.2f TR %.2f'%(L[n]['T_g'][2],L[n]['T_R'][2]),'err g %.2f R %.2f'%(off[n]['g']['bias'],off[n]['R']['bias']),[(a,round(L[a]['T_g'][2],2),round(L[a]['T_R'][2],2)) for a in cls.get(species(L[n]['pdgs']),[])], n in ga)
for G,l in ((W1,'W'),(N1,'N')):
    print(l,[round(float(np.median([abs(off[n][a]['bias']) for n in G])),3) for a in 'gR'],'jump',[n for n in G if n in ga],[round(float(np.median([abs(off[n][a]['bias']) for n in G if n in ga])),3) for a in 'gR'])
# count fit with the added
tr=[n for n,v in L.items() if 'T_g' in v and 'train' in v['sets'] and not n.endswith('_loop')]
for k in ('T_g','T_R'):
  for t,lab in ((tr,'orig'),(tr+A,'+add')):
    w=W.ridge(np.array([F.content_features(L[n]['pdgs']) for n in t]),np.array([L[n][k][2] for n in t]))
    print(k,lab,{l:round(float(np.median([abs(L[n][k][2]-F.content_features(L[n]['pdgs'])@w) for n in G])),2) for G,l in ((W1,'W'),(N1,'N'))})
# seeds
def lev(r,n):
    f=glob.glob(os.path.join(S.SR,r,'*',n+'.npz'))
    if not f: return None
    z=np.load(f[0]); return float(np.median(z['q'].astype(float)-z['t'].astype(float)))
E={r:{n:lev(r,n) for n in P} for r in S.RUNS}
for r in S.RUNS: print(r,{l:(round(float(np.median([abs(E[r][n]) for n in G if E[r][n] is not None])),3),sum(E[r][n] is not None for n in G)) for G,l in ((W1,'W'),(N1,'N'))})
b=S.RUNS[0]
for r in S.RUNS[1:]:
    print(r,{l:round(float(np.median([abs(E[r][n])-abs(E[b][n]) for n in G if E[r][n] is not None and E[b][n] is not None])),3) for G,l in ((W1,'W'),(N1,'N'))}, 'per-probe |d| q90', round(float(np.quantile([abs(E[r][n]-E[b][n]) for n in P if E[r][n] is not None and E[b][n] is not None],.9)),3))
# does a trained neighbour help where the particle-count fit misses? median |level error| (F_g, F_R) of the held-out
# processes with a gluon whose T_g the fit misses by more than 2, with and without a trained neighbour
for l,g_ in (('trained neighbour',1),('none',2)):
    S_=[n for n in rows if grp[n]==g_ and 21 in L[n]['pdgs'] and abs(M[('add','T_g',n)])>2]
    print('fit miss > 2,',l,len(S_),[round(float(np.median([abs(off[n][a]['bias']) for n in S_])),2) for a in 'gR'])
ntr=lambda n:len(L[n]['pdgs'])
print('particles per trained process',sorted(set(map(ntr,tr))),'; per probe of the 27',sorted(map(ntr,P)),'13:',sorted(map(ntr,W1)))
# b taken as d or s, c as u: is an added process a probe up to the generation?
flav=lambda q:{3:1,5:1,4:2}.get(abs(q),abs(q))*(1 if q>0 else -1)
key=lambda q:(tuple(sorted(map(flav,q[:2]))),tuple(sorted(map(flav,q[2:]))))
print('added process = probe up to the quark generation:',[(a,n) for a in A for n in P if key(L[a]['pdgs'])==key(L[n]['pdgs'])])

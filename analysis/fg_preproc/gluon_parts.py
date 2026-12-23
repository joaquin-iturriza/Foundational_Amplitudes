"""fg_preproc [14]: the 27 held-out processes with an external gluon and no trained neighbour: how much of the F_g network's level error each part of the content fit's miss follows, and the parts of the level change on adding the gluon. Prints. .venv-cpu/bin/python analysis/fg_preproc/gluon_parts.py (from the repo root)"""
import sys,json,numpy as np
sys.path.insert(0,'analysis/fg_preproc')
import fails as F, pair_why as W
rows,grp,M,off=W.level_data(); L=F.load()[2]; ga=W.gluon_added(rows,L)
Fa=json.load(open('analysis/fg_preproc/data/fg_factors.json'))['processes']
P=[n for n in rows if grp[n]==2 and 21 in L[n]['pdgs']]
e=np.array([off[n]['g']['bias'] for n in P])   # network minus truth
X={k:np.array([-M[('add',k,n)] for n in P]) for k in('T_g','T_R','ant','xp','coup')}
# coupling and propagator parts of the content fit's miss, per probe
for sel,l in ((np.ones(len(P),bool),'27'),(np.array([n in ga for n in P]),'9 process+gluon'),(np.array([n not in ga for n in P]),'other 18')):
    print(l,'med|err_g| %.2f'%np.median(abs(e[sel])),{k:(round(float(np.median(v[sel])),2),round(float(np.polyfit(v[sel],e[sel],1)[0]),2),round(float(np.corrcoef(v[sel],e[sel])[0,1]),2)) for k,v in X.items()},'(median miss, slope of err on it, r)')
for n,m in ga.items():
    d=lambda f:round(f(n)-f(m),2)
    print(n,'err %.2f'%off[n]['g']['bias'],'rise T_g',d(lambda q:L[q]['T_g'][2]),'T_R',d(lambda q:L[q]['T_R'][2]),{k:d(lambda q:-Fa[q][k][2]) for k in('ant','xp','coup')},'own size with gluon',{k:round(-Fa[n][k][2],2) for k in('ant','xp','coup')},'without',{k:round(-Fa[m][k][2],2) for k in('ant','xp','coup')})

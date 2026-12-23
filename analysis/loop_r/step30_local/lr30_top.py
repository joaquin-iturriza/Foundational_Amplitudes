import sys,json,numpy as np
sys.path[:0]=['/home/joaquin/work/FA','/home/joaquin/work/FA/tools']
import loop_factor as LF
d=json.load(open('/home/joaquin/work/FA/analysis/loop_r/data/forward_synth_all.json'))
P4=lambda x: LF._vp(x*LF.MT_VP**2,LF.MT_VP)
seen=set()
for k,e in d.items():
    pdg=e['pdg']
    if max(e['masses'])>0: continue
    v=np.array(e['1000']['v'],float)
    D=np.array(e['100000']['c0'])-np.array(e['1000']['c0'])
    if np.ptp(D)<.02 and abs(D[0])<.02: continue
    key=tuple(np.round(D,3))
    if key in seen: continue
    seen.add(key)
    dT=lambda f:f(1e10)-f(1e6)
    t=dT(lambda s:P4(-v*s/LF.MT_VP**2)); ss=dT(lambda s:P4(s/LF.MT_VP**2))
    i=[0,len(v)//4,len(v)//2,3*len(v)//4,-1]
    print(k,pdg,'v',v[i],'D',D[i].round(3),'4P(t)',np.broadcast_to(t,v.shape)[i].round(3),'4P(s)',round(float(ss),3))

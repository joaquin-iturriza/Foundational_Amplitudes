import os
os.environ.setdefault('LR30F','/tmp/claude-1000/s/791708034371/scratchpad/lr30_p0.out')
from lr30 import *
import lr30, loop_factor as LF
def load():
    D={}
    for l in open(lr30.F):
        if l.startswith('PUBSAMPLE '):
            try:
                _,n,b=l.split(); z=np.load(io.BytesIO(base64.b64decode(b))); D[n]={k:z[k] for k in z.files}
            except Exception as e: print('bad',l[:40])
    return D
def parts(d,fw='published',**k):
    P={};N=len(d['p']); LF.loop_factor(d['p'],np.tile(d['pdg'],(N,1)),soft_x0=.7,forward=fw,cc=d.get('cc'),cc_legs=d.get('legs'),parts=P,**k)
    return {a:np.broadcast_to(np.asarray(v,float),(N,)) for a,v in P.items()}
def info(d):
    p=d['p'];s=sij(p,0,1);q=p.reshape(len(p),-1,4)
    f=lambda i:np.abs(LF._dot(q[:,0]-q[:,i],q[:,0]-q[:,i]))
    return s,f(2),f(3)
if __name__=='__main__':
    D=load()
    for n in ('v4_bbx_az_nlo','v4_ddx_wpwm_nlo','v4_uux_wpwm_nlo'):
        if n not in D: continue
        d=D[n]; s,t,u=info(d); y=np.minimum(t,u)/s; rs=np.sqrt(s); m=d['vb']
        R={'vb':m,'run':m-sum(parts(d,True).values()),'pub':m-sum(parts(d).values()),
           'pubW':m-sum(parts(d,switched=['fwd']).values())}
        print(n,{k:(round(iqr(v),3),round(v.std(),3)) for k,v in R.items()})
        eb=np.quantile(rs,[0,.2,.4,.6,.8,1]); yb=[0,.01,.05,.15,.3,.51]
        for i in range(5):
            for j in range(5):
                k=(rs>=eb[i])&(rs<=eb[i+1])&(y>=yb[j])&(y<yb[j+1])
                if k.sum()>8: print('  rs<%6.0f y<%.2f n%4d '%(eb[i+1],yb[j+1],k.sum()),{a:round(np.median(v[k]),2) for a,v in R.items()})

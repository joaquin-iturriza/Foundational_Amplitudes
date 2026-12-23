from lr30_all import *
import warnings; warnings.filterwarnings('ignore')
def scan(cfgs,only=5,show=True):
    G={k:[] for k in cfgs}
    for n,d in D.items():
        if len(d['pdg'])!=only: continue
        R=d['vb']-sum(parts(d,True).values(),np.zeros(len(d['vb'])))
        o=[]
        for k,(set_,x0) in cfgs.items():
            set_()
            P={};N=len(d['p']); LF.loop_factor(d['p'],np.tile(d['pdg'],(N,1)),soft_x0=x0,forward='published',cc=d.get('cc'),cc_legs=d.get('legs'),parts=P)
            if not P: break
            r=d['vb']-sum(np.broadcast_to(np.asarray(v,float),(N,)) for v in P.values())
            w9=lambda v:np.subtract(*np.percentile(v,[95,5]))
            o.append("%s %5.2f/%5.1f"%(k,iqr(r),w9(r))); 
            if iqr(R)>1e-6 and any(q in P for q in('coll','soft')): G[k].append([iqr(r)/iqr(R),w9(r)/w9(R),r.std()/R.std()])
        if show and o and iqr(R)>1e-6: print("%-18s run %5.2f/%5.1f"%(n[3:-4][:18],iqr(R),w9(R)),' '.join(o))
    print({k:np.exp(np.mean(np.log(v),0)).round(3).tolist() for k,v in G.items()})
def s(y): return lambda: setattr(LF,'SW_Y',y)
if __name__=='__main__':
    scan({'.1':(s(.1),.35),'.2':(s(.2),.7),'.35':(s(.35),.7),'.5':(s(.5),1.5)})

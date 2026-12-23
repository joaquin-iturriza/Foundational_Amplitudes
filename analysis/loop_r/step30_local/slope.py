"""k of limits per pool on the local sample (first 1500 events of each pool); prints pools containing massive V and a coloured final"""
import sys,pickle,numpy as np
sys.path.insert(0,'/home/joaquin/work/FA')
import loop_factor as LF
from analysis.loop_r import published_check as PC
D=pickle.load(open('/home/joaquin/work/FA/analysis/loop_r/given/step30_pool_sample.pkl','rb'))
def run(d,mb=0.0):
    p=d['p'];n=len(p);pdg=d['pdg'];q=p.reshape(n,-1,4);parts={}
    LF.loop_factor(p,np.tile(pdg,(n,1)),soft_x0=.7,forward='published',parts=parts,cc=d.get('cc'),cc_legs=d.get('legs'),mb=mb)
    parts={k:np.broadcast_to(np.asarray(v,float),(n,)) for k,v in parts.items()}
    return q,parts,sum(parts.values()) if parts else np.zeros(n)
w=lambda v:(np.subtract(*np.percentile(v,[75,25])),np.ptp(np.percentile(v,[5,95])))
if __name__=='__main__':
    print(len(D),list(D.items())[0][1].keys())
    out={}
    for n,d in D.items():
        try: q,pa,U=run(d, 4.7 if not n.startswith('v4_') else 0.)
        except Exception as e: print(n,repr(e)[:100]);continue
        out[n]=w(d['vb']-U)
        print(n,list(map(int,d['pdg'])),'vb %.2f %.2f'%w(d['vb']),'U %.3f %.3f'%out[n],flush=True)
    pickle.dump(out,open(sys.argv[1],'wb'))

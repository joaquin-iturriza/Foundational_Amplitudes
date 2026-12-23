import sys
sys.path.insert(0,'/home/joaquin/work/FA/analysis/loop_r/step30_local')
from slope import *
bad={}
for n,d in D.items():
    q,pa,U=run(d); L=q.shape[1]
    for name,sw in (('beams',[1,0]+list(range(2,L))),('finals',[0,1]+list(range(L-1,1,-1)))):
        e=dict(d,p=q[:,sw].reshape(len(q),-1),pdg=np.array(d['pdg'])[sw])
        if d.get('cc') is not None:
            l=[int(x) for x in d['legs']]; o=sorted(range(len(l)),key=lambda a:sw.index(l[a])); e['cc']=np.asarray(d['cc'])[:,o][:,:,o]; e['legs']=sorted(sw.index(x) for x in l)
        try: x=float(np.abs(run(e)[2]-U).max())
        except Exception as ex: x=repr(ex)[:90]
        if not isinstance(x,float) or x>1e-6: bad[n,name]=x
print(len(bad)); [print(*k,v) for k,v in bad.items()]

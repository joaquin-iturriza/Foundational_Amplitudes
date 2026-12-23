import os,sys,pickle
from lr30_vv import *
C=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','given','step30_pool_sample.pkl')
if not os.path.exists(C):
    import subprocess
    raw=b''
    for k in range(13):
        l=open(f'lr30_q{k}.txt').read().strip().split('\n')[-1]
        raw+=subprocess.run(['xz','-dc'],input=base64.b64decode(l),capture_output=True).stdout
    print(len(raw)); open(os.environ['LR30F'],'wb').write(raw)
    pickle.dump(load(),open(C,'wb'))
D=pickle.load(open(C,'rb'))

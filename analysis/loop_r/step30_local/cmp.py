import pickle,sys;S='/home/joaquin/work/FA/analysis/loop_r/step30_local/'
a,b=pickle.load(open(S+sys.argv[1],'rb')),pickle.load(open(S+sys.argv[2],'rb'))
import numpy as np
q=[k for k in b if abs(b[k][1]/max(a[k][1],1e-9)-1)>.005 and a[k][1]>1e-6]
for k in sorted(q,key=lambda k:b[k][1]/max(a[k][1],1e-9)): print(k,'IQR %.2f->%.2f  5-95 %.2f->%.2f'%(a[k][0],b[k][0],a[k][1],b[k][1]))
print('new nonzero', [k for k in b if a[k][1]<1e-6<b[k][1]]); print('gmean',np.exp(np.mean([np.log(b[k][1]/a[k][1]) for k in q])))

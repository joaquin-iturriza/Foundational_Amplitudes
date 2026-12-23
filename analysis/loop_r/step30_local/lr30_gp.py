import sys,io,contextlib,re,numpy as np,runpy
sys.path[:0]=['/home/joaquin/work/FA','.']
import loop_factor as LF
for g in (1,.3,.1,.03,.01):
    LF.GAP_PAIR=g; sys.argv=['x','-v']; b=io.StringIO()
    with contextlib.redirect_stdout(b): runpy.run_path('lr30_placed3.py',run_name='__main__')
    R=[]
    for l in b.getvalue().split('\n'):
        m=re.match(r'(\S+) (\S+):(\d+):\d:(\d+) dc0 (\S+) d\(c0-U\) (\S+) .*y (\S+)',l)
        if m: R.append((m[2],m[4],abs(float(m[5])),abs(float(m[6])),float(m[7])))
    for nm,sel in (('all',lambda r:True),('gap y<1e-2',lambda r:r[4]<1e-2),('pure gap',lambda r:r[4]<1e-2 and r[0] in('1,0,1,1','0,1,1,1'))):
        a=np.array([r[2:4] for r in R if sel(r) and r[2]<1e4]); print(g,nm,len(a),'median |dc0| %.0f |d(c0-U)| %.1f, share below 10: %.2f, 80%% %.0f'%(*np.median(a,0),(a[:,1]<10).mean(),np.quantile(a[:,1],.8)))

"""loop_r step 30: exploratory reads of U on the local pool sample (../given/step30_pool_sample.pkl): shared helpers"""
import sys,io,base64,numpy as np,os
sys.path[:0]=['/home/joaquin/work/FA','/home/joaquin/work/FA/tools']
F=os.environ.get('LR30F','/tmp/claude-1000/s/791708034371/scratchpad/lr30_sample.txt')
def iqr(v): a,b=np.percentile(v,[25,75]); return b-a
def sij(p,i,j):
    q=p.reshape(len(p),-1,4); d=lambda a,b:a[:,0]*b[:,0]-(a[:,1:]*b[:,1:]).sum(-1)
    return np.abs(2*d(q[:,i],q[:,j]))
CF,CA=4/3,3.; CAS={'q':CF,'g':CA}
def ty(x): a=abs(int(x)); return 'q' if a<6 else 'g' if a==21 else None
def red_cc(C,e,f):
    """reduced Born <T_i.T_j>/B among the hard legs; C casimirs, e eikonal (N,k,k), f_i dipole fractions"""
    k=len(C);N=len(e);M=np.zeros((N,k,k))
    if k==2: M[:,0,1]=M[:,1,0]=-C[0]
    elif k==3:
        for i,j,l in((0,1,2),(0,2,1),(1,2,0)): M[:,i,j]=M[:,j,i]=(C[l]-C[i]-C[j])/2
    else:
        def fill(a,b):
            m=np.zeros((len(a),4,4)); c=-C[0]-a-b
            for (i,j),v in {(0,1):a,(0,2):b,(0,3):c,(2,3):a+(C[0]+C[1]-C[2]-C[3])/2,(1,3):b+(C[0]+C[2]-C[1]-C[3])/2,(1,2):c+(C[0]+C[3]-C[1]-C[2])/2}.items(): m[:,i,j]=m[:,j,i]=v
            return m
        e=e/e.max((1,2),keepdims=True)
        def res(m): W=m*e; D=W.sum((1,2))/2; return W.sum(2)-f*D[:,None]
        z=np.zeros(N);o=np.ones(N);r0=res(fill(z,z));A=np.stack([res(fill(o,z))-r0,res(fill(z,o))-r0],-1)
        sol=-np.einsum('nij,nj->ni',np.linalg.pinv(A,rcond=1e-4),r0)
        M=fill(sol[:,0],sol[:,1])
    return M

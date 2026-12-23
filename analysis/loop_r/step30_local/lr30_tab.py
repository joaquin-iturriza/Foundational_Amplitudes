from lr30_all import *
import warnings; warnings.filterwarnings('ignore')
def row(n,d):
    m=d['vb']; R=m-sum(parts(d,True).values(),np.zeros(len(m)))
    P=parts(d); r=m-sum(P.values(),np.zeros(len(m)))
    return m,R,P,r
if __name__=='__main__':
    only=int(sys.argv[1]) if len(sys.argv)>1 else 5
    f=lambda v:"%7.2f/%7.2f"%(iqr(v),np.percentile(v,95)-np.percentile(v,5))
    G=[]
    for n,d in D.items():
        if len(d['pdg'])!=only: continue
        try: m,R,P,r=row(n,d)
        except Exception as e: print(n,'ERR',repr(e)[:100]); continue
        if iqr(m)<1e-6 or iqr(m-R)<1e-9 and not P: continue
        G.append(iqr(r)/iqr(R))
        print("%-26s %-24s vb%s run%s new%s | %s"%(n[3:-4][:26],list(map(int,d['pdg'])),f(m),f(R),f(r),' '.join('-%s %.2f'%(k,iqr(r+P[k])) for k in P if np.ptp(P[k])>1e-9)))
    print('geo mean iqr new/run',np.exp(np.mean(np.log(np.maximum(G,1e-3)))),len(G))

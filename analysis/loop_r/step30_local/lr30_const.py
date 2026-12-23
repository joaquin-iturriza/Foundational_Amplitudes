from lr30_all import *
LF.SW_Y=1e3
for n,d in D.items():
    if len(d['pdg'])==4:
        P=parts(d); r=d['vb']-sum(P.values(),np.zeros(len(d['vb'])))
        if np.ptp(d['vb'])>1e-6: print(n[3:],np.percentile(r,[5,25,50,75,95]).round(2),end=' ; ')

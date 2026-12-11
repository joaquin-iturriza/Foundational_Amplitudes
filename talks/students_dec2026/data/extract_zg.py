import pdfpaths,json
def series(f,x0,x1,y0,ydec0,ydpp):
    p,m,t=pdfpaths.parse(f)
    out={}
    for pp in p:
        c=pp['G']
        if pp['w']==1.5 and 3<len(pp['pts'])<=20 and c[0]<0.95 and not (c[0]==c[1]==c[2]):
            xs=[10**(2+(x-x0)/((x1-x0)/2)) for x,y in pp['pts']]
            ys=[10**(ydec0+(y-y0)/ydpp) for x,y in pp['pts']]
            out.setdefault(str(tuple(round(v,3) for v in c)),[]).append(list(zip(xs,ys)))
    return out
zg=series('SLOPE_COMPARISON_SAMPLESIZEBIEN1e4EPOCHS_zg_MSE.stream',138.692915,246.606676,88.610211,-9,(143.0-88.610211)/2)
ll=series('lloca_zgggg.stream',138.692915,246.606676,68.53,-5,(121.97-68.53))
json.dump(dict(zg=zg,lloca=ll),open('zg_points.json','w'))
for k,v in zg.items(): print('zg',k,[(round(a),'%.2e'%b) for a,b in v[0]])
for k,v in ll.items(): print('ll',k,[(round(a),'%.2e'%b) for a,b in v[0]])

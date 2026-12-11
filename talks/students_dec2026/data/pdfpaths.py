import re,sys,json
def parse(path):
    t=open(path,'rb').read().decode('latin1')
    toks=re.findall(r'\((?:\\.|[^\\)])*\)|\[[^\]]*\]|/[^\s/\[\]()<>]+|[^\s/\[\]()<>]+',t)
    st=[];G=(0,0,0);g=(0,0,0);w=1;cm=(1,0,0,1,0,0);stack=[];cur=[];paths=[];marks=[];texts=[];tm=[0,0]
    for tk in toks:
        if tk in('m','l'):
            y=float(st[-1]);x=float(st[-2])
            if tk=='m': cur.append([(x,y)])
            else: cur[-1].append((x,y))
            st=[];continue
        if tk=='c':
            x,y=float(st[-2]),float(st[-1]);cur[-1].append((x,y));st=[];continue
        if tk in('S','s','B','f','b','n','f*','B*'):
            for p in cur:
                if tk in('S','s','B','b') and len(p)>=2 and cm==(1,0,0,1,0,0): paths.append(dict(G=G,w=w,pts=p))
            cur=[];st=[];continue
        if tk=='G': G=(float(st[-1]),)*3;st=[];continue
        if tk=='RG': G=tuple(map(float,st[-3:]));st=[];continue
        if tk=='g': g=(float(st[-1]),)*3;st=[];continue
        if tk=='rg': g=tuple(map(float,st[-3:]));st=[];continue
        if tk=='w': w=float(st[-1]);st=[];continue
        if tk=='q': stack.append((G,g,w,cm));st=[];continue
        if tk=='Q':
            if stack: G,g,w,cm=stack.pop()
            st=[];continue
        if tk=='cm': cm=tuple(map(float,st[-6:]));st=[];continue
        if tk=='Do': marks.append(dict(name=st[-1],x=cm[4],y=cm[5],g=g,G=G));st=[];continue
        if tk=='Td': tm=[float(st[-2]),float(st[-1])];st=[];continue
        if tk=='BT': st=[];continue
        if tk=='Tj': texts.append((st[-1],tm));st=[];continue
        st.append(tk)
    return paths,marks,texts
if __name__=='__main__':
    p,m,t=parse(sys.argv[1])
    from collections import Counter
    print('paths by color/width',Counter((pp['G'],pp['w'],len(pp['pts'])) for pp in p).most_common(40))
    print('marks',Counter((mm['name'],mm['g'],mm['G']) for mm in m))

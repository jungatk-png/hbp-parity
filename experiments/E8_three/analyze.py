import csv, math
import numpy as np
from pathlib import Path
def read(name):
    return list(csv.DictReader(Path(name+'.csv').open()))
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def group(data,key,start,n):
    g=sorted([d for d in data if (d['arm'],float(d['R']),float(d['eta']))==key],key=lambda d:int(d['seed']))
    assert [int(d['seed']) for d in g]==list(range(start,start+n))
    return g
stats=[];grid=[];paired=[]
for bits in [8,10]:
    p=read(str(bits)+'pilot')
    t=read(str(bits)+'test')
    scores={}
    for r in [.3,1,3,10,600]:
        for e in [.1,.3,.7]:
            key=('BP',r,e)
            g=group(p,key,46000,10)
            h=sum(int(d['success']) for d in g)
            m=sum(int(d['epochs']) for d in g)/10
            grid.append(dict(bits=bits,R=r,LR=e,hits=h,mean=m))
            scores[key]=(-h,m,r,e)
    a=min(list(scores)[:3],key=scores.get)
    b=min(scores,key=scores.get)
    results={}
    for label,key in zip('ABC',[a,b,('HBP',600,.7)]):
        g=group(t,key,48000,100)
        assert all((float(d['frozen'])<.1)==bool(int(d['success'])) for d in g)
        n=np.array([int(d['epochs']) for d in g])
        s=np.array([bool(int(d['success'])) for d in g])
        assert (n[~s]==30000).all()
        results[label]=(n,s)
        stats.append(dict(bits=bits,group=label,arm=key[0],R=key[1],LR=key[2],hits10000=sum(s&(n<=10000)),hits30000=sum(s),mean=n.mean(),median=np.median(n),success_mean=round(n[s].mean(),2) if s.any() else ''))
    for i,j in ['CA','BA','CB']:
        x,u=results[i];y,v=results[j]
        b=int(sum(u&~v));c=int(sum(v&~u));z=b+c
        prob=min(1,2*sum(math.comb(z,k) for k in range(min(b,c)+1))/2**z)
        diff=x-y
        ci=np.percentile(np.random.default_rng(970).choice(diff,(10000,100)).mean(axis=1),[2.5,97.5])
        paired.append(dict(bits=bits,contrast=i+'-'+j,first_only=b,second_only=c,both=sum(u&v),neither=sum(~u&~v),exact_p=prob,mean_diff=diff.mean(),low=round(ci[0],2),high=round(ci[1],2)))
save('summary',stats);save('paired',paired);save('grid',grid)

import csv,math,numpy as np
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
def rows(file):
    return list(csv.DictReader(file.open()))
def export(name,r):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]))
        w.writeheader();w.writerows(r)
def wilson(s,n):
    z=1.959964;p=s/n
    a=p+z*z/(2*n);b=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [round(100*t/(1+z*z/n),1) for t in (a-b,a+b)]
def mcnemar(b,c):
    n=b+c
    return min(1,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n)
def compare(a,b):
    assert list(a)==list(b)
    r={}
    for key in ('success','verified','perfect'):
        x,y=[np.array([int(d[key]) for d in group.values()]) for group in (a,b)]
        gain=int(sum(y>x));loss=int(sum(y<x))
        r.update({key+'_gain':gain,key+'_loss':loss,key+'_p':mcnemar(gain,loss)})
    x,y=[np.array([int(d['epochs']) for d in g.values()]) for g in (a,b)]
    diff=y-x
    bounds=np.percentile(np.random.default_rng(970).choice(diff,(10000,len(x))).mean(1),[2.5,97.5])
    return dict(**r,earlier=int(sum(y<x)),later=int(sum(y>x)),mean_delta=round(diff.mean(),1),lo=round(bounds[0],1),hi=round(bounds[1],1))
def main():
    ss=[];pp=[]
    for f in sorted(D.glob('E*/*.csv')):
        if f.stem=='pilot':continue
        name=f.parent.name[:2] if f.stem=='runs' else f.stem
        groups=defaultdict(lambda:defaultdict(dict))
        for d in rows(f):
            d['perfect']=int(d['correct'])==256
            groups[int(d['start'])][d['arm']][d['seed']]=d
        for k,group in groups.items():
            for arm,rr in group.items():
                r=list(rr.values());n=len(r)
                s,v,p=[sum(int(d[key]) for d in r) for key in ('success','verified','perfect')]
                ep=[int(d['epochs']) for d in r]
                q=np.percentile(ep,[25,50,75]);l,h=wilson(s,n)
                row=dict(exp=name,k=k,arm=arm,n=n,success=s,low=l,high=h,verified=v,perfect=p,q1=q[0],median=q[1],q3=q[2],mean=round(np.mean(ep),2),up=sum(float(d['post'])>float(d['pre']) for d in r) if k else '')
                ss.append(row)
                print(*row.values())
            for base in (['1','0.5'] if k else [next(iter(group))]):
                for arm in group:
                    if arm!=base:pp.append(dict(exp=name,k=k,ref=base,arm=arm,**compare(group[base],group[arm])))
    export('summary.csv',ss);export('paired.csv',pp)
if __name__=='__main__':main()


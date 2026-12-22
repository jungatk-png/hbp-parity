import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import time,csv,sys,math
from numba import njit
import numpy as np
import hbp
D=Path(__file__).resolve().parent
bits=int(sys.argv[1])
assert bits in (8,10)
X,Y=hbp.dataset(bits)
assert X.shape==(2**bits,bits+1) and all(i.bit_count()%2==y for i,y in enumerate(Y))
@njit(nogil=True,cache=True)
def evaluate(x,y,w,v):
    s=0.
    for i in range(len(x)):
        z=-v[0]
        for j in range(w.shape[1]):
            a=np.float32(0)
            for k in range(w.shape[0]):
                a+=x[i,k]*w[k,j]
            z+=hbp._activation(a)*v[j+1]
        diff=np.float64(y[i])-np.float64(hbp._activation(z))
        s+=.5*diff*diff
        if s>=.1:return False

    return True
@njit(nogil=True,cache=True)
def train(x,y,w,v,b,a,eta,hop,pilot,limit):
    first=0
    hops=0
    for t in range(1,limit+1):
        z=hbp._online(x,y,w,v,b,a,eta,np.float32(.8),np.float32(-1),np.float32(0))
        if first==0 and z<.1:first=t
        ok=evaluate(x,y,w,v)
        if (first and pilot) or (ok and not pilot) or t==limit:
            return t,ok,z,first,hops
        if hop and z>.3:
            f=1
            if (t<60 and t%10==9) or (60<t<500 and t%100==99): f=2
            if t>500 and t%300==299:f=3
            if f!=1:
                w/=np.float32(f)
                v/=np.float32(f)
                hops+=1
def trial(seed,arm,r,lr,pilot,limit=30000):
    m=hbp.Network(bits,np.random.default_rng(seed),hidden=16,eta=lr,weight=r,max_err=.1,schedule=8)
    t,ok,z,first,hops=train(X,Y,m.w1,m.w2,m.dw1,m.dw2,np.float32(lr),arm=='HBP',pilot,limit)
    y=m.predict(X)
    f=float(np.sum((Y-y)**2,dtype=float)/2)
    c=int(np.sum((y>=.5)==Y))
    assert np.isfinite(z) and np.isfinite(f) and ok==(f<.1) and (not ok or c==2**bits)
    return dict(seed=seed,arm=arm,R=r,eta=lr,epochs=t,success=int(bool(first) if pilot else ok),frozen=f,correct=c,online=z,first_online=first,hops=hops)
def batch(pool,jobs,name):
    file=D/(str(bits)+name+'.csv')
    rows=list(csv.DictReader(file.open())) if file.exists() else []
    done={(int(d['seed']),d['arm'],float(d['R']),float(d['eta'])) for d in rows}
    todo=[pool.submit(trial,*j,name.startswith('pilot')) for j in jobs if j not in done]
    with file.open('a',newline='') as fp:
        writer=None
        for job in as_completed(todo):
            d=job.result()
            if not writer:
                writer=csv.DictWriter(fp,fieldnames=d)
                if not rows:writer.writeheader()
            writer.writerow(d);fp.flush()
            rows.append(d)
            if len(rows)%20==0:print(name,len(rows),round(time.perf_counter()-start,1),flush=True)
    assert len(rows)==len(jobs)
    return list(csv.DictReader(file.open()))
if __name__=='__main__':
    start=time.perf_counter()
    trial(1,'BP',.3,.3,True,100)
    with ThreadPoolExecutor(int(os.getenv('WORKERS','12'))) as pool:
        pairs=[(r,l) for r in (.3,1.,3.,10.,600.) for l in (.1,.3,.7)]
        p=batch(pool,[(s,'BP',r,l) for s in range(46000,46010) for r,l in pairs],'pilot')
        def score(pair):
            g=[d for d in p if (float(d['R']),float(d['eta']))==pair]
            assert len(g)==10
            return (-sum(int(d['success']) for d in g),sum(int(d['epochs']) for d in g))
        a=min(pairs[:3],key=score)
        b=min(pairs,key=score)
        print(bits,a,b,flush=True)
        configs=list(dict.fromkeys([('BP',*a),('BP',*b),('HBP',600.,.7)]))
        batch(pool,[(s,*config) for s in range(48000,48100) for config in configs],'test')

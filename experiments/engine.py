"""Experiment runner. Use Python from the repository root."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import hbp, numpy as np, csv, copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from numba import njit
X,Y=hbp.dataset(8)
seeds=range(41000,41100)
def network(seed,R=600.,eta=.7,width=16):
    return hbp.Network(8,np.random.default_rng(seed),weight=float(R),hidden=width,eta=float(eta),max_err=.1)
@njit(nogil=True,cache=True)
def loop(x,y,w,v,dw,dv,eta,start,stop,policy,decay):
    hist=np.zeros(stop-start,np.float32)
    events=np.zeros(stop-start,np.int8)
    for i in range(len(hist)):
        k=start+i+1
        z=hbp._online(x,y,w,v,dw,dv,eta,np.float32(.8),np.float32(-1),np.float32(0))
        hist[i]=z
        if z<.1 or k==stop:
            return hist[:i+1],events[:i+1]
        if policy and z>.3:
            f=1
            if (k<60 and k%10==9) or (60<k<500 and k%100==99): f=2
            if k>500 and k%300==299: f=3
            if f!=1:
                if policy==2 and i>=200 and 1-z/hist[i-200]>=.05:
                    events[i]=-1
                else:
                    w/=np.float32(f)
                    v/=np.float32(f)
                    events[i]=f
        if decay and i<100:
            w*=np.float32(.5**.01)
            v*=np.float32(.5**.01)
def train(m,start=0,stop=10000,policy=0,decay=False):
    return loop(X,Y,m.w1,m.w2,m.dw1,m.dw2,np.float32(m.eta),start,stop,policy,decay)
def frozen(m):
    y=m.predict(X)
    return float(.5*np.sum((y-Y)**2,dtype=float)),int(np.sum((y>=.5)==Y))
def result(seed,arm,m,h,ev,start=0,**kw):
    loss,correct=frozen(m)
    assert np.isfinite(h).all() and np.isfinite(loss)
    return dict(seed=seed,arm=arm,start=start,epochs=start+len(h),online=h[-1],success=int(h[-1]<.1),
                frozen=loss,verified=int(loss<.1),correct=correct,hops=int(sum(ev>0)),skips=int(sum(ev<0)),**kw)
def write(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def run(fn,jobs,path):
    train(network(1),stop=2)
    with ThreadPoolExecutor(int(os.getenv('WORKERS','10'))) as pool:
        rows=[r for part in pool.map(fn,jobs) for r in part]
    write(path,rows)
    print(path,len(rows),flush=True)
    return rows
def full(seed,arm,R,eta,policy,width=16,save=None):
    m=network(seed,R,eta,width)
    h,e=train(m,policy=policy)
    if save:np.savez(save,online=h,event=e)
    return result(seed,arm,m,h,e,eta=eta,R=R,width=width)


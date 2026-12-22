"""Sensitivity analysis added after inspecting the online stopping results."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from engine import *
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
def repeat(x,y,w,v,dw,dv,eta,hop):
    for k in range(1,10001):
        z=hbp._online(x,y,w,v,dw,dv,eta,np.float32(.8),np.float32(-1),np.float32(0))
        if evaluate(x,y,w,v):return k,True,z
        if hop and z>.3 and k<10000:
            f=1
            if (k<60 and k%10==9) or (60<k<500 and k%100==99):f=2
            if k>500 and k%300==299:f=3
            if f!=1:
                w/=np.float32(f)
                v/=np.float32(f)
    return 10000,False,z
def job(seed):
    rows=[]
    for a,r,lr,p in [('BP',3.,.3,False),('Hop',10.,.7,True)]:
        m=network(seed,r,lr)
        n,ok,z=repeat(X,Y,m.w1,m.w2,m.dw1,m.dw2,np.float32(lr),p)
        f,c=frozen(m)
        assert ok==(f<.1)
        rows.append(dict(seed=seed,arm=a,start=0,epochs=n,online=z,success=int(ok),frozen=f,verified=int(ok),correct=c))
    return rows
if __name__=='__main__':run(job,range(44000,44100),D/'runs.csv')


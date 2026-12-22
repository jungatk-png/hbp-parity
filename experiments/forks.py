from engine import *
def fork(seed,arms):
    rows=[]
    for k in (59,199):
        m=network(seed)
        h,ev=train(m,stop=k,policy=1)
        if len(h)!=k or h[-1]<=.3:continue
        before,acc=frozen(m)
        v=np.r_[m.w1.ravel(),m.w2].astype(float)
        norm=np.linalg.norm(v)
        rng=np.random.default_rng([seed,k,33])
        direction=rng.normal(size=len(v))
        step=direction/np.linalg.norm(direction)*norm*.5
        for arm in arms:
            b=copy.deepcopy(m)
            if arm in ('move','reset'):
                u=step+v if arm=='move' else step
                b.w1[:]=u[:m.w1.size].reshape(m.w1.shape)
                b.w2[:]=u[m.w1.size:]
            elif arm!='gradual':
                if arm=='third':
                    b.w1/=3.;b.w2/=3.
                else:
                    b.w1*=float(arm);b.w2*=float(arm)
            u=np.r_[b.w1.ravel(),b.w2].astype(float)
            post,acc2=frozen(b)
            hist,events=train(b,start=k,decay=arm=='gradual')
            rows.append(result(seed,arm,b,hist,events,k,pre=before,post=post,pre_acc=acc,post_acc=acc2,
                         norm=norm,norm_ratio=np.linalg.norm(u)/norm,step_ratio=np.linalg.norm(u-v)/norm,
                         after100=hist[min(len(hist),100)-1],prior=h[-1]))
    return rows


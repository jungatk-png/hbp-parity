from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from engine import *
def pilot(job):
    seed,p,r,lr=job
    return [full(seed,['BP','Hop'][p],r,lr,p)]
def test(seed):
    return [full(seed,a,r,lr,i) for i,(a,r,lr) in enumerate(chosen)]
def adaptive(seed):
    return [full(seed,a,600,.05,p,128) for a,p in [('HBP',1),('AHBP',2)]]
if __name__=='__main__':
    configs=[(r,e) for r in (.3,1.,3.,10.,600.) for e in (.1,.3,.7)]
    rows=run(pilot,[(s,p,r,e) for p in (0,1) for r,e in configs for s in range(43000,43010)],D/'pilot.csv')
    chosen=[]
    for a in ('BP','Hop'):
        def score(z):
            group=[x for x in rows if x['arm']==a and (x['R'],x['eta'])==z]
            return (-sum(x['success'] for x in group),sum(x['epochs'] for x in group))
        chosen.append((a,*min(configs,key=score)))
    print(chosen,flush=True)
    run(test,range(44000,44100),D/'selected.csv')
    run(adaptive,range(45000,45100),D/'adaptive.csv')


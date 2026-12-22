from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from engine import *
def job(seed):
    return [full(seed,a,r,.7,p,save=D/f'{seed}_{a}.npz') for a,r,p in
            [('CBP',.3,0),('SmallHop',.3,1),('LargeBP',600,0),('HBP',600,1)]]
if __name__=='__main__':run(job,seeds,D/'runs.csv')


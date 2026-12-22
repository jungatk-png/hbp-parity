from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from forks import *
def job(seed):
    return fork(seed,['1','0.99','0.95','0.9','0.75','0.5','third','0.1'])
if __name__=='__main__':run(job,range(42000,42100),D/'runs.csv')


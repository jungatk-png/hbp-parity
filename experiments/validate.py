"""Cross-check independent generator and produce the first eligible E2 example."""
from engine import *
from stats import rows
from importlib import import_module
D=Path(__file__).resolve().parent
for a,r,p in [('CBP',.3,0),('SmallHop',.3,1),('LargeBP',600.,0),('HBP',600.,1)]:
    m=network(41000,r)
    if not p:m.factors={1:1,2:1,3:1}
    g=np.array([z for k,z in m.train((X,Y),10000)])
    assert np.array_equal(g,np.load(D/f'E1_factorial/41000_{a}.npz')['online'])
e2=rows(D/'E2_scale/runs.csv')
m=network(42000)
for k,z in m.train((X,Y),199):
    if k==199:break
series=[]
for arm in ('1','third','0.1'):
    b=copy.deepcopy(m)
    if arm=='third':
        b.w1/=3.;b.w2/=3.
    if arm=='0.1':
        b.w1*=.1;b.w2*=.1
    f,c=frozen(b)
    series.append(dict(arm=arm,k=199,frozen=f,correct=c))
    for k in range(200,10001):
        z=b.epoch(X,Y)
        if k<=360:
            f,c=frozen(b)
            series.append(dict(arm=arm,k=k,frozen=f,correct=c))
        if z<.1:break
    row=next(r for r in e2 if (r['seed'],r['start'],r['arm'])==('42000','199',arm))
    assert int(row['epochs'])==k and float(row['frozen'])==frozen(b)[0]
write(D.parent/'example.csv',series)
def common(r):return (r['seed'],r['start'],r['arm'])
overlap={common(r):r for r in e2 if r['arm'] in ('1','0.5')}
e3=rows(D/'E3_controls/runs.csv')
assert {common(r):r for r in e3 if r['arm'] in ('1','0.5')}==overlap
for r in e3:
    if r['arm']=='move':assert abs(float(r['step_ratio'])-.5)<1e-6
    if r['arm']=='reset':assert abs(float(r['norm_ratio'])-.5)<1e-6
for file,n in [('E1_factorial/runs',400),('E2_scale/runs',1584),('E3_controls/runs',990),('E4_replication/pilot',300),('E4_replication/selected',200),('E4_replication/adaptive',200),('E5_frozen/runs',200)]:
    assert len(rows(D/(file+'.csv')))==n
print('Reference trajectories, forks, norms and row counts OK')


from pathlib import Path
import csv,collections
root=Path(__file__).resolve().parent
d=collections.defaultdict(dict)
for r in csv.DictReader((root/'E2_scale/runs.csv').open()):
 if r['start']=='199':
  assert r['arm'] not in d[r['seed']]
  d[r['seed']][r['arm']]=r
assert len(d)==98 and all(len(x)==8 and len({v['pre'] for v in x.values()})==1 for x in d.values())
with (root/'E2_199_by_seed.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['seed','keep_F_pass','number_of_contractions_passing_F','retained_fractions_passing_F','keep_online_hit','number_of_contractions_hitting_online'])
 for seed,x in sorted(d.items()):
  for r in x.values():assert int(r['verified'])==(float(r['frozen'])<.1)
  good=[a for a,v in x.items() if a!='1' and int(v['verified'])]
  w.writerow([seed,x['1']['verified'],len(good),' '.join(good),x['1']['success'],sum(int(v['success']) for a,v in x.items() if a!='1')])
for k in ['verified','success']:
 print(k,collections.Counter((int(x['1'][k]),min(2,sum(int(v[k]) for a,v in x.items() if a!='1'))) for x in d.values()))


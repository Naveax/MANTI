import csv,json
from collections import defaultdict
files=['train.csv','holdout1.csv','holdout2.csv']
data=[]
for f in files:
 d=defaultdict(dict)
 for r in csv.DictReader(open(f)):
  key=tuple(int(r[k]) for k in ('profile','shape','edits'));mode=tuple(int(r[k]) for k in ('type','threads','cutoff'));d[key][mode]=float(r['ns'])
 data.append(d)
rows=[]
for k,d in sorted(data[0].items()):
 best=min((m for m in d if m[0]==1),key=d.get);base=min((m for m in d if m[0]==0),key=d.get)
 ratios=[min(v for m,v in f[k].items() if m[0]==0)/f[k][best] for f in data]
 par=[f[k][(1,1,64)]/f[k][best] for f in data]
 accept=min(ratios)>=1.05
 rows.append({'profile':k[0],'shape':k[1],'edits':k[2],'hybrid':best,'gmp':base,'speedup':ratios,'parallel_speedup':par,'accepted':accept,'selected':best if accept else base,'holdout2_ns':data[2][k][best],'holdout2_gmp_best_ns':min(v for m,v in data[2][k].items() if m[0]==0)})
# backend remains fixed for a graph lifetime; require full and all update profiles to pass before hybrid.
policies=[]
for p in range(4):
 for s in range(3):
  r=[x for x in rows if x['profile']==p and x['shape']==s];full=r[0];assert full['edits']==-1
  accepted=all(x['accepted'] for x in r);mode=full['hybrid'] if accepted else full['gmp'];policies.append({'profile':p,'shape':s,'mode':mode,'accepted_hybrid':accepted})
  print(p,s,'full',full['hybrid'],[round(v,2) for v in full['speedup']], 'par', [round(v,2) for v in full['parallel_speedup']], 'updates',[round(min(x['speedup']),2) for x in r[1:]],'accepted',accepted)
summary={'full_accepted':sum(x['accepted'] for x in rows if x['edits']==-1),'update_accepted':sum(x['accepted'] for x in rows if x['edits']!=-1),'policies_hybrid':sum(x['accepted_hybrid'] for x in policies),'training_candidates':sum(len(x) for x in data[0].values()),'benchmark_comparisons':sum(int(r['comparisons']) for f in files for r in csv.DictReader(open(f))),'rows':rows,'policies':policies};json.dump(summary,open('policy_results.json','w'),indent=2);print({k:v for k,v in summary.items() if k not in ('rows','policies')})
with open('profile34.hpp','w') as f:
 f.write('#pragma once\n#include "adaptive34.hpp"\nnamespace u34 {\n// Offline measured profiles. Caller must attest matching workload and CPU.\ninline Mode measured_mode(int p,int s){if(p<0||p>3||s<0||s>2)return {};static constexpr Mode m[4][3]={\n')
 for i in range(4):f.write('{'+','.join('{'+','.join(map(str,x['mode']))+'}' for x in policies if x['profile']==i)+'},\n')
 f.write('};return m[p][s];}\n}\n')

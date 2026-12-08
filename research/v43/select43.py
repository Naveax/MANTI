import csv,json
from pathlib import Path
root=Path(__file__).parent
rows=[]
for seed in (4304,4305,4306):
 with (root/f'bench{seed}.csv').open() as f:
  rows.append({(int(r['bits']),int(r['n']),int(r['depth']),int(r['pattern'])):r for r in csv.DictReader(f)})
assert set(rows[0])==set(rows[1])==set(rows[2])
profiles=[]
for b,n,d in sorted({k[:3] for k in rows[0]}):
 # Freeze candidates on training; require each holdout to meet same margin on both changing patterns.
 scores=[min(float(r[b,n,d,p]['gmp_incremental_us'])/float(r[b,n,d,p]['v42_incremental_us']) for p in (1,2)) for r in rows]
 profiles.append(dict(bits=b,n=n,depth=d,scores=scores,accepted=min(scores)>=1.05))
(root/'policy43.json').write_text(json.dumps(profiles,indent=2)+'\n')
accepted=[p for p in profiles if p['accepted']]
(root/'profiles43.hpp').write_text('#pragma once\n#include <cstddef>\nnamespace u43 { struct Accepted43 {unsigned b; size_t n; unsigned d;};\ninline constexpr Accepted43 accepted43[]={\n'+''.join('{%d,%d,%d},\n'%(p['bits'],p['n'],p['depth']) for p in accepted)+'};\n}\n')
print('accepted',len(accepted),'/',len(profiles),'training',sum(p['scores'][0]>=1.05 for p in profiles))

import csv,math,json,itertools
from pathlib import Path
D=[]
for seed in (4901,4902,4903):
 rows=list(csv.DictReader(open(f'bench{seed}.csv')));assert len(rows)==1088
 D.append({tuple(int(r[k]) for k in ('profile','n','edits','mode','factor','threads')):float(r['us']) for r in rows});assert len(D[-1])==1088
profiles=sorted({k[:3] for k in D[0]}); base=lambda d,p:min(v for k,v in d.items() if k[:3]==p and k[3]<7)
selected=[]
for p in profiles:
 k=min((k for k in D[0] if k[:3]==p and k[3]>=7),key=D[0].get); ratios=[base(d,p)/d[k] for d in D];parallel=[d[(*k[:5],1)]/d[k] for d in D];selected.append(dict(profile=p,config=k[3:],ratio=ratios,parallel=parallel,accept=min(ratios)>=1.05))
# Fixed cell size, fixed maximum thread count, movement-count threshold, all frames on one persistent state.
pol=[]
for scene,n in sorted({p[:2] for p in profiles}):
 ms=[1,8,n//4,n]; candidates=list(itertools.product((1,2,4),(1,2,3,4),(*ms,n+1)))
 def ratios(d,c):
  fac,nt,cut=c
  return [base(d,(scene,n,m))/d[(scene,n,m,8 if m>=cut else 7,fac,nt)] for m in ms]
 c=max(candidates,key=lambda c:sum(math.log(v) for v in ratios(D[0],c)))
 rr=[ratios(d,c) for d in D];pol.append(dict(scene=scene,n=n,factor=c[0],threads=c[1],cutoff=c[2],ratios=rr,accept=min(map(min,rr))>=1.05))
print('accepted',sum(x['accept'] for x in selected),'of',len(selected),'max',max(min(x['ratio']) for x in selected),'parallel max selected',max(min(x['parallel']) for x in selected))
print('joint accepted',sum(x['accept'] for x in pol),'of',len(pol))
for x in pol:print(x['scene'],x['n'],x['factor'],x['threads'],x['cutoff'],x['accept'],[round(min(v),3) for v in zip(*x['ratios'])])
for x in sorted(selected,key=lambda x:min(x['ratio']),reverse=True)[:8]:print(x)
Path('policy49.json').write_text(json.dumps(dict(individual=selected,joint=pol),indent=2))
with open('profiles49.hpp','w') as f:
 f.write('#pragma once\n#include "lattice49.hpp"\n#include <optional>\nnamespace u49 {\n// Opt-in only for matching measured scene, radius, stiffness, CPU and workload.\ninline std::optional<Config> measured_config(int scene,S n){\n')
 for x in pol:
  if x['accept']:f.write(f" if(scene=={x['scene']}&&n=={x['n']})return Config{{{x['threads']},{x['factor']},{x['cutoff']}}};\n")
 f.write(' return std::nullopt;\n}\n// Fixed-workload profile; recreate/reset when factor changes.\ninline std::optional<Config> measured_fixed(int scene,S n,S edits){\n')
 for x in selected:
  if x['accept']:
   sc,n,m=x['profile'];mode,fac,nt=x['config'];cut='1' if mode==8 else 'SIZE_MAX'
   f.write(f' if(scene=={sc}&&n=={n}&&edits=={m})return Config{{{nt},{fac},{cut}}};\n')
 f.write(' return std::nullopt;\n}\n}\n')

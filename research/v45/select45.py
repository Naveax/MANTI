import csv,json
from pathlib import Path
D=[]
for s in (4502,4503,4504):
 d={}
 for r in csv.DictReader(open(f'bench{s}.csv')):
  k=tuple(int(r[x]) for x in ('profile','count','update'))
  d.setdefault(k,{})[(r['backend'],int(r['threads']))]=int(r['ns'])
 assert len(d)==27 and all(len(v)==8 for v in d.values());D.append(d)
rows=[]; selected=[]
for p in range(3):
 for n in (64,512,4096):
  ks=[(p,n,u) for u in (0,1)]
  # Only training seed determines candidate. Maximize worst ratio against best GMP.
  def score(d,c):return min(min(d[k]['gmp',t] for t in range(1,5))/d[k][c] for k in ks)
  c=max((('compact',t) for t in range(1,5)),key=lambda c:score(D[0],c))
  ratios=[score(d,c) for d in D]; ok=min(ratios)>=1.05
  rows.append(dict(profile=p,count=n,backend=c[0],threads=c[1],ratios=ratios,accepted=ok))
  if ok:selected.append((p,n,c[1]))
Path('policy45.json').write_text(json.dumps(rows,indent=2)+'\n')
Path('profiles45.hpp').write_text('#pragma once\n#include <array>\nnamespace u45 {\ninline constexpr std::array<std::array<unsigned,3>,'+str(len(selected))+'> profiles45 = {{'+','.join('{'+','.join(map(str,r))+'}' for r in selected)+'}};\n}\n')
print(json.dumps(rows,indent=2))
# one configuration on each scenario, speedup versus fastest same-representation serial; not automatic acceptance
print('max compact parallel vs compact serial (three-seed min)',max(min(d[k]['compact',1]/d[k]['compact',t] for d in D) for k in D[0] if k[2]!=2 for t in range(2,5)))

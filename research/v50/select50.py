import csv,json
from pathlib import Path
seeds=(5001,5002,5003)
keys=('scene','n','mode','factor','threads','threshold')
D=[]
for s in seeds:
 with open(f'bench{s}.csv') as f:
  d={tuple(int(r[k]) for k in keys):{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)}
 assert len(d)==1728
 D.append(d)
results=[]
for scene in range(4):
 for n in (256,1024):
  base=[min(v['us'] for k,v in d.items() if k[:3]==(scene,n,0)) for d in D]
  for mode in (1,2,3):
   key=min((k for k in D[0] if k[:3]==(scene,n,mode)),key=lambda k:D[0][k]['us'])
   ratios=[b/d[key]['us'] for b,d in zip(base,D)]
   results.append(dict(scene=scene,n=n,mode=mode,factor=key[3],threads=key[4],threshold=key[5],ratios=ratios,accepted=min(ratios)>=1.05,baseline_us=base,selected_us=[d[key]['us'] for d in D],bytes=[int(d[key]['bytes']) for d in D]))
Path('policy50.json').write_text(json.dumps(results,indent=2))
with open('profiles50.hpp','w') as f:
 f.write('#pragma once\n#include "persistent50.hpp"\n#include <optional>\nnamespace u50 {\n// Opt-in for matching CPU, scene, exact lattice and mixed trace. Mode 1=rational in/out, 2=native in/rational out, 3=native in/out.\ninline std::optional<Config> measured(int scene,S n,int mode){\n')
 for r in results:
  if r['accepted']: f.write(' if(scene==%d&&n==%d&&mode==%d)return Config{%d,%d,%d,64};\n'%(r['scene'],r['n'],r['mode'],r['threads'],r['factor'],r['threshold']))
 f.write(' return std::nullopt;\n}\n}\n')
for mode in (1,2,3):
 r=[r for r in results if r['mode']==mode];print(mode,sum(x['accepted'] for x in r),max(min(x['ratios']) for x in r))
print('comparisons',int(sum(v['comparisons'] for d in D for v in d.values())))

import csv,json
from pathlib import Path
p=Path(__file__).parent
profiles=json.loads((p/'policy43.json').read_text()); scores={}
for seed in (4311,4312):
 for x in csv.DictReader((p/f'public{seed}.csv').open()):
  k=tuple(int(x[z]) for z in ('bits','n','depth'));scores.setdefault(k,[]).append(float(x['reference_us'])/float(x['auto_us']))
for r in profiles:
 if r['accepted']:
  a=scores[r['bits'],r['n'],r['depth']];assert len(a)==4;r['public_scores']=a;r['accepted']=min(a)>=1.05
accepted=[r for r in profiles if r['accepted']]
(p/'policy43_final.json').write_text(json.dumps(profiles,indent=2)+'\n')
(p/'profiles43.hpp').write_text('#pragma once\n#include <cstddef>\nnamespace u43 { struct Accepted43 {unsigned b; size_t n; unsigned d;};\ninline constexpr Accepted43 accepted43[]={\n'+''.join('{%d,%d,%d},\n'%(r['bits'],r['n'],r['depth']) for r in accepted)+'};\n}\n')
print(len(accepted))

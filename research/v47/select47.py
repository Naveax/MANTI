import csv,collections,json
from pathlib import Path
sets=[]
for seed in (4702,4703,4704):
 g=collections.defaultdict(dict)
 for r in csv.DictReader(open(f'bench{seed}.csv')):
  key=tuple(int(r[k]) for k in ('profile','n','edits')); m=(int(r['mode']),int(r['factor']));g[key][m]=r
 assert len(g)==32 and all(len(v)==7 for v in g.values())
 sets.append(g)
rows=[]
for key,values in sorted(sets[0].items()):
 choice=min((m for m in values if m[0]==5),key=lambda m:float(values[m]['us']))
 ratios=[min(float(v['us']) for m,v in g[key].items() if m[0]<5)/float(g[key][choice]['us']) for g in sets]
 row=dict(profile=key[0],n=key[1],edits=key[2],factor=choice[1],min_speed=min(ratios),accepted=min(ratios)>=1.05,ratios=ratios,train_candidates=int(values[choice]['candidates']),train_us=float(values[choice]['us']),train_best_full_us=min(float(v['us']) for m,v in values.items() if m[0]<5),inline_bytes=int(values[choice]['bytes']))
 rows.append(row)
Path('policy47.json').write_text(json.dumps(rows,indent=2))
accepted=[r for r in rows if r['accepted']]
print('accepted',len(accepted),'of',len(rows));print('best',max(accepted,key=lambda r:r['min_speed']))
for r in rows: print(r['profile'],r['n'],r['edits'],r['factor'],round(r['min_speed'],3),r['accepted'])
print('comparisons',sum(int(r['comparisons']) for g in sets for v in g.values() for r in v.values()))
Path('profiles47.hpp').write_text('#pragma once\n#include <cstddef>\nnamespace u47 {\n// Explicit measured-profile opt-in. Zero means recommend stateless V46.\ninline unsigned measured_factor(unsigned profile,std::size_t n,std::size_t edits){\n'+''.join(f' if(profile=={r["profile"]} && n=={r["n"]} && edits=={r["edits"]}) return {r["factor"]};\n' for r in accepted)+' return 0;\n}\n}\n')

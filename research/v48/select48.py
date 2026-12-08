import csv,json,itertools
D=[]
for s in (4802,4803,4804):
 rows=list(csv.DictReader(open(f'bench{s}.csv'))); assert len(rows)==320
 D.append({tuple(int(r[k]) for k in ('profile','n','edits','mode','factor')):r for r in rows})
keys=sorted(set(k[:3] for k in D[0])); out=[]
for k in keys:
 def best(d,modes):return min(float(v['us']) for j,v in d.items() if j[:3]==k and j[3] in modes)
 j=min((j for j in D[0] if j[:3]==k and j[3]==6),key=lambda j:float(D[0][j]['us']))
 ratios=[best(d,range(1,6))/float(d[j]['us']) for d in D]
 seq=[best(d,[5])/float(d[j]['us']) for d in D]
 reductions=[1-int(d[j]['candidates'])/max(1,int(d[(*k,5,j[4])]['candidates'])) for d in D]
 out.append(dict(profile=k[0],n=k[1],edits=k[2],factor=j[4],ratios=ratios,min_speed=min(ratios),seq_min=min(seq),accepted=min(ratios)>=1.05,train_us=float(D[0][j]['us']),train_best_prior=best(D[0],range(1,6)),candidate_reduction=reductions,bytes=int(D[0][j]['bytes'])))
json.dump(out,open('policy48.json','w'),indent=2)
print('accepted',sum(x['accepted'] for x in out),'/',len(out));print('comparisons',sum(int(v['comparisons']) for d in D for v in d.values()))
for x in out:print(x['profile'],x['n'],x['edits'],x['factor'],round(x['min_speed'],3),round(x['seq_min'],3),x['accepted'],round(min(x['candidate_reduction'])*100,2))
print('best accepted',max((x for x in out if x['accepted']),key=lambda x:x['min_speed'],default=None))
print('best seq',max(out,key=lambda x:x['seq_min']))
with open('profiles48.hpp','w') as f:
 f.write('#pragma once\n#include <cstddef>\nnamespace u48 {\n// Explicit opt-in for measured profiles; zero means use existing engine.\ninline unsigned batch_factor(unsigned profile,std::size_t n,std::size_t edits){\n')
 for x in out:
  if x['accepted']:f.write(f" if(profile=={x['profile']} && n=={x['n']} && edits=={x['edits']}) return {x['factor']};\n")
 f.write(' return 0;\n}\n}\n')

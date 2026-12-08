import csv,json
p=json.load(open('policy.json')); rows=[]
for seed in (47,48,49):
 with open(f'simd{seed}.csv') as f:rows.append({tuple(r[k] for k in ('b','n','depth','w','mode')):r for r in csv.DictReader(f)})
for label,field in [('resident','packed_us'),('end_to_end','full_us')]:
 for r in p[label]:
  k=tuple(str(r[k]) for k in ('b','n','depth','width','mode')); a=[s[k] for s in rows];r['strong_speeds']=[float(x['base_us'])/float(x[field]) for x in a];r['strong_accepted']=r['accepted'] and min(r['strong_speeds'])>=1.05
 ok=[r for r in p[label] if r['strong_accepted']];print(label,len(ok),'of',len(p[label]));print(sorted(ok,key=lambda r:min(r['strong_speeds']),reverse=True)[:5])
json.dump(p,open('policy_final.json','w'),indent=2)

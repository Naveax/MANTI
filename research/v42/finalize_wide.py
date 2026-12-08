import csv,json
p=json.load(open('policy_final.json'));rows=[{(int(r['b']),int(r['n']),int(r['depth']),int(r['w'])):r for r in csv.DictReader(open(f'wide_strong{s}.csv'))} for s in (50,51,52)]
for r in p['wide_resident']:
 k=tuple(r[k] for k in ('b','n','depth','width'));r['strong_speeds']=[float(a[k]['base_us'])/float(a[k]['packed_us']) for a in rows];r['strong_accepted']=r['accepted'] and min(r['strong_speeds'])>=1.05
json.dump(p,open('policy_final.json','w'),indent=2)

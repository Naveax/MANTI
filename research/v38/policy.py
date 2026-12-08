import csv,json,collections, pathlib
ROOT=pathlib.Path(__file__).resolve().parent
files=['train.csv','holdout.csv','holdout2.csv']
def load(name):
 with (ROOT/name).open() as f:
  return [{k:float(v) if k.endswith('_ns') else int(v) for k,v in r.items()} for r in csv.DictReader(f)]
rows=[load(f) for f in files]; idx=[{(r['op'],r['bits'],r['width']):r for r in a} for a in rows]
groups=collections.defaultdict(list)
for r in rows[0]: groups[(r['op'],r['bits'])].append(r)
strong=load('strongdiv.csv'); d=collections.defaultdict(list)
for r in strong:
 s=min(r['native_ns'],r['lut_ns'],r['copy_ns'] if r['bits']==1 else float('inf'))
 d[r['bits']].append(s/r['packed_ns'])
policy=[]
for (op,b), g in sorted(groups.items()):
 eligible=[r for r in g if r['bytes']<=r['native_bytes']]
 best=min(eligible,key=lambda r:(r['packed_ns'],r['width'])) if eligible else None
 entry={'op':op,'bits':b,'method':'native','width':None}
 if best:
  k=(op,b,best['width']); measured=[a[k] for a in idx]; speed=min(r['native_ns']/r['packed_ns'] for r in measured)
  entry.update({'candidate_width':best['width'],'minimum_speedup':speed,'payload_bytes':best['bytes'],'native_bytes':best['native_bytes']})
  if op==0 and speed>=1.05: entry.update(method='packed',width=best['width'])
 # division measured against stronger baseline independently on two sizes
 if op==2:
  if b==1: entry.update(method='identity')
  elif b in d:
   v=min(d[b]);entry['strong_minimum_speedup']=v
   if v>=1.05:entry.update(method='packed',width=b+1)
   else:entry.update(method='lookup_or_native')
 policy.append(entry)
(ROOT/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
print('profiles',len(policy),'methods',dict(collections.Counter(x['method'] for x in policy)))
print('packed',[(x['op'],x['bits'],x['width']) for x in policy if x['method']=='packed'])
print('checks',sum(r['checks'] for a in rows for r in a),sum(r['checks'] for r in strong))

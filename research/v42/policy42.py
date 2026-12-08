import csv,json,math
from pathlib import Path

def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def key(r):return tuple(int(r[k]) for k in ('b','n','depth'))
def candidate(r):return (int(r['w']),r['mode'])
def ratio(r,field):return float(r['base_us'])/float(r[field])
def rows_for(train,hold,field):
 groups={}
 for r in train:groups.setdefault(key(r),[]).append(r)
 h={(key(r),candidate(r)):r for r in hold}
 out=[]
 for k,rs in sorted(groups.items()):
  valid=[r for r in rs if int(r['packed_bytes'])<=int(r['native_bytes']) and r[field]!='NA']
  if not valid:continue
  best=max(valid,key=lambda r:ratio(r,field)); v=h[k,candidate(best)]
  s=[ratio(best,field),ratio(v,field)]
  out.append(dict(b=k[0],n=k[1],depth=k[2],width=int(best['w']),mode=best['mode'],speed=s,accepted=min(s)>=1.05,train_us=float(best[field]),hold_us=float(v[field]),hold_base_us=float(v['base_us']),native_bytes=int(v['native_bytes']),packed_bytes=int(v['packed_bytes'])))
 return out
small=read('train.csv'); hold=read('hold.csv'); wide=read('wide_train.csv'); wh=read('wide_hold.csv')
assert len(small)==len(hold)==8604 and len(wide)==len(wh)==105
policy={'resident':rows_for(small,hold,'packed_us'),'end_to_end':rows_for(small,hold,'full_us'),'wide_resident':rows_for(wide,wh,'packed_us')}
for name,rows in policy.items():
 ok=[r for r in rows if r['accepted']]; print(name,len(rows),len(ok),'best',max(ok,key=lambda r:min(r['speed'])) if ok else None)
 for d in (1,8,32):
  r=[r for r in ok if r['depth']==d];print('depth',d,len(r),max((min(x['speed']) for x in r),default=0))
 print('accepted samples',sorted(ok,key=lambda r:min(r['speed']),reverse=True)[:3])
Path('policy.json').write_text(json.dumps(policy,indent=2))
print('checks',sum(int(r['n'])*2 for r in small+hold)+sum(int(r['n']) for r in wide+wh)+2*sum(k[1] for k in set(key(r) for r in small))*2)

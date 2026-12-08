import csv,json,collections,pathlib
BASE=pathlib.Path(__file__).resolve().parent
def read(name):
 with (BASE/name).open() as f:
  return [{k:float(v) if k.endswith('_ns') else int(v) for k,v in r.items()} for r in csv.DictReader(f)]
def select_training():
 groups=collections.defaultdict(list)
 for r in read('train.csv'):groups[r['bits'],r['op']].append(r)
 lines=[]
 for (b,op),rs in sorted(groups.items()):
  valid=[r for r in rs if r['packed_bytes']<=r['typed_bytes']] or rs
  t=min(r['packed_ns'] for r in valid)
  r=min((r for r in valid if r['packed_ns']<=t*1.03),key=lambda r:r['width'])
  lines.append(f'{b} {r["width"]} {op}\n')
 (BASE/'selected.txt').write_text(''.join(lines))
def make_policy():
 groups=collections.defaultdict(list)
 for seed in [4021,4022,4023,4024]:
  for r in read(f'hold{seed}.csv'):groups[r['bits'],r['op'],r['n']].append(r)
 out=[]
 for (b,op,n),rs in sorted(groups.items()):
  assert len(rs)==4 and len({r['width'] for r in rs})==1
  speeds=[min(r['native_ns'],r['gmp_ns'],r['soa_ns'])/r['packed_ns'] for r in rs]
  full=[min(r['native_ns'],r['gmp_ns'],r['soa_ns'])/r['full_ns'] for r in rs]
  memory=all(r['packed_bytes']<=r['typed_bytes'] for r in rs)
  qualified=memory and min(speeds[:3])>=1.05
  out.append(dict(bits=b,op=op,n=n,width=rs[0]['width'],packed_bytes=rs[0]['packed_bytes'],typed_bytes=rs[0]['typed_bytes'],qualification=qualified,holdout_pass=speeds[3]>=1.05,accepted=qualified and speeds[3]>=1.05,min_speed=min(speeds),speeds=speeds,min_full_speed=min(full)))
 (BASE/'policy.json').write_text(json.dumps(out,indent=2))
 return out
class Selector:
 def __init__(self):self.rows={(r['bits'],r['op'],r['n']):r for r in json.loads((BASE/'policy.json').read_text())}
 def choose(self,bits,op,n,*,resident_width=None,guard_ready=False,budget=None):
  if any(type(x) is not int for x in (bits,op,n)) or bits<0 or op not in (0,1) or n<0 or (budget is not None and (type(budget) is not int or budget<0)) or (resident_width is not None and (type(resident_width) is not int or resident_width<1)):raise ValueError('invalid request')
  if bits==0 or n==0:return 'constant'
  r=self.rows.get((bits,op,n))
  if r and r['accepted'] and resident_width==r['width'] and (op==0 or guard_ready) and (budget is None or r['packed_bytes']<=budget):return 'packed'
  typed=n*(2*((bits+63)//64)+((bits+64)//64))*8
  if budget is not None and typed>budget:return 'budget_review'
  return 'whole_limb' # no claim of a hard allocation cap; unknown widths need generic GMP backend
if __name__=='__main__':
 select_training();out=make_policy();s=Selector();tests=0
 for r in out:
  k=(r['bits'],r['op'],r['n']);w=r['width'];pb=r['packed_bytes'];tb=r['typed_bytes']
  assert s.choose(*k,resident_width=w,guard_ready=True)==('packed' if r['accepted'] else 'whole_limb');tests+=1
  assert s.choose(*k,resident_width=w,guard_ready=True,budget=pb)==('packed' if r['accepted'] else 'whole_limb' if tb<=pb else 'budget_review');tests+=1
  assert s.choose(*k,resident_width=w,guard_ready=True,budget=0)=='budget_review';tests+=1
  assert s.choose(*k,resident_width=w+1,guard_ready=True)=='whole_limb';tests+=1
  assert s.choose(*k)=='whole_limb';tests+=1
  if r['op']==1:assert s.choose(*k,resident_width=w)=='whole_limb';tests+=1
 for k in [(1000000,0,10),(7,1,17)]:assert s.choose(*k)=='whole_limb';tests+=1
 print(json.dumps({'tests':tests,'profiles':len(out),'qualified':sum(r['qualification'] for r in out),'accepted':sum(r['accepted'] for r in out)}))

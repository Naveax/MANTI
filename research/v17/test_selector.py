from selector import Prepared,native
from pathlib import Path
import random,json,collections
rng=random.Random(324);cases=checks=0;modes=collections.Counter()
for b in list(range(0,129))+[129,191,192,193,255,256,257,511,512,513,1024,2048,4096,8192,16384,32768,65536,131072,262144]:
 for r in (0,1,8,17):
  for resident in (False,True):
   n=3 if b>=65536 else 17
   a=[rng.getrandbits(b) for _ in range(n)];y=[rng.getrandbits(b) for _ in range(n)]
   if b:a[0]=(1<<b)-1;y[-1]=(1<<b)-1
   s=Prepared(a,y,r,resident=resident);assert s.run()==native(a,y,r);assert s.compute().materialize()==native(a,y,r);cases+=1;checks+=2*n;modes[s.plan.mode]+=1
# Actually exercise measured configurations on matching sizes, including no-memory-growth policy.
for b,n,r in [(b,32771,r) for b in range(1,65) for r in (1,8) if b<=64]+[(b,257,8) for b in (60,65,97,128,192,256,512,1024,2048,4096,8192,16384)]:
 a=[rng.getrandbits(b) for _ in range(n)];y=[rng.getrandbits(b) for _ in range(n)];a[0]=(1<<b)-1
 for resident in (False,True):
  s=Prepared(a,y,r,resident=resident);assert s.run()==native(a,y,r);cases+=1;checks+=n;modes[s.plan.mode]+=1
invalid=0
for a,b,r in [([1],[],8),([-1],[0],8),([1.0],[0],8),([True],[0],8),([0],[0],-1),([0],[0],1.0)]:
 try:Prepared(a,b,r)
 except ValueError:invalid+=1
 else:raise AssertionError('invalid input accepted')
s=Prepared([2],[3]);assert s.plan.mode=='constant' and s.run()==native([2],[3],8)
assert Prepared([],[]).run()==[]
s=Prepared([0,1],[0,1]);
try:s.materialize()
except RuntimeError:invalid+=1
else:raise AssertionError('premature result')
assert Prepared([0,1],[0,1],profile_path=Path('missing-profile')).plan.mode=='native64'
print('selector',cases,checks,invalid,dict(modes));Path('selector_results.json').write_text(json.dumps(dict(cases=cases,comparisons=checks,invalid=invalid,modes=dict(modes)),indent=2))

import json,time,statistics as st
from pathlib import Path
import numpy as np
from hierarchy import Hierarchy,HierarchicalEngine,topology
from bench28 import same,href,forest,local_m
from engine import reference as ref
from engine28 import Engine
checks=updates=rejects=0;rows=[]
for d in (np.float32,np.float64):
 for seed in (53,99,151):
  r=np.random.default_rng(seed);n=257;J=63;G=32;p=forest(r,J,'tree');m=local_m(r,J,d);m[:,:,:3]+=r.uniform(-.04,.04,(J,3,3)).astype(d)
  x=r.normal(size=(n,3)).astype(d);w=r.uniform(-1,1,(G,4)).astype(d);j=r.integers(J,size=(G,4),dtype=np.uint32);g=r.integers(G,size=n,dtype=np.uint32)
  for grouped in (False,True):
   e=HierarchicalEngine(x,w,j,g,p,block=17,grouped=grouped)
   for step in range(40):
    ids=r.choice(J,step%J,replace=False);m[ids,:,3]=r.uniform(-1,1,(len(ids),3)).astype(d);m[ids,:,:3]=np.eye(3,dtype=d)+r.uniform(-.04,.04,(len(ids),3,3)).astype(d);e.update(m,threshold=(step%5)/4,mask=step%16,force=step%7==0);world=href(p,m);checks+=same(e.h.world,world)+same(e.result(),ref(x,w,j,g,world));updates+=1
   before=e.result();before_world=e.h.world.copy();bad=m.copy();bad[0,0,0]=np.nan
   try:e.update(bad);raise AssertionError('accepted nan')
   except ValueError:rejects+=1
   checks+=same(e.result(),before)+same(e.h.world,before_world)
   e.close()
  h=Hierarchy([-1,0],d);a=local_m(r,2,d);h.update(a);old=h.world.copy();a[:,:,:3]=d(1e10)
  try:h.update(a);raise AssertionError('accepted overflow')
  except ValueError:rejects+=1
  checks+=same(h.world,old)
 for p in ([0],[-1,2,1],[-2],[-1,4],[0,1],[],[0.2]):
  try:topology(p);raise AssertionError('accepted invalid topology')
  except ValueError:rejects+=1
 # Reorder microbenchmark: identical already-prepared output and indices; copy only.
 for n in (32771,262147):
  r=np.random.default_rng(41);g=r.integers(256,size=n,dtype=np.uint32);x=r.normal(size=(n,3)).astype(d);w=np.ones((256,4),dtype=d)/4;j=np.zeros((256,4),np.uint32);m=local_m(r,1,d);e=Engine(x,w,j,g,1,grouped=True);e.update(m,mask=15);expected=e._y[e.inverse];samples={'numpy':[],'native':[]}
  for _ in range(21):
   for k in r.permutation(list(samples)):
    t=time.perf_counter_ns();a=e.result() if k=='native' else e._y[e.inverse];samples[k].append(time.perf_counter_ns()-t);checks+=same(a,expected)
  rows.append(dict(dtype=d.__name__,n=n,ns={k:st.median(v) for k,v in samples.items()},samples=samples));e.close()
result=dict(checks=checks,updates=updates,rejects=rejects,reorder=rows);Path('test_results.json').write_text(json.dumps(result,indent=2));print(checks,updates,rejects);print([(a['dtype'],a['n'],a['ns']['numpy']/a['ns']['native']) for a in rows])

import sys,json,time,statistics as st
from pathlib import Path
import numpy as np
from test29 import make,ref,same
from profile29 import ProfiledDAG
from dag import DAG
sys.path.insert(0,str(Path(__file__).parent/'previous'))
from engine28 import Engine
from engine import reference

def run():
 checks=updates=0;rows=[]
 for d in (np.float32,np.float64):
  for seed in (403,503):
   r=np.random.default_rng(seed);p,a=make(r,97,d,'dag');e=ProfiledDAG(p,a,'dag','bench_results.json');x=r.normal(size=(1027,3)).astype(d);w=r.uniform(-1,1,(32,4)).astype(d);j=r.integers(len(p),size=(32,4),dtype=np.uint32);g=r.integers(32,size=len(x),dtype=np.uint32);geo=Engine(x,w,j,g,len(p),block=17)
   for step in range(30):
    ids=r.choice(len(a),step%len(a),replace=False);v=a[ids].copy();v[:,:,3]+=d(.125);a[ids]=v;e.update(ids,v);world=e.snapshot();geo.update(world,mask=15);checks+=same(world,ref(p,a))+same(geo.result(),reference(x,w,j,g,world));updates+=1
   geo.close();e.close()
  for kind in ('forest','chain','dag'):
   r=np.random.default_rng(404);n=16387;p,a=make(r,n,d,kind);e=ProfiledDAG(p,a,kind,'bench_results.json');b=DAG(p,a);samples=[]
   for c in (0,1,17,164,819,1639,4096,n):
    ts={'auto':[],'full':[]}
    for rep in range(7):
     ids=r.choice(n,c,replace=False);v=a[ids].copy();v[:,:,3]+=d(.125);a[ids]=v
     for mode in r.permutation(list(ts)):
      obj=e if mode=='auto' else b;t=time.perf_counter_ns();obj.update(ids,v,mode);ts[mode].append(time.perf_counter_ns()-t)
     checks+=same(e.snapshot(),b.snapshot());updates+=1
    samples.append(dict(patch=c,ns={k:st.median(v) for k,v in ts.items()},samples=ts))
   ratio=sum(s['ns']['full'] for s in samples)/sum(s['ns']['auto'] for s in samples);rows.append(dict(dtype=d.__name__,kind=kind,speedup=ratio,samples=samples));e.close();b.close()
 result=dict(checks=checks,updates=updates,rows=rows,geometry_updates=120,profile_updates=336);Path('integration_results.json').write_text(json.dumps(result,indent=2));print(checks,updates,[(r['dtype'],r['kind'],r['speedup']) for r in rows])
if __name__=='__main__':run()

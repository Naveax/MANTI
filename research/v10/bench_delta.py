import json,time,pathlib
import numpy as np
from engine import GraphEngine,DeltaGraphEngine
rng=np.random.default_rng(20261208);R={'cases':[],'checks':0,'invalid':0}
for size,kind in [(32768,'random'),(32768,'hub'),(1,'self'),(31,'empty')]:
 degree=np.zeros(size,dtype=int) if kind=='empty' else rng.integers(1,9,size)
 ptr=np.r_[0,np.cumsum(degree)];edges=rng.integers(0,size,ptr[-1],dtype=np.int64)
 if kind=='hub':edges[::2]=0
 rows=np.repeat(np.arange(size),degree);x=rng.integers(0,2**32,size,dtype=np.uint32)
 def oracle(a):
  out=a+a;np.add.at(out,rows,a[edges]);return out
 for rate in (0,.0001,.001,.01,.05,.25,1):
  n=int(size*rate);ids=rng.choice(size,n,replace=False)
  if kind=='hub' and n and 0 not in ids:ids[0]=0
  es={'dense':GraphEngine(x,ptr,edges,'dense'),'sparse':GraphEngine(x,ptr,edges,'sparse'),'delta':DeltaGraphEngine(x,ptr,edges,'sparse'),'auto_delta':DeltaGraphEngine(x,ptr,edges,'auto',.05)};ts={r:[] for r in es};ref=x.copy()
  for j in range(12):
   v=rng.integers(0,2**32,n,dtype=np.uint32);ref[ids]=v;expected=oracle(ref)
   for r in rng.permutation(list(es)):
    t=time.perf_counter_ns();es[r].update(ids,v);dt=(time.perf_counter_ns()-t)/1e6
    if j:ts[r].append(dt)
    assert es[r].snapshot().tobytes()==expected.tobytes();R['checks']+=1
  if size>100:R['cases'].append({'kind':kind,'n':size,'edges':int(edges.size),'rate':rate,'routes':{r:{'median_ms':float(np.median(t)),'p95_ms':float(np.percentile(t,95))} for r,t in ts.items()}})
 for ids in (np.array([-1]),np.array([size]),np.array([0,0])):
  e=es['auto_delta'];before=e.snapshot()
  try:e.update(ids,np.zeros(ids.size,np.uint32));raise AssertionError('invalid accepted')
  except ValueError:pass
  assert e.snapshot().tobytes()==before.tobytes();R['invalid']+=1
print('PASS',R['checks'],R['invalid']);pathlib.Path(__file__).with_name('delta_results.json').write_text(json.dumps(R,indent=2))

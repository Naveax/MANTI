import json,time,pathlib
import numpy as np
import numba
from engine import GridEngine
numba.set_num_threads(min(4,numba.config.NUMBA_NUM_THREADS));rng=np.random.default_rng(20261209)
R={'checks':0,'cases':[],'threads':numba.get_num_threads()}
def oracle(x):
 v=x+x;v=v+x
 for axis in (-1,-2):v=v+np.roll(x,1,axis);v=v+np.roll(x,-1,axis)
 if x.ndim==3 and x.shape[0]>1:v=v+np.roll(x,1,0);v=v+np.roll(x,-1,0)
 return v
for shape in [(1,1),(2,1,7),(33,65),(512,512),(64,64,64),(128,128,64)]:
 for d in (np.uint32,np.float32):
  n=int(np.prod(shape))
  def vals():
   if d==np.uint32:return rng.integers(0,2**32,n,dtype=d)
   a=(rng.standard_normal(n)*np.exp2(rng.integers(-120,90,n).astype(np.float32))).astype(d);a[::13]=-0.;a[1::13]=np.nextafter(np.float32(0),np.float32(1));return a
  x=vals().reshape(shape);ids=np.arange(n,dtype=np.int64);routes=['dense','grid','parallel','parallel_grid'];es={r:GridEngine(x,r) for r in routes};ts={r:[] for r in routes}
  for j in range(10):
   v=vals();expected=oracle(v.reshape(shape))
   for r in rng.permutation(routes):
    t=time.perf_counter_ns();es[r].update(ids,v);dt=(time.perf_counter_ns()-t)/1e6
    if j:ts[r].append(dt)
    assert es[r].snapshot().tobytes()==expected.tobytes();R['checks']+=1
  if n>=262144:R['cases'].append({'shape':shape,'dtype':np.dtype(d).name,'routes':{r:{'median_ms':float(np.median(t)),'p95_ms':float(np.percentile(t,95))} for r,t in ts.items()}})
print('PASS',R['checks']);pathlib.Path(__file__).with_name('parallel_results.json').write_text(json.dumps(R,indent=2))

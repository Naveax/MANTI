import json,time,platform,pathlib
import numpy as np
import numba
from engine import GridEngine,GraphEngine
numba.set_num_threads(min(4,numba.config.NUMBA_NUM_THREADS))
rng=np.random.default_rng(20261207)
def check(a,b):assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'bit mismatch'
def oracle(x):
 v=x+x;v=v+x
 for axis in (-1,-2):v=v+np.roll(x,1,axis);v=v+np.roll(x,-1,axis)
 if x.ndim==3 and x.shape[0]>1:v=v+np.roll(x,1,0);v=v+np.roll(x,-1,0)
 return v
def values(n,d):
 if d==np.uint32:return rng.integers(0,2**32,n,dtype=d)
 a=rng.standard_normal(n).astype(d);a[::31]=-0.;a[1::31]=np.nextafter(np.float32(0),np.float32(1));return a
def stats(t):return {'median_ms':float(np.median(t)),'p95_ms':float(np.percentile(t,95))}
R={'environment':{'platform':platform.platform(),'numpy':np.__version__,'numba':numba.__version__,'threads':numba.get_num_threads()},'grid':[],'graph':[],'checks':0,'invalid':0}
def run(es,ref,ids,vs,oracle):
 ts={r:[] for r in es};chosen={}
 for j,v in enumerate(vs):
  ref.flat[ids]=v;expected=oracle(ref)
  for r in rng.permutation(list(es)):
   t=time.perf_counter_ns();chosen[r]=es[r].update(ids,v);dt=(time.perf_counter_ns()-t)/1e6
   if j:ts[r].append(dt)
   check(es[r].snapshot(),expected);R['checks']+=1
 return {r:stats(t) for r,t in ts.items()},chosen.get('auto')
def invalid(e,n,d):
 cases=[(np.array([-1]),values(1,d)),(np.array([n]),values(1,d)),(np.array([0,0]),values(2,d)),(np.array([0]),np.array([1],np.float64))]
 if d==np.float32:cases.extend((np.array([0]),np.array([v],d)) for v in (np.nan,np.inf,1e35))
 for ids,v in cases:
  before=e.snapshot()
  try:e.update(ids,v);raise AssertionError('invalid accepted')
  except ValueError:pass
  check(before,e.snapshot());R['invalid']+=1
routes=['dense','grid','parallel','sparse','auto']
for shape in [(1,1),(1,7),(7,1),(1,1,1),(2,1,7),(2,3,5),(17,19),(9,11,13),(512,512),(64,64,64)]:
 for d in (np.uint32,np.float32):
  x=values(np.prod(shape),d).reshape(shape);large=x.size>=262144
  for rate in (0,.0001,.001,.01,.05,.25,1) if large else (0,.1,.5,1):
   n=int(x.size*rate);ids=rng.choice(x.size,n,replace=False);es={r:GridEngine(x,r) for r in routes}
   for e in es.values():check(e.snapshot(),oracle(x));R['checks']+=1
   ts,choice=run(es,x.copy(),ids,[values(n,d) for _ in range(10 if large else 4)],oracle)
   if large:R['grid'].append({'shape':shape,'dtype':np.dtype(d).name,'rate':rate,'routes':ts,'auto_route':choice})
  for e in es.values():invalid(e,x.size,d)
  if large:print('grid',shape,np.dtype(d).name,flush=True)
for size in (1,31,32768):
 degree=rng.integers(0,9,size);ptr=np.r_[0,np.cumsum(degree)];edges=rng.integers(0,size,ptr[-1],dtype=np.int64);rows=np.repeat(np.arange(size),degree);x=values(size,np.uint32)
 def go(a):
  out=a+a;np.add.at(out,rows,a[edges]);return out
 for rate in (0,.0001,.001,.01,.05,.25,1):
  n=int(size*rate);ids=rng.choice(size,n,replace=False);es={r:GraphEngine(x,ptr,edges,r) for r in ('dense','sparse','auto')}
  ts,choice=run(es,x.copy(),ids,[values(n,np.uint32) for _ in range(10)],go)
  if size==32768:R['graph'].append({'n':size,'edges':int(edges.size),'rate':rate,'routes':ts,'auto_route':choice})
 invalid(es['auto'],size,np.uint32)
print('PASS',R['checks'],R['invalid'],flush=True)
pathlib.Path(__file__).with_name('results.json').write_text(json.dumps(R,indent=2))

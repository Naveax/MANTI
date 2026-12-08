import numpy as np,time,json,pathlib
from engine import ExactEngineV9,RangeEngine,DenseRangeEngine,U
from v8_engine import oracle
R=np.random.default_rng(9002);n=2**20;x=R.integers(0,2**32,n,dtype=U);y=R.integers(0,2**32,n,dtype=U);k=R.integers(0,4,n,dtype=np.uint8);rows=[]
for f in (.0001,.001,.01,.1,.5,1.):
 m=int(n*f);s=(n-m)//2;ids=np.arange(s,s+m,dtype=np.int64);e={'ids':ExactEngineV9(x,y,k),'range':RangeEngine(x,y,k),'bulk':DenseRangeEngine(x,y,k)};xx=x.copy();ts={j:[] for j in e}
 def run(j,v):return e[j].update(ids,x=v) if j=='ids' else e[j].update_range(s,m,x=v)
 for j in e:run(j,x[ids])
 for i in range(15):
  v=R.integers(0,2**32,m,dtype=U);xx[ids]=v
  for j in R.permutation(list(e)):
   t=time.perf_counter_ns();run(j,v);ts[j].append((time.perf_counter_ns()-t)/1e6)
  ref=oracle(xx,y,k).tobytes();assert all(z.snapshot().tobytes()==ref for z in e.values())
 rows.append(dict(fraction=f,ms={j:float(np.median(v)) for j,v in ts.items()},raw_ms=ts));print(rows[-1]['fraction'],rows[-1]['ms'],flush=True)
# exercise dense path with mixed payload, malformed trailing field and non-zero start
z=DenseRangeEngine(x[:257],y[:257],k[:257]);a=x[:257].copy();b=y[:257].copy();c=k[:257].copy()
for i in range(128):
 s=int(R.integers(0,257));m=int(R.integers(0,258-s));v=R.integers(0,2**32,m,dtype=U);w=R.integers(0,2**32,m,dtype=U);op=R.integers(0,4,m,dtype=np.uint8);z.update_range(s,m,x=v,y=w,k=op);a[s:s+m]=v;b[s:s+m]=w;c[s:s+m]=op;assert z.snapshot().tobytes()==oracle(a,b,c).tobytes()
try:z.update_range(0,128,x=np.zeros(128,U),k=np.full(128,4,np.uint8))
except ValueError:pass
else:raise AssertionError('invalid')
assert z.snapshot().tobytes()==oracle(a,b,c).tobytes() and z._x.tobytes()==a.tobytes()
pathlib.Path(__file__).with_name('range_dense_results.json').write_text(json.dumps(dict(rows=rows,checks=128,invalid_cases=1,mismatches=0,scope='CPU public API, 15 interleaved repetitions, caller payload preparation and snapshots excluded'),indent=2))

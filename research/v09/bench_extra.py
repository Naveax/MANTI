import numpy as np,time,json,pathlib
from engine import RangeEngine,ExactEngineV9,validate_ids,validate_bitset,U
from v8_engine import oracle
R=np.random.default_rng(9001);n=2**20;x=R.integers(0,2**32,n,dtype=U);y=R.integers(0,2**32,n,dtype=U);k=R.integers(0,4,n,dtype=np.uint8)
def eq(a,b):assert a.tobytes()==b.tobytes()
rows=[]
for f in (.0001,.001,.01,.1,1.):
 m=int(n*f);start=(n-m)//2;ids=np.arange(start,start+m,dtype=np.int64);a=ExactEngineV9(x,y,k);b=RangeEngine(x,y,k);xx=x.copy();a.update(ids,x=x[ids]);b.update_range(start,m,x=x[ids]);ts={'v9_ids':[],'range':[]}
 for i in range(11):
  v=R.integers(0,2**32,m,dtype=U);xx[ids]=v
  for label in R.permutation(list(ts)):
   t=time.perf_counter_ns()
   if label=='range':b.update_range(start,m,x=v)
   else:a.update(ids,x=v)
   ts[label].append((time.perf_counter_ns()-t)/1e6)
  expected=oracle(xx,y,k);eq(a.snapshot(),expected);eq(b.snapshot(),expected)
 rows.append(dict(fraction=f,ms={key:float(np.median(v)) for key,v in ts.items()},raw_ms=ts,index_payload_bytes=m*8));print('RANGE',rows[-1]['fraction'],rows[-1]['ms'],flush=True)
b=RangeEngine(x[:257],y[:257],k[:257]);a=x[:257].copy();bb=y[:257].copy();c=k[:257].copy();checks=0
for i in range(128):
 s=int(R.integers(0,258));m=int(R.integers(0,258-s));v=R.integers(0,2**32,m,dtype=U);w=R.integers(0,2**32,m,dtype=U);op=R.integers(0,4,m,dtype=np.uint8);b.update_range(s,m,x=v,y=w,k=op);a[s:s+m]=v;bb[s:s+m]=w;c[s:s+m]=op;eq(b.snapshot(),oracle(a,bb,c));checks+=1
invalid=0
for s,m,kw in [(-1,1,{}),(0,-1,{}),(257,1,{}),(1.5,1,{}),(True,1,{}),(0,1,{'x':np.array([1],np.uint64)}),(0,1,{'x':np.array([5],U),'k':np.array([4],np.uint8)})]:
 before=b.snapshot()
 try:b.update_range(s,m,**kw)
 except ValueError:pass
 else:raise AssertionError('bad range')
 eq(before,b.snapshot());eq(b._x,a);eq(b._y,bb);eq(b._k,c);invalid+=1
bits=np.zeros((n+7)//8,np.uint8);marks=np.zeros(n,np.uint8);bitrows=[]
for f in (.0001,.001,.01,.1,1.):
 ids=R.choice(n,int(n*f),replace=False);ts={'byte':[],'bit':[]}
 assert validate_ids(ids,marks) and validate_bitset(ids,bits,n)
 for i in range(15):
  for label in R.permutation(list(ts)):
   t=time.perf_counter_ns();ok=validate_ids(ids,marks) if label=='byte' else validate_bitset(ids,bits,n);ts[label].append((time.perf_counter_ns()-t)/1e6);assert ok
 assert not np.any(bits) and not np.any(marks)
 bitrows.append(dict(fraction=f,ms={key:float(np.median(v)) for key,v in ts.items()},raw_ms=ts));print('BIT',f,bitrows[-1]['ms'],flush=True)
for ids in (np.array([0,0]),np.array([1,-1]),np.array([1,n]),np.array([n-1]),np.array([],np.int64)):
 assert validate_ids(ids,marks)==validate_bitset(ids,bits,n);assert not np.any(marks) and not np.any(bits)
pathlib.Path(__file__).with_name('extra_results.json').write_text(json.dumps(dict(range=rows,bitset=bitrows,range_checks=checks,range_invalid=invalid,bitset_edge_checks=5,byte_marks=marks.nbytes,bitset_bytes=bits.nbytes,scope='CPU, preprepared payload, timed public API except separate validation-only bitset test'),indent=2));print('CHECKS',checks,invalid)

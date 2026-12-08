import json,numpy as np
from pathlib import Path
from bench import old,med,data,ref
from engine import GridPlan,native_plan,affine_reference,MatrixPlan
from dispatch import calibrate
P=Path(__file__).parent;rng=np.random.default_rng(1234);count=0;cases=0;rows=[];rejections=0
for dt in (np.float32,np.float64):
 for bits in range(1,23):
  for ex in (-20,-9,0,12,20):
   q=rng.integers(-(1<<(bits-1)),1<<(bits-1),4099);r=rng.integers(-5,6,4099);x=np.ldexp(q.astype(dt),ex);y=np.ldexp(r.astype(dt),ex)
   p=GridPlan(x,y,2,2,ex);out=p.compute();assert out.tobytes()==affine_reference(x,y,2,2).tobytes();count+=out.size;cases+=1
 for bits in (7,15,21):
  q=rng.integers(-(1<<(bits-1)),1<<(bits-1),1048579);r=rng.integers(-5,6,len(q));x=np.ldexp(q.astype(dt),-5);y=np.ldexp(r.astype(dt),-5)
  p=GridPlan(x,y,2,2,-5);native=native_plan(x,y,2,2);assert native().tobytes()==p.compute().tobytes()==affine_reference(x,y,2,2).tobytes();count+=x.size;cases+=1
  a=med(native,21);b=med(p.compute,21);rows.append(dict(dtype=str(np.dtype(dt)),bits=bits,storage_bits=p.q.dtype.itemsize*8,raw=x.nbytes+y.nbytes,encoded=p.q.nbytes+p.r.nbytes,native_ms=a,grid_ms=b,speed=a/b))
 for x in [np.array([-0.,0.,1.],dt),np.array([np.inf,1.],dt),np.array([.1,.3],dt),np.array([2**np.finfo(dt).nmant],dt)]:
  try:GridPlan(x,x,3,2,0);raise AssertionError('unsafe accepted')
  except ValueError:rejections+=1
runs=[];dc=0
for kind in ('0.01','0.2','dense','cluster'):
 for bits in (7,16):
  for expected in (1,1000,100000):
   a,b=data(64,129,65,kind,555,bits);p,info=calibrate(a,b,old,expected);assert np.array_equal(p.compute(),ref(a,b));dc+=p.compute().size;runs.append(dict(kind=kind,bits=bits,**info))
# Exact zero and wide overflow fallback against Python integers.
a=np.zeros((3,5),np.uint32);b=np.ones((5,4),np.uint32);p,info=calibrate(a,b,old);assert not np.any(p.compute());dc+=12;runs.append(info)
a=np.full((2,3),2**32-1,np.uint32);b=np.full((3,2),2**32-1,np.uint32);p,info=calibrate(a,b,old);assert all(int(x)==3*(2**32-1)**2 for row in p.compute() for x in row);dc+=4;runs.append(info)
for a,b in [(np.array([1]),np.array([2])),(np.array([[-1]]),np.array([[1]])),(np.array([[2**32]],np.uint64),np.array([[1]])),(np.ones((2,3),np.uint32),np.ones((4,2),np.uint32))]:
 try:MatrixPlan(a,b);raise AssertionError('invalid accepted')
 except ValueError:rejections+=1
(P/'extra.json').write_text(json.dumps(dict(grid_checks=count,grid_cases=cases,grid_rows=rows,dispatch_checks=dc,dispatch_runs=runs,rejections=rejections),indent=2));print('grid',count,cases,'dispatch',dc,len(runs),'reject',rejections);print(*rows,sep='\n');print('choices',[(r.get('kind'),r.get('bits'),r.get('expected_calls'),r['selected'],r.get('break_even_calls')) for r in runs])

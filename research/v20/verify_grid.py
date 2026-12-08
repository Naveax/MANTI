import numpy as np,json
from pathlib import Path
from engine import GridPlan,native_plan,affine_reference
from bench import med
rng=np.random.default_rng(551);checks=0;rows=[]
for bits in (30,31,32,33,40,48,50,51):
 for exp in (-20,0,20):
  q=rng.integers(-(1<<(bits-1)),1<<(bits-1),8193,dtype=np.int64);x=np.ldexp(q.astype(np.float64),exp);y=x.copy();p=GridPlan(x,y,1,2,exp);assert p.compute().tobytes()==affine_reference(x,y,1,2).tobytes();checks+=x.size
for dtype in (np.float32,np.float64):
 for bits in (7,15,21):
  speeds=[];ms=[]
  for seed in (100,200,300):
   r=np.random.default_rng(seed);q=r.integers(-(1<<(bits-1)),1<<(bits-1),1048579);v=r.integers(-5,6,len(q));x=np.ldexp(q.astype(dtype),-5);y=np.ldexp(v.astype(dtype),-5);p=GridPlan(x,y,2,2,-5);n=native_plan(x,y,2,2);assert p.compute().tobytes()==n().tobytes()==affine_reference(x,y,2,2).tobytes();checks+=x.size
   a=med(n,21);b=med(p.compute,21);speeds.append(a/b);ms.append([a,b])
  rows.append(dict(dtype=str(np.dtype(dtype)),bits=bits,speeds=speeds,median=float(np.median(speeds)),minimum=min(speeds),times_ms=ms,accepted=min(speeds)>=1.05))
print('checks',checks);print(*rows,sep='\n');Path('grid_verify.json').write_text(json.dumps(dict(checks=checks,rows=rows),indent=2))

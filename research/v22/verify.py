import numpy as np,time,json,random
from engine import Blend,Plan,physical,step,reference
from pathlib import Path

def refblend(x,m,w,s,g,e):
 f,_=physical(m,e,[0]*4,x.dtype);w=np.ldexp(w.astype(x.dtype),-s);out=None
 for j in range(4):
  z=step(x,f[j])*w[g,j,None];out=z if out is None else out+z
 return out
rows=[];count=0;cases=0
for dtype in (np.float32,np.float64):
 for groups in (1,16,256,4096):
  for n in (4099,262147):
   rng=np.random.default_rng(987+groups+n);x=np.ldexp(rng.integers(-127,128,(n,3)).astype(dtype),-4);m=rng.integers(-2,3,(4,3,4),dtype=np.int64);w=rng.multinomial(16,[.25]*4,size=groups).astype(np.int64);g=rng.integers(0,groups,n,dtype=np.uint32);ref=refblend(x,m,w,4,g,-4)
   times={k:[] for k in ('base','old','fast')};rt={k:[] for k in times};rr=random.Random(123)
   for _ in range(7):
    keys=list(times);rr.shuffle(keys)
    for k in keys:
     t=time.perf_counter_ns();p=Blend(x,m,-4,w,4,g,k!='base',fast=k=='fast');times[k].append((time.perf_counter_ns()-t)/1e6)
     t=time.perf_counter_ns();y=p.run();rt[k].append((time.perf_counter_ns()-t)/1e6);assert y.tobytes()==ref.tobytes();count+=y.size;cases+=1
   d={k:float(np.median(v)) for k,v in times.items()};r={k:float(np.median(v)) for k,v in rt.items()};rows.append(dict(dtype=np.dtype(dtype).name,groups=groups,n=n,build_ms=d,run_ms=r,prep_speed=d['old']/d['fast'],break_even=max(0,d['fast']-d['base'])/(r['base']-r['fast']) if r['base']>r['fast'] else None));print(rows[-1],flush=True)
# Random sign, exponent, shifts and coefficients including exact cancellation; reject unsafe cases.
accepted=rejected=0
for seed in range(160):
 rng=np.random.default_rng(seed);dtype=np.float32 if seed%2 else np.float64;e=int(rng.integers(-20,21));x=np.ldexp(rng.integers(-100,101,(129,3)).astype(dtype),e);k=int(rng.integers(1,9));m=rng.integers(-3,4,(k,3,4),dtype=np.int64);s=list(map(int,rng.integers(0,4,k)));f,_=physical(m,e,s,x.dtype);ref=reference(x,f)
 for mode in ('int','float'):
  try:p=Plan(x,m,e,s,mode)
  except ValueError:rejected+=1;continue
  y=p.run();assert y.tobytes()==ref.tobytes();accepted+=1;count+=y.size;cases+=1
Path('verify_results.json').write_text(json.dumps(dict(rows=rows,comparisons=count,cases=cases,random_accepted=accepted,random_rejected=rejected),indent=2));print('TOTAL',count,cases,accepted,rejected)

import codec,numpy as np,json
from pathlib import Path
p=Path(__file__).resolve().parent;rows=[];checks=0
for name in ['small','local','full','constant','mixed']:
 def data(seed,n):
  r=np.random.default_rng(seed)
  if name=='small':return r.integers(0,16,n,dtype=np.uint32)
  if name=='local':return np.arange(n,dtype=np.uint32)//128*100000+r.integers(0,32,n,dtype=np.uint32)
  if name=='full':return r.integers(0,2**32,n,dtype=np.uint32)
  if name=='constant':return np.full(n,19999999,np.uint32)
  x=r.integers(0,256,n,dtype=np.uint32);x[::200]=r.integers(0,2**32,len(x[::200]),dtype=np.uint32);return x
 a=data(1,65536);b=data(2,131079)
 for objective,bw in [('size',1e6),('time',1e6),('time',10000)]:
  plan=codec.tune(a,objective,bw,16);z=codec.pack_plan(b,plan);out=codec.unpack(z);assert np.array_equal(out,b) and len(z)<=b.nbytes+16;checks+=len(b);rows.append(dict(data=name,objective=objective,transfer_bytes_per_ms=bw,plan=plan,holdout_bytes=len(z),raw_bytes=b.nbytes+16));print(name,objective,bw,plan['block'],len(z),flush=True)
(p/'tune_results.json').write_text(json.dumps(dict(checks=checks,rows=rows),indent=2));print(checks)

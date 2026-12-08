import numpy as np,time,json
from pathlib import Path
from bench import mat
from engine import expected,Plan
from dispatch import calibrate
r=np.random.default_rng(4444);count=0;cases=0;rows=[]
for dt in (np.float32,np.float64):
 for s in (1,4,8,16,32,64):
  n=32771;e=-8;x=np.ldexp(r.integers(-63,64,(n,3)).astype(dt),e)
  if s>=32:
   # Translation and signed axis permutations: bounded magnitude through long chains.
   m=[]
   for j in range(s):
    a=np.zeros((3,4),np.int64);a[np.arange(3),r.permutation(3)]=r.choice([-1,1],3);a[:,3]=r.integers(-3,4,3);m.append(a)
   m=np.array(m)
  else:m=mat(r,s)
  ref=expected(x,m,e)
  for calls in (1,10000):
   p,info=calibrate(x,m,e,calls);out=p.run();assert out.tobytes()==ref.tobytes();count+=out.size;cases+=1
   rows.append(dict(dtype=np.dtype(dt).name,stages=s,n=n,**info));print(dt.__name__,s,calls,info['selected'],info.get('break_even_calls'),flush=True)
 # fallback on finite off-grid and negative zero and NaNs (payload copied via defined reference)
 for v in (.1,-0.,float('nan'),float('inf')):
  x=np.array([[v,1.,-2.]],dt);m=mat(r,2);p,info=calibrate(x,m,0,100);assert p.run().tobytes()==expected(x,m,0).tobytes();count+=3;cases+=1
Path('dispatch_results.json').write_text(json.dumps(dict(rows=rows,compared_values=count,cases=cases),indent=2));print('COUNTS',count,cases)

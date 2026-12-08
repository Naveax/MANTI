import numpy as np,json
from selector import AdaptiveAffine
rng=np.random.default_rng(90909);cases=0;values=0;rows=[];n=131077
for d in ['float32','float64']:
 for kind in ['constant','grid','mixed','normal','unknown']:
  if kind=='constant':x=np.broadcast_to(rng.normal(size=(3,1)).astype(d),(3,n)).copy()
  elif kind in ('grid','mixed'):
   x=(1+rng.integers(0,256,(3,n))/1024).astype(d)
   if kind=='mixed':x[:,::13]=rng.normal(size=x[:,::13].shape)
  else:x=rng.normal(size=(3,n)).astype(d)
  s=AdaptiveAffine(x,kind);out=np.empty_like(x);rows.append(dict(dtype=d,kind=kind,method=s.mode))
  for _ in range(8):
   m=rng.normal(size=(3,4)).astype(d);s.run(out,m);ref=np.stack([((x[0]*t[0]+x[1]*t[1])+x[2]*t[2])+t[3] for t in m]);assert out.tobytes()==ref.tobytes();cases+=1;values+=out.size
  s.close()
open('selector_results.json','w').write(json.dumps(dict(cases=cases,values=values,rows=rows),indent=2));print(cases,values)

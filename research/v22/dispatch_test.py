import numpy as np,json
from dispatch import chain,deformation
from engine import Plan,Blend,reference,physical,step
from pathlib import Path
rows=[];count=0
for dtype in (np.float32,np.float64):
 for calls in (1,100,100000):
  for n in (257,65539):
   rng=np.random.default_rng(123);x=np.ldexp(rng.integers(-30,31,(n,3)).astype(dtype),-3);m=np.tile(np.eye(3,4,dtype=np.int64),(8,1,1));m[:,:,:3]*=2;m[:,0,1]=1;m[:,:,3]=rng.integers(-2,3,(8,3));p,d=chain(x,m,-3,[1]*8,calls);f,_=physical(m,-3,[1]*8,x.dtype);r=reference(x,f);assert p.run().tobytes()==r.tobytes();count+=r.size;rows.append(dict(kind='chain',n=n,fp=np.dtype(dtype).name,**d))
   w=rng.multinomial(16,[.25]*4,size=32).astype(np.int64);g=rng.integers(0,32,n,dtype=np.uint32);m=rng.integers(-2,3,(4,3,4),dtype=np.int64);p,d=deformation(x,m,-3,w,4,g,calls);b=Blend(x,m,-3,w,4,g,False);r=b.run();assert p.run().tobytes()==r.tobytes();count+=r.size;rows.append(dict(kind='blend',n=n,fp=np.dtype(dtype).name,**d))
Path('dispatch_results.json').write_text(json.dumps(dict(rows=rows,comparisons=count,scenarios=len(rows)),indent=2));print(len(rows),count)

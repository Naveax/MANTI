import numpy as np,json
from pathlib import Path
from dag31 import DAG,L
from dag30 import DAG as Old,topology

def ref(p,a):
 _,_,order=topology(p);out=np.empty_like(a)
 def mul(a,b):
  v=(a[:,0,None]*b[0]+a[:,1,None]*b[1])+a[:,2,None]*b[2];v[:,3]+=a[:,3];return v
 for i in order:
  if not p[i]:out[i]=a[i];continue
  m=out[p[i][0]]
  for j in p[i][1:]:m=mul(m,out[j])
  out[i]=mul(m,a[i])
 return out

def make(r,n,d,kind):
 a=np.zeros((n,3,4),dtype=d);a[:,:,:3]=np.eye(3,dtype=d);a[:,:,3]=r.integers(-4,5,(n,3)).astype(d)/16
 p=[]
 for i in range(n):
  if kind=='chain':ps=[i-1] if i else []
  elif kind=='forest':ps=[] if i%16==0 else [i-1]
  elif kind=='wide':ps=[] if i<n//4 else [int(r.integers(max(1,n//4)))]
  elif kind=='star':ps=[0] if i else []
  else:
   block=i//32;ps=list(r.choice(np.arange((block-1)*32,block*32),size=2,replace=False)) if block and block%5 else []
  p.append(tuple(ps))
 return p,a

def same(a,b):assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes();return a.size

def run():
 r=np.random.default_rng(31);codec=checks=updates=rejects=0
 for b in range(33):
  for n in (0,1,2,7,31,64,65,257,4099):
   a=r.integers(0,1<<b,n,dtype=np.uint32) if b else np.zeros(n,np.uint32);o=np.empty_like(a);assert L.codec31(a.ctypes.data,n,b,o.ctypes.data);codec+=same(a,o)
 for dt in (np.float32,np.float64):
  for kind in ('forest','wide','dag','chain','star'):
   for seed in (1,2):
    r=np.random.default_rng(seed);p,a=make(r,129,dt,kind);a[:,:,:3]+=r.uniform(-.001,.001,(129,3,3)).astype(dt)
    perm=r.permutation(len(a));inv=np.argsort(perm);p=[tuple(int(inv[j]) for j in p[i]) for i in perm];a=a[perm].copy()
    m=max((j for ps in p for j in ps),default=0).bit_length()
    for width in (m, min(32,m+1),32):
     e=DAG(p,a,width);x=a.copy();checks+=same(e.snapshot(),ref(p,x))
     for t in range(12):
      ids=r.choice(len(x),[0,1,4,32,len(x)][t%5],replace=False);v=x[ids].copy();v[:,:,3]=r.uniform(-.05,.05,(len(ids),3));x[ids]=v;e.update(ids,v,1+t%4,bool(t%2),1);checks+=same(e.snapshot(),ref(p,x));updates+=1
     for ids,v in (([0,0],x[:2]),([0,1],np.full((2,3,4),np.nan,dt))):
      before=e.snapshot();local=e.snapshot(True)
      try:e.update(ids,v,4,True,1);raise AssertionError('accepted invalid')
      except ValueError:rejects+=1
      checks+=same(e.snapshot(),before)+same(e.snapshot(True),local)
     e.close()
  p=[(),(0,),(1,),()];a=np.zeros((4,3,4),dt);a[:,:,:3]=np.eye(3,dtype=dt);e=DAG(p,a);before=e.snapshot();v=a[:2].copy();v[:,:,:3]*=dt(1e10)
  for t in (1,4):
   for dirty in (False,True):
    try:e.update([0,1],v,t,dirty,1);raise AssertionError('overflow accepted')
    except ValueError:rejects+=1
    checks+=same(e.snapshot(),before)+same(e.snapshot(True),a)
    e.update([0],a[:1],t,dirty,1);checks+=same(e.snapshot(),before)
  e.close()
 out=dict(codec_values=codec,checks=checks,updates=updates,rejects=rejects);Path('test_results.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':run()

import numpy as np,json
from dag import DAG,topology
from pathlib import Path

def ref(parents,local):
 _,_,order=topology(parents);out=np.empty_like(local)
 def mul(a,b):
  v=(a[:,0,None]*b[0]+a[:,1,None]*b[1])+a[:,2,None]*b[2];v[:,3]+=a[:,3];return v
 for i in order:
  p=parents[i]
  if not p:out[i]=local[i];continue
  a=out[p[0]]
  for j in p[1:]:a=mul(a,out[j])
  out[i]=mul(a,local[i])
 return out

def same(a,b):
 assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes();return a.size

def make(r,n,d,kind):
 a=np.zeros((n,3,4),dtype=d);a[:,:,:3]=np.eye(3,dtype=d);a[:,:,3]=r.integers(-4,5,(n,3)).astype(d)/16
 p=[]
 for i in range(n):
  if kind=='forest':ps=[] if i%16==0 else [i-1]
  elif kind=='chain':ps=[i-1] if i else []
  elif kind=='wide':ps=[] if i<max(1,n//4) else [int(r.integers(max(1,n//4)))]
  else:
   # parents from preceding levels; bounded depth avoids exponential growth
   block=i//32;ps=list(r.choice(np.arange((block-1)*32,block*32),size=min(2,32),replace=False)) if block and block%5 else []
  p.append(tuple(ps))
 return p,a

def run():
 checks=updates=rejects=topologies=0
 for d in (np.float32,np.float64):
  for seed in (29,51,99):
   r=np.random.default_rng(seed)
   for kind in ('forest','chain','wide','dag'):
    p,a=make(r,129,d,kind);a[:,:,:3]+=r.uniform(-.005,.005,(len(a),3,3)).astype(d)
    # randomly relabel node IDs while retaining dependency order semantics
    perm=r.permutation(len(a));inv=np.argsort(perm);p=[tuple(int(inv[j]) for j in p[i]) for i in perm];a=a[perm].copy();e=DAG(p,a)
    checks+=same(e.snapshot(),ref(p,a))
    for step in range(36):
     ids=r.choice(len(a),[0,1,3,12,64,len(a)][step%6],replace=False);v=a[ids].copy();v[:,:,3]=r.uniform(-.1,.1,(len(ids),3)).astype(d);a[ids]=v
     e.update(ids,v,('sparse','scan','full','auto')[step%4]);checks+=same(e.snapshot(),ref(p,a));updates+=1
    # replace with a new graph, append and remove a node via atomic rebuild
    p2=[() for _ in p];p2[0]=(1,);p2[2]=(0,1);e.replace_topology(p2);checks+=same(e.snapshot(),ref(p2,a));topologies+=1
    p3=p2+[(2,)];a3=np.concatenate([a,a[:1]]);e.replace_topology(p3,a3);checks+=same(e.snapshot(),ref(p3,a3));topologies+=1
    e.replace_topology(p2,a);checks+=same(e.snapshot(),ref(p2,a));topologies+=1
    old=e.snapshot();oldl=e.snapshot(True)
    bad=a[:2].copy();bad[1,0,0]=np.nan
    for fn in (lambda:e.update([0,1],bad),lambda:e.update([0,0],a[:2]),lambda:e.update([-1],a[:1]),lambda:e.replace_topology([(i,) for i in range(len(a))]),lambda:e.update([len(a)],a[:1])):
     try:fn();raise AssertionError('invalid accepted')
     except ValueError:rejects+=1
     checks+=same(e.snapshot(),old)+same(e.snapshot(True),oldl)
    e.close()
  # overflow after some nodes evaluated: ensure rollback of both local/world
  a=np.zeros((4,3,4),dtype=d);a[:,:,:3]=np.eye(3,dtype=d);e=DAG([(),(0,),(1,),()],a);before=e.snapshot();v=a[:2].copy();v[:,:,:3]=d(1e10)
  for mode in ('sparse','scan','full'):
   try:e.update([0,1],v,mode);raise AssertionError('overflow accepted')
   except ValueError:rejects+=1
   checks+=same(e.snapshot(),before)+same(e.snapshot(True),a)
  e.close()
 result=dict(checks=checks,updates=updates,rejects=rejects,topology_replacements=topologies);Path('test_results.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run()

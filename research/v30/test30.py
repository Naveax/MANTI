import numpy as np,json,sys
from pathlib import Path
from dag30 import DAG
sys.path.insert(0,str(Path(__file__).parent/'v29'))
from test29 import ref,make,same

def run():
 checks=updates=edits=rebuilds=rejects=0
 for dt in (np.float32,np.float64):
  for seed in (30,31,32):
   r=np.random.default_rng(seed)
   for kind in ('forest','chain','wide','dag'):
    n=129;p,a=make(r,n,dt,kind);a[:,:,:3]+=r.uniform(-.002,.002,(n,3,3)).astype(dt);e=DAG(p,a)
    for t in range(48):
     if t%3==0:
      i=int(r.integers(1,n));ps=tuple(int(x) for x in r.choice(i,int(r.integers(0,min(3,i)+1)),replace=False));s=e.edit_parents(i,ps);p[i]=ps;edits+=1;rebuilds+=s['mode']=='rebuild'
     else:
      c=[0,1,4,30,n][t%5];ids=r.choice(n,c,replace=False);v=a[ids].copy();v[:,:,3]=r.uniform(-.05,.05,(c,3));a[ids]=v;e.update(ids,v,'budget',budget=[1,3,17,n][t%4]);updates+=1
     checks+=same(e.snapshot(),ref(p,a))+same(e.snapshot(True),a)
    for i,ps in ((0,(0,)),(1,(0,0)),(1,(-1,)),(n,()),(1,(n,))):
     try:e.edit_parents(i,ps);raise AssertionError('accepted invalid')
     except ValueError:rejects+=1
     checks+=same(e.snapshot(),ref(p,a))
    e.close()
  # Explicit valid order reversal, cycle rejection, overflow rollback after edits.
  a=np.zeros((4,3,4),dtype=dt);a[:,:,:3]=np.eye(3,dtype=dt);p=[(),(),(0,), (2,)];e=DAG(p,a)
  s=e.edit_parents(0,(1,));assert s['mode']=='rebuild';p[0]=(1,);rebuilds+=1;edits+=1;checks+=same(e.snapshot(),ref(p,a))
  try:e.edit_parents(1,(3,));raise AssertionError('cycle accepted')
  except ValueError:rejects+=1
  checks+=same(e.snapshot(),ref(p,a));e.close()
  a[:,:,:3]=np.eye(3,dtype=dt);a[0,:,:3]*=dt(1e6);a[1,:,:3]*=dt(1e6);p=[(),(),(1,),()];e=DAG(p,a);before=e.snapshot()
  try:e.edit_parents(1,(0,));raise AssertionError('overflow accepted')
  except ValueError:rejects+=1
  checks+=same(e.snapshot(),before)+same(e.snapshot(True),a);assert e.parents==p
  # verify adjacency rollback on a subsequent patch
  v=a[:1].copy();v[:,:,3]=1;e.update([0],v,'budget',budget=1);a[0]=v[0];checks+=same(e.snapshot(),ref(p,a));updates+=1;e.close()
 result=dict(checks=checks,updates=updates,edits=edits,rebuilds=rebuilds,rejects=rejects);Path('test_results.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run()

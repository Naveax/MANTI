import numpy as np,json
from pathlib import Path
from adaptive31 import AdaptiveDAG
from dag30 import DAG as Old
from test31 import make,same
checks=updates=edits=rejects=compact=mutable=0
for dt in (np.float32,np.float64):
 for kind in ('wide','forest','dag','chain','star'):
  for profile in ('small','full'):
   rng=np.random.default_rng(313);p,a=make(rng,8195,dt,kind);e=AdaptiveDAG(p,a,kind,profile);ref=Old(p,a);compact+=e.mode=='compact';mutable+=e.mode=='mutable'
   for c in (0,1,81,8195):
    ids=rng.choice(len(a),c,replace=False);v=a[ids].copy();v[:,:,3]+=dt(.015625);a[ids]=v;e.update(ids,v);ref.update(ids,v,'full');checks+=same(e.snapshot(),ref.snapshot());updates+=1
   before=e.snapshot();mode=e.mode
   try:e.edit_parents(0,(0,));raise AssertionError('accepted cycle')
   except ValueError:rejects+=1
   assert e.mode==mode;checks+=same(e.snapshot(),before)
   e.edit_parents(8194,(0,));ref.edit_parents(8194,(0,));assert e.mode=='mutable';checks+=same(e.snapshot(),ref.snapshot());edits+=1
   v=a[:1].copy();v[:,:,3]+=dt(.125);e.update([0],v);ref.update([0],v,'full');checks+=same(e.snapshot(),ref.snapshot());updates+=1;e.close();ref.close()
# Explicit zero-bit parent storage, no duplicate graph adjacency in native compact backend.
p=[(),(0,),(0,)];a=np.zeros((3,3,4),np.float64);a[:,:,:3]=np.eye(3);e=AdaptiveDAG(p,a,policy='compact_indices');assert e.engine.bits==0 and e.engine.parent_bytes==8;checks+=same(e.snapshot(),a);e.close()
result=dict(checks=checks,updates=updates,edits=edits,rejects=rejects,compact=compact,mutable=mutable);Path('integration_results.json').write_text(json.dumps(result,indent=2));print(result)

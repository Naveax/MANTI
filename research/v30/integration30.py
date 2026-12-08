import json,sys
from pathlib import Path
import numpy as np
from dag30 import DAG
from profile30 import Selector
sys.path.insert(0,str(Path(__file__).parent/'v29'))
from test29 import make,same
from dag import DAG as Old

def run():
 s=Selector();checks=updates=0
 for dt in (np.float32,np.float64):
  for kind in ('forest','chain','dag'):
   for n in (129,8195):
    r=np.random.default_rng(304);p,a=make(r,n,dt,kind);new=DAG(p,a);old=Old(p,a)
    for c in (0,1,9,82,min(410,n),n):
     ids=r.choice(n,c,replace=False);v=a[ids].copy();v[:,:,3]+=dt(.125);a[ids]=v
     s.update(new,ids,v,kind);old.update(ids,v,'full');checks+=same(new.snapshot(),old.snapshot());updates+=1
    new.close();old.close()
 result=dict(checks=checks,updates=updates,accepted_profiles=len(s.profiles));print(result);Path('integration_results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()

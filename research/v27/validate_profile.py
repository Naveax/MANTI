import json
from pathlib import Path
import numpy as np
from bench27 import run,scene,changed,same,reference
from profile27 import Adaptive,plan
v=json.loads(Path('results.json').read_text());profiles={};results=[];checks=0
for c in v['cases']:
 # A constant-group bypass is identical in both candidates. Never infer gain there.
 ratios=[sum(r['ns']['old'] for r in t['rows'])/sum(r['ns']['selected'] for r in t['rows']) for t in c['hold']]
 mask=c['mask'] if c['kind']!='constant' and min(ratios)>=1.05 else 0
 profiles[c['dtype']+':'+c['kind']]=mask
Path('profile.json').write_text(json.dumps(profiles,indent=2))
for c in v['cases']:
 d=getattr(np,c['dtype']);kind=c['kind'];mask=profiles[c['dtype']+':'+kind];r=run(535,d,kind,256,reps=9,mask=mask);results.append(r);checks+=r['checks'];ratio=sum(t['ns']['old'] for t in r['rows'])/sum(t['ns']['selected'] for t in r['rows']);print(c['dtype'],kind,mask,round(ratio,3),flush=True)
 # Additional unseen data and sequence using actual profile wrapper.
 x,w,j,g,m,rng=scene(636,d,65539,256,128,kind);a=Adaptive(x,w,j,g,128,kind);assert a.mask==mask
 for k in (0,1,3,8,24,64,128,0):
  m=changed(m,rng,k);a.update(m);same(a.result(),reference(x,w,j,g,m));checks+=len(x)*3
 a.close()
assert plan(np.float32,5,4,3,'random',256)==0
Path('profile_validation.json').write_text(json.dumps(dict(checks=checks,results=results),indent=2))
print('checks',checks)

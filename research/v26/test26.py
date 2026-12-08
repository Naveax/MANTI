import json,time
import numpy as np
from bench26 import scene,series,same,reference,run_case
from engine26 import Engine
from adaptive import Adaptive,plan
checks=0;scenarios=0;rejected=0
for d in (np.float32,np.float64):
 for n in (1,3,7,8,9,31,257,1025):
  for block in (1,3,17,64,255,1024):
   x,w,j,g,m,r=scene(777+n,d,n,11,7,'grid');x[::3,0]=d(-0.0);x[::5,1]=np.nextafter(d(0),d(1));w[0]=0;j[0]=0
   a=Engine(x,w,j,g,7,block)
   for count in (0,1,7,0,3,0):
    new=series(m,r,count);q,c=a.update(new,.4,17);same(a.result(),reference(x,w,j,g,new));checks+=n*3;scenarios+=1
    if count==0 and np.array_equal(m,new) and scenarios%6 in (4,0):assert q==c==0
    m=new
   prior=a.result()
   for bad in (np.full_like(m,np.nan),np.full_like(m,np.inf),np.full_like(m,1e20),m[:1]):
    try:a.update(bad);raise AssertionError('accepted invalid')
    except ValueError:rejected+=1
    same(a.result(),prior);checks+=n*3
   a.close()
# Verify selector choices with new seed and reference; no timing claim from this test.
selected=[]
for d in (np.float32,np.float64):
 for kind in ('constant','grid','random'):
  x,w,j,g,m,r=scene(103,d,65539,256,128,kind)
  for policy in ('speed','memory'):
   a=Adaptive(x,w,j,g,128,kind,10000,policy);selected.append((d.__name__,kind,policy,a.backend))
   for count in (0,1,6,32,128,0):
    m=series(m,r,count);a.update(m);same(a.result(),reference(x,w,j,g,m));checks+=len(x)*3;scenarios+=1
   a.close()
# Third dataset benchmark of potentially faster FP64 constant profile, same shape.
_,cfg=plan(np.float64,65539,256,128,'constant',10000)
third=run_case(103,np.float64,65539,256,128,'constant',cfg['block'],cfg['tile'],cfg['threshold'],9)
checks+=third['checks'];print('checks',checks,'scenarios',scenarios,'rejected',rejected,'selected',selected);print('third',[r['speed'] for r in third['rows']]);print('third total',sum(r['ms']['v24'] for r in third['rows'])/sum(r['ms']['v26'] for r in third['rows']))
open('test_results.json','w').write(json.dumps(dict(checks=checks,scenarios=scenarios,rejected=rejected,selected=selected,third=third),indent=2))

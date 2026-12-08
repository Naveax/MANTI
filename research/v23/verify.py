import numpy as np,json
from engine import Engine,reference,MODES
from pathlib import Path
rng=np.random.default_rng(20261207);runs=0;coords=0;invalid=0;exception=0;unused=0
for dt in (np.float32,np.float64):
 for n in (1,3,4,7,8,9,15,16,17,31,33,257,1025):
  G,J=7,9;x=rng.normal(size=(n,3)).astype(dt);x.flat[0]=-0.;x.flat[-1]=np.nextafter(dt(0),dt(1));w=rng.normal(size=(G,4)).astype(dt);w[0]=[0.,-0.,.25,.75];j=rng.integers(0,J-1,size=(G,4),dtype=np.uint32);j[0]=[1,1,1,1];g=rng.integers(0,G,size=n,dtype=np.uint32)
  for order in ('random','cluster'):
   if order=='cluster':g.sort()
   for mode in MODES:
    e=Engine(x,w,j,g,J,threshold=.3);m=rng.normal(size=(J,3,4)).astype(dt)
    for frame in range(9):
     if frame==1:m[-1,0,0]+=dt(1) # unused joint
     elif frame==2:m[1,0,0]=-0.
     elif frame==3:m[1,0,0]=0.
     elif frame in (4,5,6):m[frame%J]=rng.normal(size=(3,4)).astype(dt)
     elif frame==7:m=rng.normal(size=(J,3,4)).astype(dt)
     stats=e.update(m,mode);z=e.result();ref=reference(x,w,j,g,m);assert z.tobytes()==ref.tobytes(),(dt,n,mode,frame);runs+=1;coords+=z.size
     if frame==1 and mode not in ('dense','group','group_fast'):assert stats[0]==0;unused+=1
     if frame==8 and mode not in ('dense','group','group_fast'):assert stats[0]==0
    old=e.result();new=old.copy();new.fill(0);assert e.result().tobytes()==old.tobytes()
    for bad in (m[:1],m.astype(np.int64),m.reshape(-1)):
     try:e.update(bad,mode);raise AssertionError('accepted bad matrix')
     except ValueError:invalid+=1
     assert e.result().tobytes()==old.tobytes()
    e.close()
 # Overflow / NaN / Inf inputs force ordered dense fallback; NaN payload equivalence tested against native dense, not NumPy.
 x=np.ones((33,3),dtype=dt);w=np.ones((2,4),dtype=dt);j=np.zeros((2,4),dtype=np.uint32);g=np.zeros(33,dtype=np.uint32);m=np.ones((2,3,4),dtype=dt)
 for bad in (dt(np.inf),dt(np.nan),dt(np.finfo(dt).max)):
  mm=m.copy();mm[0,0,0]=bad;dense=Engine(x,w,j,g,2);dense.update(mm,'dense');ref=dense.result();dense.close()
  for mode in MODES:
   if mode=='dense':continue
   e=Engine(x,w,j,g,2);e.update(m,mode);stat=e.update(mm,mode);assert stat[2]==0;assert e.result().tobytes()==ref.tobytes();exception+=1;e.update(m,mode);assert e.result().tobytes()==reference(x,w,j,g,m).tobytes();e.close()
 # invalid static schema
 for args in ((x,w,j+2,g,2),(x,w,j,g+2,2),(x,w,j,g,0),(x,w.astype(np.int32),j,g,2),(x[:0],w,j,g[:0],2)):
  try:Engine(*args);raise AssertionError('accepted bad input')
  except ValueError:invalid+=1
r=dict(frames=runs,coordinate_comparisons=coords,invalid=invalid,exception_fallback=exception,unused_joint_checks=unused,modes=list(MODES));Path('verify_results.json').write_text(json.dumps(r,indent=2));print(r)

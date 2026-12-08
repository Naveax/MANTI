import sys,time,json,statistics,platform
from pathlib import Path
import numpy as np
from engine26 import Engine
sys.path.insert(0,str(Path(__file__).with_name('baseline')))
from grouped import Grouped
from engine import reference

def same(a,b):assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def scene(seed,d,n,G,J,kind):
 r=np.random.default_rng(seed);g=r.integers(G,size=n,dtype=np.uint32);j=r.integers(J,size=(G,4),dtype=np.uint32);w=r.uniform(-1,1,(G,4)).astype(d)
 if kind=='constant': x=np.array(r.integers(-10,11,(G,3))[g],dtype=d)/d(8)
 elif kind=='grid':x=r.integers(-128,129,(n,3)).astype(d)/d(16)
 else:x=r.normal(size=(n,3)).astype(d)
 m=r.normal(size=(J,3,4)).astype(d);return x,w,j,g,m,r

def series(m,r,count):
 a=m.copy();idx=r.choice(len(m),count,replace=False);a[idx]=r.normal(size=(count,3,4)).astype(m.dtype);return a

def run_case(seed,d,n,G,J,kind,block,tile,threshold,reps=5):
 x,w,j,g,m,r=scene(seed,d,n,G,J,kind);t=time.perf_counter_ns();a=Engine(x,w,j,g,J,block);prep=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();b=Grouped(x,w,j,g,J,threshold=.35);baseprep=(time.perf_counter_ns()-t)/1e6
 base_lower=sum(v.nbytes for v in (b.x,b.y,b.w,b.j,b.g))+6*n*x.itemsize+8*n
 a.update(m,threshold,tile);b.update(m,'adaptive_gather');same(a._y,reference(x,w,j,g,m));same(a._y,b.y);checks=n*6;rows=[]
 for count in [0,1,max(1,J//20),J//4,J]:
  times={'v24':[],'v26':[]};affected=[];computed=[]
  for rep in range(reps):
   new=series(m,r,count);a.update(m,threshold,tile);b.update(m,'adaptive_gather');order=['v24','v26'];r.shuffle(order)
   for name in order:
    t=time.perf_counter_ns()
    if name=='v24':b.update(new,'adaptive_gather')
    else:q,c=a.update(new,threshold,tile)
    times[name].append(time.perf_counter_ns()-t)
   same(a._y,b.y);same(a._y,reference(x,w,j,g,new));checks+=n*6;affected.append(q);computed.append(c);assert c>=q
  med={k:statistics.median(v)/1e6 for k,v in times.items()};rows.append(dict(changed=count,ms=med,speed=med['v24']/med['v26'],affected=affected,computed=computed,raw_ns=times))
 result=dict(seed=seed,dtype=d.__name__,n=n,G=G,J=J,kind=kind,block=block,tile=tile,threshold=threshold,prep_ms=prep,baseprep_ms=baseprep,payload=a.payload,memory=a.memory,base_lower=base_lower,checks=checks,rows=rows);a.close();b.close();return result

def main():
 cases=[]
 for d in (np.float32,np.float64):
  for kind in ('constant','grid','random'):
   train=[]
   for block in (64,256,1024):
    for tile in (64,256):
     for threshold in (.25,.75):
      v=run_case(17,d,8195,64,32,kind,block,tile,threshold,2);train.append(v)
   best=min(train,key=lambda v:sum(r['ms']['v26'] for r in v['rows']));print(d.__name__,kind,'chosen',best['block'],best['tile'],best['threshold'],flush=True)
   hold=[run_case(seed,d,65539,256,128,kind,best['block'],best['tile'],best['threshold']) for seed in (81,92)]
   cases.append(dict(train=train,chosen={k:best[k] for k in ('block','tile','threshold')},holdout=hold));print('holdout',[[round(r['speed'],2) for r in v['rows']] for v in hold],flush=True)
   Path('results.json').write_text(json.dumps(dict(cpu=platform.processor(),cases=cases),indent=2))
if __name__=='__main__':main()

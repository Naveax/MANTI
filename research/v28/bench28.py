import json,time,statistics as st,platform
from pathlib import Path
import numpy as np
from engine27 import Engine as Old
from engine28 import Engine as New
from hierarchy import Hierarchy,HierarchicalEngine,topology
from engine import reference as ref

def same(a,b):
 assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes();return a.size

def geo(seed,d,kind,n=32771):
 r=np.random.default_rng(seed);g=r.integers(256,size=n,dtype=np.uint32);j=r.integers(128,size=(256,4),dtype=np.uint32);w=r.uniform(-1,1,(256,4)).astype(d)
 x=(r.integers(-10,11,(256,3))[g]/8 if kind=='constant' else r.integers(-128,129,(n,3))/16 if kind=='grid' else r.normal(size=(n,3))).astype(d);m=r.normal(size=(128,3,4)).astype(d);ids=np.argsort(g,kind='stable');old=Old(x,w,j,g,128);new=New(x,w,j,g,128,grouped=True);mask=(14 if d==np.float32 else 12) if kind=='random' else 0
 rows=[];checks=0;methods=['old','grouped','old_copy','grouped_copy']
 for c in (0,1,8,32,128):
  samples={k:[] for k in methods}
  for _ in range(5):
   a=m.copy();i=r.choice(128,c,replace=False);a[i]=r.normal(size=(c,3,4)).astype(d);expected=ref(x,w,j,g,a);eg=expected[ids]
   for k in r.permutation(methods):
    e=old if k.startswith('old') else new;e.update(m,.35,256,mask);t=time.perf_counter_ns();e.update(a,.35,256,mask);out=e.result() if k.endswith('copy') else e._y;samples[k].append(time.perf_counter_ns()-t);checks+=same(out,eg if k=='grouped' else expected)
  rows.append(dict(count=c,ns={k:st.median(v) for k,v in samples.items()},samples=samples))
 result=dict(seed=seed,dtype=d.__name__,kind=kind,n=n,checks=checks,rows=rows,mem=[old.memory,new.memory]);old.close();new.close();return result

def href(parent,local):
 p,order=topology(parent);out=np.empty_like(local)
 for i in order:
  if p[i]<0:out[i]=local[i];continue
  a=out[p[i]];b=local[i];z=(a[:,0,None]*b[0]+a[:,1,None]*b[1])+a[:,2,None]*b[2];z[:,3]+=a[:,3];out[i]=z
 return out

def forest(r,n,kind):
 p=np.arange(n,dtype=np.int32);p[0]=-1
 if kind=='tree':p[1:]=(p[1:]-1)//4
 elif kind=='forest':p[1:]=np.where(p[1:]%32==0,-1,(p[1:]//32)*32)
 else:p[1:]-=1
 perm=r.permutation(n);inv=np.argsort(perm);return np.where(p[perm]<0,-1,inv[np.maximum(p[perm],0)]).astype(np.int32)

def local_m(r,n,d):
 m=np.zeros((n,3,4),dtype=d);m[:,:,:3]=np.eye(3,dtype=d);m[:,:,3]=r.uniform(-1,1,(n,3)).astype(d);return m

def hier(seed,d,kind,n=1024):
 r=np.random.default_rng(seed);p=forest(r,n,kind);m=local_m(r,n,d);h=Hierarchy(p,d);b=Hierarchy(p,d);h.update(m);b.update(m);rows=[];checks=0
 for c in (0,1,n//100,n//4,n):
  samples={'full':[],'incremental':[]};counts=[]
  for _ in range(5):
   a=m.copy();i=r.choice(n,c,replace=False);a[i,:,3]=r.uniform(-1,1,(c,3)).astype(d);expected=href(p,a)
   for name in r.permutation(list(samples)):
    e=b if name=='full' else h;e.update(m,force=name=='full');t=time.perf_counter_ns();k=e.update(a,force=name=='full');samples[name].append(time.perf_counter_ns()-t);checks+=same(e.world,expected)
    if name=='incremental':counts.append(k)
  rows.append(dict(count=c,ns={k:st.median(v) for k,v in samples.items()},samples=samples,recomputed=counts))
 return dict(seed=seed,dtype=d.__name__,kind=kind,n=n,rows=rows,checks=checks)

def main():
 results={'cpu':platform.processor(),'geometry':[],'hierarchy':[]}
 for group,fn,kinds in [('geometry',geo,['constant','grid','random']),('hierarchy',hier,['tree','forest','chain'])]:
  for d in (np.float32,np.float64):
   for kind in kinds:
    for seed in (31,71,111) if group=='geometry' else (31,71):
     a=fn(seed,d,kind);results[group].append(a);s=lambda k:sum(v['ns'][k] for v in a['rows']);ratios=[s('old')/s('grouped'),s('old_copy')/s('grouped_copy')] if group=='geometry' else [s('full')/s('incremental')];print(group,d.__name__,kind,seed,ratios,flush=True);Path('results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()

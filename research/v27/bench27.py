import sys,time,json,statistics,platform
from pathlib import Path
import numpy as np
from engine26 import Engine as Old
from engine27 import Engine as New
sys.path.insert(0,str(Path(__file__).with_name('previous')/'baseline'))
from engine import reference

def scene(seed,d,n,G,J,kind):
 r=np.random.default_rng(seed);g=r.integers(G,size=n,dtype=np.uint32);j=r.integers(J,size=(G,4),dtype=np.uint32);w=r.uniform(-1,1,(G,4)).astype(d)
 if kind=='constant': x=r.integers(-10,11,(G,3))[g].astype(d)/d(8)
 elif kind=='grid': x=r.integers(-128,129,(n,3)).astype(d)/d(16)
 else:x=r.normal(size=(n,3)).astype(d)
 m=r.normal(size=(J,3,4)).astype(d);return x,w,j,g,m,r

def same(a,b):assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def changed(m,r,count):
 a=m.copy();idx=r.choice(len(m),count,replace=False);a[idx]=r.normal(size=(count,3,4)).astype(m.dtype);return a

def run(seed,d,kind,block,n=65539,G=256,J=128,reps=5,mask=None):
 x,w,j,g,m,r=scene(seed,d,n,G,J,kind);old=Old(x,w,j,g,J,block);new=New(x,w,j,g,J,block);methods=['old','tile','direct'] if mask is None else ['old','selected'];masks={'tile':0,'direct':15,'selected':mask};checks=0;rows=[]
 def update(name,mat):return old.update(mat,.35,256) if name=='old' else new.update(mat,.35,256,masks[name])
 for count in (0,1,3,8,24,64,J):
  samples={k:[] for k in methods};buckets=[]
  for rep in range(reps):
   mat=changed(m,r,count);ref=reference(x,w,j,g,mat);order=methods.copy();r.shuffle(order)
   for name in order:
    update(name,m);t=time.perf_counter_ns();a,c=update(name,mat);samples[name].append(time.perf_counter_ns()-t);same(old._y if name=='old' else new._y,ref);checks+=n*3
    if name=='old':buckets.append(0 if a/n<=.05 else 1 if a/n<=.25 else 2 if a/n<=.75 else 3)
  med={k:statistics.median(v) for k,v in samples.items()};rows.append(dict(count=count,ns=med,samples=samples,buckets=buckets))
 out=dict(seed=seed,dtype=d.__name__,kind=kind,block=block,n=n,checks=checks,rows=rows,mem_old=old.memory,mem_new=new.memory,mask=mask);old.close();new.close();return out

def select(tr):
 result=0
 for b in range(4):
  ratios=[]
  for case in tr:
   a=t=0
   for row in case['rows']:
    if row['count'] and max(set(row['buckets']),key=row['buckets'].count)==b:
     a+=row['ns']['direct'];t+=row['ns']['tile']
   if a:ratios.append(t/a)
  if len(ratios)==len(tr) and min(ratios)>=1.05:result|=1<<b
 return result

def main():
 cases=[]
 for d in (np.float32,np.float64):
  for kind in ('constant','grid','random'):
   train=[run(s,d,kind,256,reps=5) for s in (131,232)];mask=select(train);hold=[run(s,d,kind,256,reps=7,mask=mask) for s in (333,434)];v=dict(dtype=d.__name__,kind=kind,train=train,mask=mask,hold=hold);cases.append(v)
   print(d.__name__,kind,'mask',mask,'train direct',[round(sum(r['ns']['tile'] for r in t['rows'])/sum(r['ns']['direct'] for r in t['rows']),3) for t in train],'hold',[round(sum(r['ns']['old'] for r in t['rows'])/sum(r['ns']['selected'] for r in t['rows']),3) for t in hold],flush=True)
   Path('results.json').write_text(json.dumps(dict(cpu=platform.processor(),cases=cases),indent=2))
if __name__=='__main__':main()

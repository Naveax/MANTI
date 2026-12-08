import time, json, random, platform
from pathlib import Path
import numpy as np
from engine import Engine,reference
RATES=[0,.001,.01,.05,.1,.25,.5,1.]
MODES=['dense','group','group_fast','sparse','scan','sparse_fast','scan_fast']
SCENES=[(65537,256,256,'cluster','fp32'),(262147,4096,256,'random','fp32'),(262147,4096,256,'cluster','fp64'),(65537,512,128,'hub','fp64')]
def scene(spec,seed):
 n,G,J,layout,typ=spec;r=np.random.default_rng(seed);d=np.float32 if typ=='fp32' else np.float64
 x=r.normal(size=(n,3)).astype(d);w=r.random((G,4)).astype(d);w/=w.sum(1,keepdims=True);j=r.integers(0,J,(G,4),dtype=np.uint32);g=r.integers(0,G,n,dtype=np.uint32)
 if layout=='cluster':g.sort()
 if layout=='hub':j[:,0]=0
 return x,w,j,g,J

def run(spec,seed,modes,threshold=.3,reps=5):
 data=scene(spec,seed);x,w,j,g,J=data;r=np.random.default_rng(seed+77);m=r.normal(size=(J,3,4)).astype(x.dtype);eng={k:Engine(*data,threshold=threshold) for k in modes};records=[];count=0;order=random.Random(seed)
 for e in eng.values():e.update(m)
 for rate in RATES:
  timings={k:[] for k in modes};dirty=[];used=[]
  for rep in range(reps):
   ids=r.choice(J,round(J*rate) if rate==0 else max(1,round(J*rate)),replace=False)
   # Hub joint explicitly tested on first nonzero frame, rather than hidden in random sampling.
   if spec[3]=='hub' and rate and rep==0 and 0 not in ids:ids[0]=0
   m[ids]=r.normal(size=(len(ids),3,4)).astype(x.dtype)
   keys=list(modes);order.shuffle(keys);stats={}
   for k in keys:
    t=time.perf_counter_ns();stats[k]=eng[k].update(m,k);timings[k].append((time.perf_counter_ns()-t)/1e6)
   ref=reference(x,w,j,g,m) if rep==0 else eng[modes[0]].result()
   for k in modes:
    out=eng[k].result();assert out.tobytes()==ref.tobytes(),(spec,rate,k,rep);count+=out.size
   q=next((stats[k] for k in modes if k not in ('dense','group','group_fast')),stats[modes[0]]);dirty.append(q[0]/len(x));used.append(q[2])
  records.append({'rate':rate,'dirty':dirty,'used':used,'samples_ms':timings,'median_ms':{k:float(np.median(v)) for k,v in timings.items()}})
 for e in eng.values():e.close()
 return records,count

def fit(rows):
 full=['dense','group','group_fast'];base=min(full,key=lambda k:sum(sum(r['samples_ms'][k]) for r in rows));cost0=sum(sum(r['samples_ms'][base]) for r in rows)
 best=(cost0,base,0.)
 choices=[('dense','sparse','adaptive'),('group','sparse','adaptive_group'),('dense','scan','adaptive_scan'),('group','scan','adaptive_scan_group'),('dense','sparse_fast','adaptive_fast'),('group_fast','sparse_fast','adaptive_fast_group'),('dense','scan_fast','adaptive_scan_fast'),('group_fast','scan_fast','adaptive_scan_fast_group')]
 for dense,sparse,mode in choices:
  for t in [0,.001,.005,.01,.02,.04,.06,.1,.15,.2,.3,.4,.5,.65,.8,.9,1.01]:
   cost=sum(r['samples_ms'][sparse if a<t or a==0 else dense][i] for r in rows for i,a in enumerate(r['dirty']))
   if cost<best[0]*.995:best=(cost,mode,t)
 return base,best[1],best[2]
def main():
 total=0;out=[]
 for i,s in enumerate(SCENES):
  tr,c=run(s,100+i,MODES);total+=c;dense,mode,t=fit(tr)
  ev,c=run(s,400+i,list(dict.fromkeys(['dense','group','group_fast',mode])),t,reps=7);total+=c
  for r in ev:
   m=r['median_ms'];r['previous_baseline_ms']=min(m['dense'],m['group']);r['baseline_ms']=min(m['dense'],m['group'],m['group_fast']);r['selected_ms']=m[mode];r['speedup']=r['baseline_ms']/r['selected_ms'];r['combined_speedup']=r['previous_baseline_ms']/r['selected_ms']
  out.append(dict(scene=s,baseline=dense,mode=mode,threshold=t,train=tr,eval=ev));print(s,mode,t,[(r['rate'],round(r['speedup'],2)) for r in ev],flush=True)
 result={'cpu':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()),'numpy':np.__version__,'coordinate_comparisons':total,'scenes':out};Path('results.json').write_text(json.dumps(result,indent=2));print('PASS',total,flush=True)
if __name__=='__main__':main()

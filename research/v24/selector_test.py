"""Offline per-workload selection, independent seed; no per-frame backend switching."""
import numpy as np,json,time,random
from pathlib import Path
from grouped import Grouped
from engine import Engine,reference
from bench import scene
rows=json.loads(Path('gather_results.json').read_text())['scenes'];res=[];checks=0
for i,row in enumerate(rows):
 s=row['scene'];r=np.random.default_rng(3000+i);data=scene(s,4000+i);x,w,j,g,J=data;m=r.normal(size=(J,3,4)).astype(x.dtype)
 scores={k:sum(a['ms'][k] for a in row['results']) for k in row['results'][0]['ms']};old=min((k for k in scores if not k.startswith('v24')),key=scores.get);candidate=min(scores,key=scores.get);chosen=candidate if scores[candidate]<.95*scores[old] else old
 def make(k):return Grouped(*data) if k.startswith('v24') else Engine(*data)
 es={k:make(k) for k in dict.fromkeys([old,chosen])};times=[]
 for k,e in es.items():e.update(m,k.removeprefix('v24_'))
 for rate in (0,.004,.01,.05,.1,.25,.5,1):
  t={k:[] for k in es}
  for rep in range(5):
   ids=r.choice(J,round(rate*J),replace=False);m[ids]=r.normal(size=(len(ids),3,4)).astype(x.dtype);order=list(es);random.Random(i*100+rep).shuffle(order)
   for k in order:
    st=time.perf_counter_ns();es[k].update(m,k.removeprefix('v24_'));t[k].append((time.perf_counter_ns()-st)/1e6)
   ref=reference(x,w,j,g,m) if rep==0 else es[old].result()
   for e in es.values():assert e.result().tobytes()==ref.tobytes();checks+=1
  times.append({'rate':rate,'ms':{k:float(np.median(v)) for k,v in t.items()}})
 ratio=sum(a['ms'][old] for a in times)/sum(a['ms'][chosen] for a in times);res.append({'scene':s,'reference':old,'chosen':chosen,'ratio':ratio,'times':times,'train_scores':scores});print(s,old,chosen,round(ratio,3),flush=True)
 for e in es.values():e.close()
Path('selector_results.json').write_text(json.dumps({'frame_checks':checks,'scenes':res},indent=2));print('PASS',checks)

import numpy as np,time,json,random
from pathlib import Path
from engine import Engine,reference
from grouped import Grouped
from bench import scene
specs=[(65537,256,256,'random','fp32'),(262147,4096,256,'random','fp32'),(262147,4096,256,'random','fp64'),(262147,4096,256,'cluster','fp32'),(65537,512,128,'hub','fp64'),(262147,16384,256,'random','fp32')]
rates=[0,.004,.01,.05,.1,.25,.5,1]
count=0;rows=[]
for si,s in enumerate(specs):
 data=scene(s,1782+si);x,w,j,g,J=data;r=np.random.default_rng(1900+si);m=r.normal(size=(J,3,4)).astype(x.dtype)
 modes=['dense','group_fast','adaptive_fast','v24_full','v24_adaptive','v24_gather','v24_adaptive_gather'];es={k:(Grouped(*data) if k.startswith('v24') else Engine(*data)) for k in modes};prep={}
 for k in modes:
  t=time.perf_counter_ns();o=Grouped(*data) if k.startswith('v24') else Engine(*data);prep[k]=(time.perf_counter_ns()-t)/1e6;o.close()
 for k,e in es.items():e.update(m,'adaptive' if k.startswith('v24') else k)
 rec=[]
 for rate in rates:
  ts={k:[] for k in modes};rng=random.Random(si)
  for rep in range(5):
   ids=r.choice(J,round(rate*J),replace=False);m[ids]=r.normal(size=(len(ids),3,4)).astype(x.dtype)
   order=modes.copy();rng.shuffle(order)
   for k in order:
    mode=k.removeprefix('v24_');t=time.perf_counter_ns();es[k].update(m,mode);ts[k].append((time.perf_counter_ns()-t)/1e6)
   ref=reference(x,w,j,g,m) if rep==0 else es['dense'].result()
   for k,e in es.items():
    out=e.result();assert out.tobytes()==ref.tobytes(),(s,rate,k,rep);count+=out.size
  med={k:float(np.median(v)) for k,v in ts.items()};old=min(med[k] for k in modes[:3]);new=min(med[k] for k in modes[3:]);rec.append({'rate':rate,'ms':med,'samples_ms':ts,'old_best':old,'new_best':new,'ratio':old/new})
 for e in es.values():e.close()
 rows.append({'scene':s,'prep_ms':prep,'results':rec});print(s,[(x['rate'],round(x['ratio'],2)) for x in rec],flush=True)
checks=0
for typ in (np.float32,np.float64):
 r=np.random.default_rng(183);tiny=np.nextafter(typ(0),typ(1))
 for n in (1,3,4,7,8,9,17,64,257):
  G=9;J=7;x=r.normal(size=(n,3)).astype(typ);x[0]=[-0.,tiny,0.];w=r.normal(size=(G,4)).astype(typ);j=r.integers(J,size=(G,4),dtype=np.uint32);g=r.integers(G,size=n,dtype=np.uint32);e=Grouped(x,w,j,g,J);m=r.normal(size=(J,3,4)).astype(typ)
  for k in range(25):
   if k%4:m[r.integers(J)]=r.normal(size=(3,4)).astype(typ)
   e.update(m);assert e.result().tobytes()==reference(x,w,j,g,m).tobytes();checks+=1
  e.close()
result={'cpu':next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'coordinate_comparisons':count,'independent_frames':checks,'scenes':rows};Path('gather_results.json').write_text(json.dumps(result,indent=2));print('PASS',count,checks,flush=True)

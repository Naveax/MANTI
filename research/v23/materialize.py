"""Independent seed; full update plus copied output, not construction/calibration."""
import json,time,random
from pathlib import Path
import numpy as np
from engine import Engine,reference
from bench import scene
results=json.loads(Path('results.json').read_text());out=[];count=0
for i,s in enumerate(results['scenes']):
 spec=tuple(s['scene']);x,w,j,g,J=scene(spec,800+i);data=(x,w,j,g,J);rng=np.random.default_rng(900+i);r=random.Random(600+i);m=rng.normal(size=(J,3,4)).astype(x.dtype)
 candidates=list(dict.fromkeys(['dense','group','group_fast',s['mode']]));eng={};build={}
 for k in candidates:
  t=time.perf_counter_ns();eng[k]=Engine(*data,threshold=s['threshold']);build[k]=(time.perf_counter_ns()-t)/1e6;eng[k].update(m,k)
 rows=[]
 for rate in (0,.01,.1,1):
  timings={k:[] for k in candidates}
  for rep in range(7):
   ids=rng.choice(J,round(rate*J),replace=False);m[ids]=rng.normal(size=(len(ids),3,4)).astype(x.dtype);keys=candidates[:];r.shuffle(keys);outputs={}
   for k in keys:
    t=time.perf_counter_ns();eng[k].update(m,k);outputs[k]=eng[k].result();timings[k].append((time.perf_counter_ns()-t)/1e6)
   ref=reference(x,w,j,g,m) if rep==0 else outputs['dense'];
   for v in outputs.values():assert v.tobytes()==ref.tobytes();count+=v.size
  med={k:float(np.median(v)) for k,v in timings.items()};base=min(med[k] for k in ('dense','group','group_fast'));opt=med[s['mode']];rows.append(dict(rate=rate,median_ms=med,baseline_ms=base,selected_ms=opt,speedup=base/opt,raw=timings))
 out.append(dict(scene=spec,mode=s['mode'],build_ms=build,rows=rows));print(spec,[(a['rate'],round(a['speedup'],2)) for a in rows]);
 for e in eng.values():e.close()
Path('materialize_results.json').write_text(json.dumps(dict(coordinate_comparisons=count,scenes=out),indent=2));print('PASS',count)

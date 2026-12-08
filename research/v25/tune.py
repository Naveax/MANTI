import numpy as np,time,json,random,platform
from pathlib import Path
from engine import Model,plain
from bitcodec import encode
N=131077
blocks=[64,128,256,512,1024,2048,4096]
tiles=[32,64,96,128,192,256,384,512,768,1024,1536,2048]
rows=[];valid=0
# same profile on independent seed. Median of 9 randomized samples.
def make(seed,d,kind):
 rng=np.random.default_rng(seed);ft=np.dtype(d)
 if kind=='constant':x=np.broadcast_to(rng.normal(size=(3,1)).astype(ft),(3,N)).copy()
 elif kind=='grid':x=(1+rng.integers(0,256,(3,N))/1024).astype(ft)
 elif kind=='mixed':
  x=(1+rng.integers(0,256,(3,N))/1024).astype(ft);x[:,::13]=rng.normal(size=(3,len(x[0,::13])))
 else:x=rng.normal(size=(3,N)).astype(ft)
 m=rng.normal(size=(3,4)).astype(ft);ref=np.stack([((x[0]*t[0]+x[1]*t[1])+x[2]*t[2])+t[3] for t in m]);return x,m,ref

def measure(fs,reps=9):
 keys=list(fs);r=random.Random(2531);times={k:[] for k in fs}
 for f in fs.values():f()
 for i in range(reps):
  r.shuffle(keys)
  for k in keys:
   t=time.perf_counter_ns();fs[k]();times[k].append((time.perf_counter_ns()-t)/1e6)
 return {k:float(np.median(v)) for k,v in times.items()}
for d in ['float32','float64']:
 for kind in ['constant','grid','mixed','normal']:
  x,m,ref=make(785,d,kind);out=np.empty_like(x);tmp=np.empty_like(x);candidates=[]
  for b in blocks:
   blobs=[encode(v,b) for v in x]
   with Model(blobs) as model:
    fs={t:(lambda t=t:model.fused(out,m,t)) for t in tiles};fs['native']=lambda:plain(x,out,m)
    for f in fs.values():f();assert out.tobytes()==ref.tobytes();valid+=out.size
    med=measure(fs,7)
    for t in tiles:candidates.append(dict(block=b,tile=t,ms=med[t],native=med['native'],bytes=sum(map(len,blobs))))
  # choose fastest, and smallest lossless representation within 5% speed of fastest.
  win=min(candidates,key=lambda a:a['ms']); selected=min((a for a in candidates if a['ms']<=win['ms']*1.05),key=lambda a:(a['bytes'],a['ms']))
  tests=[]
  for seed in [1001,1002,1003]:
   x,m,ref=make(seed,d,kind);out=np.empty_like(x);tmp=np.empty_like(x);blobs=[encode(v,selected['block']) for v in x]
   with Model(blobs) as model:
    fs={'fused':lambda:model.fused(out,m,selected['tile']),'native':lambda:plain(x,out,m),'separate':lambda:(model.decode(tmp),plain(tmp,out,m))}
    for f in fs.values():f();assert out.tobytes()==ref.tobytes();valid+=out.size
    med=measure(fs,15);tests.append(med)
  rows.append(dict(dtype=d,kind=kind,selected=selected,candidates=candidates,holdout=tests,ratio_native_min=min(t['native']/t['fused'] for t in tests),ratio_separate_min=min(t['separate']/t['fused'] for t in tests),resident_preference='fused' if all(t['native']/t['fused']>=1.05 for t in tests) else 'native'))
  print(d,kind,selected['block'],selected['tile'],rows[-1]['ratio_native_min'],rows[-1]['ratio_separate_min'],rows[-1]['resident_preference'],flush=True)
# wrapper rejection, no memory unsafe calls
x,m,ref=make(999,'float32','grid');blobs=[encode(v,128) for v in x];bad=0
with Model(blobs) as model:
 for f in [lambda:model.fused(np.empty((3,1),np.float32),m),lambda:model.fused(np.empty_like(x),m,0),lambda:model.fused(np.empty_like(x),m,2049),lambda:model.fused(np.empty_like(x),m.astype(np.float64)),lambda:model.decode(np.empty_like(x)[:,::-1])]:
  try:f()
  except ValueError:bad+=1
  else:raise AssertionError('accepted')
try:model.decode(np.empty_like(x))
except RuntimeError:bad+=1
else:raise AssertionError('closed accepted')
Path('tune_results.json').write_text(json.dumps(dict(rows=rows,candidates=len(rows)*len(blocks)*len(tiles),compared_values=valid,invalid=bad),indent=2))
print('DONE',valid,bad,flush=True)

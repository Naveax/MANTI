import ctypes as C,numpy as np, json, time,random,statistics
from pathlib import Path
P=Path(__file__).resolve().parent;lib=C.CDLL(str(P/'libwidths.so')); V=C.c_void_p;Z=C.c_size_t;U=C.c_uint
for name in ['encode','decode','decode_avx']:
 f=getattr(lib,name);f.argtypes=[V,Z,U,V];f.restype=C.c_int
p=lambda a:a.ctypes.data
rng=np.random.default_rng(33105);r=random.Random(33105);checks=0;rows=[]
for b in range(4,17):
 for n in range(0,81):
  a=rng.integers(0,1<<b,n,dtype=np.uint16);buf=np.empty((n*b+7)//8,np.uint8);out=np.empty_like(a)
  assert lib.encode(p(a),n,b,p(buf)) and lib.decode_avx(p(buf),n,b,p(out));assert np.array_equal(a,out);checks+=n
for n in [262147,1048579]:
 for b in range(4,17):
  a=rng.integers(0,1<<b,n,dtype=np.uint16);a[0]=(1<<b)-1;out=np.empty_like(a);jobs={};rec=[]
  for w in range(b,17):
   buf=np.empty((n*w+7)//8,np.uint8);assert lib.encode(p(a),n,w,p(buf))
   for kind in ['decode','decode_avx']:
    f=getattr(lib,kind)
    def run(f=f,buf=buf,w=w):assert f(p(buf),n,w,p(out))
    run();assert np.array_equal(a,out);checks+=n;jobs[(w,kind)]=run
  samples={k:[] for k in jobs}
  for _ in range(11):
   keys=list(jobs);r.shuffle(keys)
   for k in keys:
    t=time.perf_counter_ns();jobs[k]();samples[k].append((time.perf_counter_ns()-t)/1e6)
  for w in range(b,17):rec.append({'width':w,'bytes':(n*w+7)//8,'scalar_ms':statistics.median(samples[(w,'decode')]),'avx_ms':statistics.median(samples[(w,'decode_avx')]),'scalar_samples_ms':samples[(w,'decode')],'avx_samples_ms':samples[(w,'decode_avx')]})
  rows.append({'n':n,'bits':b,'records':rec});print(n,b,round(rec[0]['scalar_ms'],4),round(rec[0]['avx_ms'],4),flush=True)
(P/'avx_results.json').write_text(json.dumps({'comparisons':checks,'rows':rows},indent=2));print('checks',checks)

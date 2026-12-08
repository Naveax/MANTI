import ctypes as c,numpy as np, random,time,json,statistics,hashlib,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent
lib=c.CDLL(str(P/'libsweep.so'));run=lib.run;run.argtypes=[c.c_uint,c.c_int,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p,c.c_size_t];run.restype=c.c_int
compact=lib.compact_mul;compact.argtypes=[c.c_uint,c.c_void_p,c.c_void_p,c.c_void_p,c.c_size_t];compact.restype=c.c_int
rng=random.Random(13132026);N=2048
A=[rng.getrandbits(1717) for _ in range(N)];B=[rng.getrandbits(1717) for _ in range(N)];A[:3]=[0,1,(1<<1717)-1];B[:3]=[(1<<1717)-1,0,(1<<1717)-1];E=[a*b for a,b in zip(A,B)]
def pack(xs,bits):
 n=(bits+63)//64;return np.frombuffer(b''.join(x.to_bytes(n*8,'little') for x in xs),dtype=np.uint64).reshape(-1,n)
# Third independent fixture, uniform batch size, interleaved contenders.
widths=[3434,3456,3457,3520,3521,3585,4096,6144,6534,8192,16384,32768,65536,131072]
data={}; f={}; samples={};checks=0
for w in widths:
 a,b,e=pack(A,w),pack(B,w),pack(E,w);o=np.empty_like(e);data[w]=(a,b,e,o)
 for route in ([1,2] if w<=16384 else [2]):
  key=f'{w}:{route}';f[key]=lambda w=w,route=route,a=a,b=b,o=o:run(w,route,2,a.ctypes.data,b.ctypes.data,o.ctypes.data,N);samples[key]=[]
  assert f[key]()==1 and np.array_equal(o,e);checks+=N
# same output capacity (3456), half-width operands.
a,b=pack(A,1717),pack(B,1717);e=pack(E,3456);o=np.empty_like(e);f['compact']=lambda:compact(27,a.ctypes.data,b.ctypes.data,o.ctypes.data,N);samples['compact']=[]
assert f['compact']()==1 and np.array_equal(o,e);checks+=N
for _ in range(15):
 keys=list(f);rng.shuffle(keys)
 for key in keys:
  t=time.perf_counter_ns();assert f[key]()==1;samples[key].append((time.perf_counter_ns()-t)/N)
med={k:statistics.median(v) for k,v in samples.items()};result=dict(checks=checks,n=N,median_ns=med,samples_ns=samples)
(P/'refine_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(med,indent=2));print('checks',checks)
# Verify previous manifest directly from archive
with zipfile.ZipFile('/mnt/data/uacg_v12_research.zip') as z:
 manifest=json.loads(z.read('uacg_v12/manifest.json'))
 for path,entry in manifest.items():
  raw=z.read(path);assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256'],path
 print('V12 manifest',len(manifest),'PASS')

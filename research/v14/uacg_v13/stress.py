import ctypes as c, numpy as np, random,json
from pathlib import Path
P=Path(__file__).resolve().parent
lib=c.CDLL(str(P/'libsweep.so'));run=lib.run;run.argtypes=[c.c_uint,c.c_int,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p,c.c_size_t];run.restype=c.c_int
compact=lib.compact_mul;compact.argtypes=[c.c_uint,c.c_void_p,c.c_void_p,c.c_void_p,c.c_size_t];compact.restype=c.c_int
rng=random.Random(13132027)
def pack(xs,bits):
 n=(bits+63)//64;return np.frombuffer(b''.join(x.to_bytes(n*8,'little') for x in xs),dtype=np.uint64).reshape(-1,n)
checks=0
for w in range(3434,6535):
 m=(1<<w)-1; A=[m,0,m,1<<(w-1)]+[rng.getrandbits(w) for _ in range(4)]; B=[1,1,m,2]+[rng.getrandbits(w) for _ in range(4)];a,b=pack(A,w),pack(B,w);o=np.empty_like(a)
 for op,f in enumerate([lambda x,y:x+y,lambda x,y:x^y,lambda x,y:x*y,lambda x,y:x-y]):
  e=pack([f(x,y)&m for x,y in zip(A,B)],w)
  for r in ([0,1,2] if op==2 else [0,1]):
   assert run(w,r,op,a.ctypes.data,b.ctypes.data,o.ctypes.data,len(a))==1;assert np.array_equal(o,e),(w,r,op);checks+=len(a)
print('full_width_arbitrary_checks',checks)
compact_checks=0
for w in [1,31,32,33,63,64,65,127,128,129,256,512,1024,1717,2048,3434,4096,6534,8192,16384,32768,65536]:
 m=(1<<w)-1;A=[0,1,m,m]+[rng.getrandbits(w) for _ in range(12)];B=[m,0,m,1]+[rng.getrandbits(w) for _ in range(12)];a,b=pack(A,w),pack(B,w);n=a.shape[1];e=pack([x*y for x,y in zip(A,B)],128*n);o=np.empty_like(e)
 assert compact(n,a.ctypes.data,b.ctypes.data,o.ctypes.data,len(a))==1;assert np.array_equal(o,e),w;compact_checks+=len(a)
print('compact_checks',compact_checks)
(P/'stress_results.json').write_text(json.dumps(dict(full_width_arbitrary_checks=checks,compact_checks=compact_checks),indent=2))

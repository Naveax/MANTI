import ctypes as C,numpy as np,random,statistics as S,time,json,struct,codec
from pathlib import Path
P=Path(__file__).resolve().parent;libs=[C.CDLL(str(P/x)) for x in ['libgeneric.so','libdynamic.so']];V=C.c_void_p;Z=C.c_size_t
for l in libs:
 l.encode.argtypes=[V,Z,Z,V,Z,C.c_int];l.encode.restype=Z;l.decode.argtypes=[V,Z,Z,Z,V];l.decode.restype=C.c_int
r=np.random.default_rng(23809);pr=random.Random(23809);checks=0;bad=0;rows=[]
for bits in range(33):
 for n in [1,3,64,129,2049]:
  for base in [0,2**32-(1<<bits)]:
   a=r.integers(0,1<<bits,n,dtype=np.uint32)+np.uint32(base);a[0]=base;a[-1]=base+(1<<bits)-1
   for block in [1,7,64,128,2048]:
    x=codec.pack(a,block);o=codec.unpack(x);assert np.array_equal(a,o) and len(x)<=a.nbytes+16;checks+=n
    # force compressed path, independently compare codec bytes before and after optimization
    buffers=[]
    for lib in libs:
     q=np.empty(n*4+5*((n+block-1)//block),np.uint8);l=lib.encode(a.ctypes.data,n,block,q.ctypes.data,q.size,1);o=np.empty_like(a);assert lib.decode(q.ctypes.data,l,n,block,o.ctypes.data);assert np.array_equal(a,o);checks+=n;buffers.append(q[:l].tobytes())
    assert buffers[0]==buffers[1]
for x in [b'',b'bad!',codec.HEADER.pack(codec.MAGIC,2**63,1),codec.HEADER.pack(codec.MAGIC,1,0),codec.HEADER.pack(codec.MAGIC,1,1)+b'\0'*4,codec.HEADER.pack(codec.MAGIC,1,1)+b'\xff'*5]:
 try:codec.unpack(x);raise AssertionError('accepted malformed')
 except ValueError:bad+=1
# Test on new data, separately compare common width specialization with generic.
for bits in [1,2,3,4,5,7,8,12,16,24,32]:
 n=1048577;a=r.integers(0,1<<bits,n,dtype=np.uint32);a[0]=(1<<bits)-1;block=2048;q=np.empty(n*4+5*((n+block-1)//block),np.uint8);o=np.empty_like(a);l=libs[0].encode(a.ctypes.data,n,block,q.ctypes.data,q.size,0)
 fs={};
 for name,lib in zip(['generic','special'],libs):
  fs[name+'_encode']=lambda lib=lib:lib.encode(a.ctypes.data,n,block,q.ctypes.data,q.size,0)
  fs[name+'_decode']=lambda lib=lib:lib.decode(q.ctypes.data,l,n,block,o.ctypes.data)
  fs[name+'_encode']();assert fs[name+'_decode']() and np.array_equal(o,a);checks+=n
 s={k:[] for k in fs}
 for _ in range(11):
  keys=list(fs);pr.shuffle(keys)
  for k in keys:
   t=time.perf_counter_ns();fs[k]();s[k].append((time.perf_counter_ns()-t)/1e6)
 med={k:S.median(v) for k,v in s.items()};rows.append(dict(bits=bits,ms=med,samples=s));print(bits,med,flush=True)
(P/'final_results.json').write_text(json.dumps(dict(checks=checks,malformed=bad,rows=rows),indent=2));print('checks',checks,'bad',bad)

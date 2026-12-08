import ctypes as C,numpy as np,random,statistics as S,time,json
from pathlib import Path
P=Path(__file__).resolve().parent;lib=C.CDLL(str(P/'libdynamic.so'));V=C.c_void_p;Z=C.c_size_t;I=C.c_int;U=C.c_uint
for name,args,ret in [('pack_lanes',[V,Z,U,V],I),('unpack_lanes',[V,Z,U,V],I),('packed_op',[V,V,V,Z,I],None),('typed_op',[V,V,V,Z,U,I],I),('packed_chain',[V,V,V,Z,U],None)]:
 f=getattr(lib,name);f.argtypes=args;f.restype=ret
r=np.random.default_rng(98107);pr=random.Random(98107);checks=0;rows=[]
for n in [262144+3,4194304+3]:
 for b in range(1,33):
  a=r.integers(0,1<<b,n,dtype=np.uint32);bb=r.integers(0,1<<b,n,dtype=np.uint32);a[0]=bb[0]=(1<<b)-1
  dt=np.uint8 if b<=8 else np.uint16 if b<=16 else np.uint32;ta=a.astype(dt);tb=bb.astype(dt);k=64//(b+1);m=(n+k-1)//k;pa=np.empty(m,np.uint64);pb=np.empty_like(pa);po=np.empty_like(pa);out=np.empty(n,np.uint64)
  assert lib.pack_lanes(a.ctypes.data,n,b,pa.ctypes.data) and lib.pack_lanes(bb.ctypes.data,n,b,pb.ctypes.data)
  for op in [0,1]:
   bits=b+(op==0);od=np.uint8 if bits<=8 else np.uint16 if bits<=16 else np.uint32 if bits<=32 else np.uint64;o=np.empty(n,od)
   def native():assert lib.typed_op(ta.ctypes.data,tb.ctypes.data,o.ctypes.data,n,b,op)
   def resident():lib.packed_op(pa.ctypes.data,pb.ctypes.data,po.ctypes.data,m,op)
   native();resident();assert lib.unpack_lanes(po.ctypes.data,n,b,out.ctypes.data);e=a.astype(np.uint64)+bb if op==0 else a.astype(np.uint64)^bb;assert np.array_equal(o,e) and np.array_equal(out,e);checks+=2*n
   fs={'typed':native,'resident':resident};s={k:[] for k in fs}
   for _ in range(11):
    keys=list(fs);pr.shuffle(keys)
    for key in keys:
     t=time.perf_counter_ns();fs[key]();s[key].append((time.perf_counter_ns()-t)/1e6)
   med={k:S.median(v) for k,v in s.items()};rows.append(dict(n=n,bits=b,op=['add','xor'][op],ms=med,raw_bytes=ta.nbytes+tb.nbytes+o.nbytes,packed_bytes=pa.nbytes+pb.nbytes+po.nbytes,speedup=med['typed']/med['resident'],samples=s))
 print('n',n,'best',sorted([x for x in rows if x['n']==n],key=lambda x:-x['speedup'])[:2],flush=True)
(P/'strong_results.json').write_text(json.dumps(dict(checks=checks,rows=rows),indent=2));print('CHECKS',checks)

import ctypes as C, numpy as np, json, time, random, statistics, platform
from pathlib import Path
P=Path(__file__).resolve().parent; lib=C.CDLL(str(P/'libwidths.so')); V=C.c_void_p; Z=C.c_size_t; U=C.c_uint
for name,args,ret in [('encode',[V,Z,U,V],C.c_int),('decode',[V,Z,U,V],C.c_int),('lanes',[V,Z,U,V],C.c_int),('unlanes',[V,Z,U,V],C.c_int),('add',[V,V,V,Z],None),('nativeadd',[V,V,V,Z,U],None)]:
 f=getattr(lib,name);f.argtypes=args;f.restype=ret
rng=np.random.default_rng(20261207); order=random.Random(20261207); rows=[]; comparisons=0
p=lambda a:a.ctypes.data
for n in [262147,1048579]:
 for b in range(4,17):
  a=rng.integers(0,1<<b,n,dtype=np.uint16); z=rng.integers(0,1<<b,n,dtype=np.uint16);a[0]=z[0]=(1<<b)-1; a[-1]=z[-1]=0
  e=a.astype(np.uint32)+z; out=np.empty_like(a); wide=np.empty(n,np.uint32)
  dt=np.uint8 if b<=8 else np.uint16; od=np.uint8 if b<8 else np.uint16 if b<16 else np.uint32
  aa=a.astype(dt); zz=z.astype(dt); no=np.empty(n,od)
  def nat():lib.nativeadd(p(aa),p(zz),p(no),n,b)
  nat();assert np.array_equal(no,e); comparisons+=n
  jobs={'native_add':nat}; records=[]
  for s in range(b,17):
   buf=np.empty((n*s+7)//8,np.uint8)
   def enc(buf=buf,s=s):assert lib.encode(p(a),n,s,p(buf))
   def dec(buf=buf,s=s):assert lib.decode(p(buf),n,s,p(out))
   enc(); dec();assert np.array_equal(a,out);comparisons+=n
   jobs[f'enc{s}']=enc;jobs[f'dec{s}']=dec;records.append({'kind':'storage','width':s,'bytes':buf.nbytes})
  for s in range(b+1,18):
   k=64//s;m=(n+k-1)//k;pa=np.empty(m,np.uint64);pz=np.empty_like(pa);po=np.empty_like(pa)
   assert lib.lanes(p(a),n,s,p(pa)) and lib.lanes(p(z),n,s,p(pz))
   def add(pa=pa,pz=pz,po=po,m=m):lib.add(p(pa),p(pz),p(po),m)
   add();assert lib.unlanes(p(po),n,s,p(wide));assert np.array_equal(wide,e);comparisons+=n
   jobs[f'add{s}']=add;records.append({'kind':'lane','width':s,'bytes':m*8,'lanes':k})
  samples={k:[] for k in jobs}
  for _ in range(9):
   keys=list(jobs);order.shuffle(keys)
   for k in keys:
    t=time.perf_counter_ns();jobs[k]();samples[k].append((time.perf_counter_ns()-t)/1e6)
  med={k:statistics.median(v) for k,v in samples.items()}
  for r in records:
   s=r['width'];r.update({'encode_ms':med[f'enc{s}'],'decode_ms':med[f'dec{s}']} if r['kind']=='storage' else {'add_ms':med[f'add{s}'],'speedup':med['native_add']/med[f'add{s}']})
  rows.append(dict(n=n,bits=b,native_add_ms=med['native_add'],records=records,samples=samples))
  print(n,b, 'native',round(med['native_add'],4),'exact decode',round(med[f'dec{b}'],4),'fast decode',min((round(med[f'dec{s}'],4),s) for s in range(b,17)), 'best lanes', min((round(med[f'add{s}'],4),s) for s in range(b+1,18)),flush=True)
(P/'results.json').write_text(json.dumps({'cpu':platform.processor(),'comparisons':comparisons,'rows':rows},indent=2));print('comparisons',comparisons)

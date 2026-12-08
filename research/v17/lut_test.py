from bench import *
from pathlib import Path
D=C.CDLL(str(Path(__file__).resolve().parent/'liblut.so'));D.lut_div.argtypes=[V,V,V,V,V,Z,U];D.lut_div.restype=None
L.narrow_div.argtypes=[V,V,V,V,Z,U];L.narrow_div.restype=None
rng=np.random.default_rng(982);rows=[];checks=0
for bits in range(2,9):
 n=1<<bits;a=rng.integers(0,n,N,dtype=np.uint8);b=rng.integers(1,n,N,dtype=np.uint8);q=np.empty_like(a);r=np.empty_like(a);table=np.zeros(n*n,np.uint16)
 for i in range(n):
  for j in range(1,n):table[i*n+j]=(i//j)|((i%j)<<8)
 f=lambda:D.lut_div(p(a),p(b),p(q),p(r),p(table),N,bits)
 baseline=lambda:L.narrow_div(p(a),p(b),p(q),p(r),N,bits)
 w=bits+2;pa,pb=pack(a.astype(np.uint64),w),pack(b.astype(np.uint64),w);pq=np.empty_like(pa);pr=np.empty_like(pa)
 if N%(64//w):
  for j in range(N%(64//w),64//w):pb[-1]|=np.uint64(1<<(j*w))
 packed=lambda:L.divide(p(pa),p(pb),p(pq),p(pr),len(pa),w,bits)
 f();assert np.array_equal(q,a//b) and np.array_equal(r,a%b)
 baseline();assert np.array_equal(q,a//b) and np.array_equal(r,a%b)
 packed();assert np.array_equal(unpack(pq,w,N),a//b) and np.array_equal(unpack(pr,w,N),a%b);checks+=6*N
 # Compare full conversion costs against table and native direct. preallocate all buffers.
 aa=a.astype(np.uint64);bb=b.astype(np.uint64);oq=np.empty(N,np.uint64);orr=np.empty(N,np.uint64)
 def full():
  L.pack(p(aa),p(pa),N,w);L.pack(p(bb),p(pb),N,w)
  if N%(64//w):
   for j in range(N%(64//w),64//w):pb[-1]|=np.uint64(1<<(j*w))
  packed();L.unpack(p(pq),p(oq),N,w);L.unpack(p(pr),p(orr),N,w)
 full();assert np.array_equal(oq,a//b) and np.array_equal(orr,a%b);checks+=2*N
 funcs={'native':baseline,'lookup':f,'packed':packed,'packed_conversion':full};times={k:[] for k in funcs}
 for j in range(21):
  keys=list(funcs);random.Random(j).shuffle(keys)
  for k in keys:
   t=time.perf_counter_ns();funcs[k]();times[k].append(time.perf_counter_ns()-t)
 row=dict(bits=bits,table_bytes=table.nbytes,**{k:S.median(v) for k,v in times.items()});rows.append(row);print(row)
Path('lut.json').write_text(json.dumps(dict(rows=rows,comparisons=checks),indent=2));print('checks',checks)

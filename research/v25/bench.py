import ctypes as C, numpy as np, time, json, random, struct, platform
from pathlib import Path
from bitcodec import encode,decode
L=C.CDLL(str(Path(__file__).with_name('libv25.so'))); P=C.c_void_p; Z=C.c_size_t
L.open_model.argtypes=[C.c_char_p,Z,C.c_char_p,Z,C.c_char_p,Z,Z]; L.open_model.restype=P
for name,args in [('close_model',[P]),('decode_model',[P,P]),('run_fused',[P,P,P]),('run_plain',[C.c_int,Z,P,P,P])]:
 f=getattr(L,name);f.argtypes=args;f.restype=None
class Model:
 def __init__(self,blobs,limit=100_000_000):
  self.p=L.open_model(*[v for b in blobs for v in (b,len(b))],limit)
  if not self.p:raise ValueError('invalid UC24')
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
 def close(self):
  if self.p:L.close_model(self.p);self.p=None
 def decode(self,out):L.decode_model(self.p,out.ctypes.data)
 def fused(self,out,m):L.run_fused(self.p,out.ctypes.data,m.ctypes.data)
def plain(x,y,m):L.run_plain(x.itemsize,x.shape[1],x.ctypes.data,y.ctypes.data,m.ctypes.data)
def bits_equal(a,b):return a.tobytes()==b.tobytes()
def median(fn,reps=11):
 fn();a=[]
 for _ in range(reps):
  t=time.perf_counter_ns();fn();a.append(time.perf_counter_ns()-t)
 return float(np.median(a))/1e6
rng=np.random.default_rng(251225); count=0; cases=0; reject=0; rows=[]
# Every width including 0 and maximum, every compatible trailing shift, partial blocks.
for d in [4,8]:
 dt=np.dtype('uint'+str(d*8));ft=np.dtype('float'+str(d*8));W=d*8
 for b in range(W+1):
  for s in sorted({0,(W-b)//2,W-b} if b else {0}):
   n=259; vals=rng.bit_generator.random_raw(n).astype(dt); mask=(1<<b)-1; vals=((vals&dt.type(mask))<<dt.type(s))^dt.type(0x80706050 if d==4 else 0x8070605040302010)
   vals[0]=dt.type(0); vals[1]=dt.type(mask<<s) # force widest allowed span; explicit manually generated UC24 below
   base=int(vals[0]); z=(vals^dt.type(base))>>dt.type(s); # direct canonical block construction, separate from V24 encoder
   vals=((z&dt.type(mask))<<dt.type(s))^dt.type(base)
   raw=bytearray(struct.pack('<4sBQI',b'UC24',d,n,n)+struct.pack('<BBQ',b,s,base)); accum=0; off=0
   for v in z:
    accum|=(int(v)&mask)<<off;off+=b
    while off>=8:raw.append(accum&255);accum>>=8;off-=8
   if off:raw.append(accum)
   blob=bytes(raw); out=np.empty((3,n),dt)
   with Model([blob]*3) as m:m.decode(out)
   assert all(bits_equal(v,vals) for v in out);assert bits_equal(decode(blob).view(dt),vals);count+=3*n;cases+=1
 # mixed streams and format malformed
 for n in [0,1,3,7,8,9,63,255,256,257,1025]:
  x=rng.bit_generator.random_raw(3*n).astype(dt).reshape(3,n);blobs=[encode(a.view(ft),k) for a,k in zip(x,[7,31,256])];out=np.empty_like(x)
  with Model(blobs) as m:m.decode(out)
  assert bits_equal(x,out);count+=x.size;cases+=1
  for invalid in [blobs[0][:-1],blobs[0]+b'\0',b'BAD!'+blobs[0][4:],blobs[0][:4]+b'\x03'+blobs[0][5:]]:
   try:
    with Model([invalid,blobs[1],blobs[2]]):pass
   except ValueError:reject+=1
   else:raise AssertionError('accepted malformed')
print('codec',cases,count,reject,flush=True)
# Affine correctness across independently varying block boundaries and signed zero/subnormals.
mathcount=0; mathcases=0
for d in [4,8]:
 ft=np.dtype('float'+str(d*8)); tiny=np.nextafter(ft.type(0),ft.type(1),dtype=ft)
 for n in [0,1,3,7,8,9,33,255,256,257,4099]:
  x=rng.normal(size=(3,n)).astype(ft);x[:,::11]=-0.;x[:,::13]=tiny
  for blocks in [(7,13,31),(256,256,256),(1,17,1024)]:
   m=rng.normal(size=(3,4)).astype(ft); y=np.empty_like(x);out=np.empty_like(x);blobs=[encode(a,k) for a,k in zip(x,blocks)]
   with Model(blobs) as model:model.fused(out,m)
   plain(x,y,m);assert bits_equal(out,y),(d,n,blocks);mathcount+=x.size;mathcases+=1
print('math',mathcases,mathcount,flush=True)
# Compare same input/ordered floating math. Randomized order within each round.
for d in [4,8]:
 ft=np.dtype('float'+str(d*8))
 for kind in ['constant','grid','mixed','normal']:
  n=262147
  if kind=='constant': x=np.broadcast_to(np.array([[1.5],[2.5],[-3.5]],dtype=ft),(3,n)).copy()
  elif kind=='grid': x=(1+rng.integers(0,256,(3,n))/1024).astype(ft)
  elif kind=='mixed':
   x=(1+rng.integers(0,256,(3,n))/1024).astype(ft);x[:,::13]=rng.normal(size=(3,len(x[0,::13])))
  else:x=rng.normal(size=(3,n)).astype(ft)
  m=rng.normal(size=(3,4)).astype(ft); ref=np.empty_like(x);out=np.empty_like(x);tmp=np.empty_like(x);plain(x,ref,m)
  for block in [64,128,256,512,1024,2048]:
   blobs=[encode(a,block) for a in x]; t0=time.perf_counter_ns();model=Model(blobs);prep=(time.perf_counter_ns()-t0)/1e6
   def fused():model.fused(out,m)
   def separate():model.decode(tmp);plain(tmp,out,m)
   def native():plain(x,out,m)
   def dec():model.decode(tmp)
   for f in [fused,separate,native]:f();assert bits_equal(ref,out);mathcount+=x.size;mathcases+=1
   dec();assert bits_equal(x,tmp);count+=x.size
   fs={'fused':fused,'separate':separate,'native':native,'decode':dec};times={k:[] for k in fs}
   order=list(fs);r=random.Random(25)
   for i in range(11):
    r.shuffle(order)
    for k in order:
     t=time.perf_counter_ns();fs[k]();times[k].append((time.perf_counter_ns()-t)/1e6)
   med={k:float(np.median(v)) for k,v in times.items()};p95={k:float(np.percentile(v,95)) for k,v in times.items()}
   rows.append(dict(dtype=str(ft),kind=kind,block=block,n=n,raw_bytes=x.nbytes,encoded_bytes=sum(map(len,blobs)),prep_ms=prep,median_ms=med,p95_ms=p95,raw_times_ms=times));model.close()
  print(d,kind,'best',min((r for r in rows if r['dtype']==str(ft) and r['kind']==kind),key=lambda r:r['median_ms']['fused']),flush=True)
res=dict(cpu=platform.processor(),codec_cases=cases,codec_values=count,math_cases=mathcases,math_values=mathcount,rejected=reject,rows=rows)
Path('results.json').write_text(json.dumps(res,indent=2));print('DONE',count,mathcount,reject,len(rows),flush=True)

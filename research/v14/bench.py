import ctypes as C, numpy as np, json, time, statistics as S, random, platform, struct
from pathlib import Path
P=Path(__file__).resolve().parent;lib=C.CDLL(str(P/'libdynamic.so'));V=C.c_void_p;Z=C.c_size_t;I=C.c_int;U=C.c_uint
for name,args,ret in [('encode',[V,Z,Z,V,Z,I],Z),('decode',[V,Z,Z,Z,V],I),('pack_lanes',[V,Z,U,V],I),('unpack_lanes',[V,Z,U,V],I),('packed_op',[V,V,V,Z,I],None),('raw_op',[V,V,V,Z,I],None)]:
 f=getattr(lib,name);f.argtypes=args;f.restype=ret
rng=np.random.default_rng(20261207); py=random.Random(20261207);checks={};samples={}
def inc(k,n=1):checks[k]=checks.get(k,0)+n
def ptr(a):return a.ctypes.data
def check(a,b,k):
 assert np.array_equal(a,b),k;inc(k,a.size)
def measure(f,reps=7):
 f();v=[]
 for _ in range(reps):
  t=time.perf_counter_ns();f();v.append(time.perf_counter_ns()-t)
 return S.median(v)/1e6

def mixed_measure(fs,reps=7):
 v={k:[] for k in fs}
 for f in fs.values():f()
 for _ in range(reps):
  ks=list(fs);py.shuffle(ks)
  for k in ks:
   t=time.perf_counter_ns();fs[k]();v[k].append((time.perf_counter_ns()-t)/1e6)
 return {k:S.median(t) for k,t in v.items()}
def encode(a,b,base=1):
 out=np.empty(a.size*4+5*((a.size+b-1)//b),np.uint8)
 l=lib.encode(ptr(a),a.size,b,ptr(out),out.size,base);assert l<=out.size
 return out,l

def dataset(name,n,seed):
 r=np.random.default_rng(seed)
 if name=='small':return r.integers(0,16,n,dtype=np.uint32)
 if name=='local_offset':return ((np.arange(n,dtype=np.uint32)//128)*524287 + r.integers(0,32,n,dtype=np.uint32)).astype(np.uint32)
 if name=='outliers':
  a=r.integers(0,16,n,dtype=np.uint32);i=r.choice(n,max(1,n//500),replace=False);a[i]=r.integers(0,2**32,len(i),dtype=np.uint32);return a
 if name=='mixed':
  a=np.empty(n,np.uint32);i=0
  while i<n:
   k=min(n-i,int(r.integers(32,1200)));b=int(r.integers(0,33));a[i:i+k]=r.integers(0,1<<b,k,dtype=np.uint32);i+=k
  return a
 if name=='constant':return np.full(n,3900000000,np.uint32)
 if name=='full32':return r.integers(0,2**32,n,dtype=np.uint32)
 raise ValueError(name)
# All widths, uneven lengths, and nonzero bases. Includes zero and UINT32_MAX.
for b in range(33):
 for n in [1,7,63,65,1025]:
  for base in [0, (2**32-1)-((1<<b)-1)]:
   a=rng.integers(0,1<<b,n,dtype=np.uint32)+np.uint32(base);a[0]=base;a[-1]=np.uint32(base+(1<<b)-1)
   for block in [1,17,64,257,2048]:
    q,l=encode(a,block);o=np.empty_like(a);assert lib.decode(ptr(q),l,n,block,ptr(o));check(o,a,'codec')
# malformed length, width, overflow, and noncanonical padding
cases=[(bytes([0,0,0,0,33]),1,1),(bytes([255,255,255,255,1,1]),1,1),(bytes([0,0,0,0,1,129]),1,1),(bytes([0,0,0,0,8]),1,1),(bytes([0,0,0,0,0,0]),1,1),(bytes([0,0,0,0,0]),1,0)]
for data,n,b in cases:
 q=np.frombuffer(data,np.uint8);o=np.empty(n,np.uint32);assert not lib.decode(ptr(q),len(q),n,b,ptr(o));inc('malformed')
# Independent arithmetic bound checks including wide integers.
for _ in range(2000):
 wa=py.randrange(0,131073);wb=py.randrange(0,131073);a=py.getrandbits(wa);b=py.getrandbits(wb)
 la,lb=a.bit_length(),b.bit_length();assert (a+b).bit_length()<=max(la,lb)+1;assert (a*b).bit_length()<=(la+lb if a and b else 0);assert (a^b).bit_length()<=max(la,lb);assert (a&b).bit_length()<=min(la,lb);inc('bounds',4)
# Candidate sweep with independent holdout, raw storage always available. 16-byte container header charged to both routes.
blocks=[16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048,4096,8192]
results={}
def codec_row(a,block,base,reps):
 q,l=encode(a,block,base);o=np.empty_like(a)
 assert lib.decode(ptr(q),l,a.size,block,ptr(o));check(o,a,'codec_benchmark')
 fs={'encode':lambda:lib.encode(ptr(a),a.size,block,ptr(q),q.size,base),'decode':lambda:lib.decode(ptr(q),l,a.size,block,ptr(o))}
 t=mixed_measure(fs,reps);return dict(block=block,base=base,bytes=l+16,**{k+'_ms':v for k,v in t.items()})
for name in ['small','local_offset','outliers','mixed','constant','full32']:
 a=dataset(name,131072,81);train=[codec_row(a,b,base,3) for b in blocks for base in [0,1]]
 # select independently: smallest storage, fastest decoding among >=2x storage savings, and fastest encoding+decoding among >=2x
 eligible=[r for r in train if r['bytes']<=(a.nbytes+16)/2];keys=[]
 for metric in [lambda r:r['bytes'],lambda r:r['decode_ms'],lambda r:r['encode_ms']+r['decode_ms']]:
  for r in sorted(eligible or train,key=metric)[:3]:keys.append((r['block'],r['base']))
 # local refinement by neighboring non-power-of-two block values, only training set.
 refine=set()
 for b,base in keys:
  for v in [max(1,b-b//8),b+b//8]:
   if v not in blocks:refine.add((v,base))
 for b,base in sorted(refine):train.append(codec_row(a,b,base,3))
 eligible=[r for r in train if r['bytes']<=(a.nbytes+16)/2]
 winners={'size':min(train,key=lambda r:r['bytes'])}
 if eligible:
  winners['decode']=min(eligible,key=lambda r:r['decode_ms']);winners['roundtrip']=min(eligible,key=lambda r:r['encode_ms']+r['decode_ms'])
 hold=dataset(name,262144,923);out=np.empty_like(hold);raw=measure(lambda:np.copyto(out,hold));hs={}
 for label,r in winners.items():hs[label]=codec_row(hold,r['block'],r['base'],9)
 results[name]={'raw_bytes':hold.nbytes+16,'raw_copy_ms':raw,'train':train,'holdout':hs};print('codec',name,hs,flush=True)
# Packed execution on same independent add/XOR data. One zero guard bit per lane keeps carries local.
lanes=[]
for b in range(1,33):
 n=262144+3;a=rng.integers(0,1<<b,n,dtype=np.uint32);bb=rng.integers(0,1<<b,n,dtype=np.uint32);a[:2]=[(1<<b)-1,0];bb[:2]=[(1<<b)-1,0]
 k=64//(b+1);m=(n+k-1)//k;pa=np.empty(m,np.uint64);pb=np.empty_like(pa);po=np.empty_like(pa);o=np.empty(n,np.uint64);ro=np.empty_like(o)
 def packboth():assert lib.pack_lanes(ptr(a),n,b,ptr(pa)) and lib.pack_lanes(ptr(bb),n,b,ptr(pb))
 def unpack():assert lib.unpack_lanes(ptr(po),n,b,ptr(o))
 packboth()
 for op in [0,1]:
  def raw():lib.raw_op(ptr(a),ptr(bb),ptr(ro),n,op)
  def packed():lib.packed_op(ptr(pa),ptr(pb),ptr(po),m,op)
  def end():packboth();packed();unpack()
  raw();end();ex=a.astype(np.uint64)+bb if op==0 else a.astype(np.uint64)^bb;check(ro,ex,'raw');check(o,ex,'swar')
  t=mixed_measure({'raw':raw,'resident':packed,'end_to_end':end},9)
  lanes.append(dict(bits=b,op=['add','xor'][op],lanes=k,raw_input_bytes=a.nbytes+bb.nbytes,packed_input_bytes=pa.nbytes+pb.nbytes,times_ms=t))
 if b in [1,3,4,7,8,15,16,31,32]:print('swar',b,lanes[-2:],flush=True)
# bit-sliced ripple addition: independent bitplanes, output b+1 planes (exact).
for b in [1,2,4,8,16,32]:
 n=8192;a=rng.integers(0,1<<b,n,dtype=np.uint32);bb=rng.integers(0,1<<b,n,dtype=np.uint32)
 A=[np.packbits((a>>i)&1,bitorder='little') for i in range(b)];B=[np.packbits((bb>>i)&1,bitorder='little') for i in range(b)];carry=np.zeros_like(A[0]);planes=[]
 for x,y in zip(A,B):p=x^y;planes.append(p^carry);carry=(x&y)|(p&carry)
 planes.append(carry);out=np.zeros(n,np.uint64)
 for i,p in enumerate(planes):out|=np.unpackbits(p,bitorder='little').astype(np.uint64)<<i
 check(out,a.astype(np.uint64)+bb,'bitslice')
# exact fixed-point candidates: only dyadic rational values whose scaled integer fits and whose output is exactly reconstructable.
for b in [16,24,32,48,53]:
 for _ in range(100):
  z=py.randrange(-(1<<(b-1)),1<<(b-1));e=py.randrange(0,40);x=float(z)*2.**(-e);num,den=x.as_integer_ratio();assert (num*(1<<e))%den==0 and (num*(1<<e))//den==z;inc('fixed_point')
result={'checks':checks,'codec':results,'swar':lanes,'cpu':platform.platform(),'seed':20261207,'note':'CPU only, times exclude fixture creation and allocation; codec includes native scan/pack, decode; SWAR resident excludes packing and unpacking; no GPU or energy measurements.'};(P/'results.json').write_text(json.dumps(result,indent=2));print('CHECKS',checks,sum(checks.values()),flush=True)

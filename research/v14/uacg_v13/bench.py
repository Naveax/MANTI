import ctypes as c, numpy as np, random,time,json,statistics,platform
from pathlib import Path
P=Path(__file__).resolve().parent
lib=c.CDLL(str(P/'libsweep.so'));run=lib.run;run.argtypes=[c.c_uint,c.c_int,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p,c.c_size_t];run.restype=c.c_int
rng=random.Random(20261207); checks=0
ops=['add','xor','mul','sub']; routes=['scalar64','gmp_fixed','gmp_active']
def pack(xs,bits):
 n=(bits+63)//64
 return np.frombuffer(b''.join(x.to_bytes(n*8,'little') for x in xs),dtype=np.uint64).reshape(-1,n)
def go(bits,route,op,a,b,out):
 assert run(bits,route,op,a.ctypes.data,b.ctypes.data,out.ctypes.data,len(a))==1

def measure(bits,aa,bb,op,candidates,reps=7):
 global checks
 a,b=pack(aa,bits),pack(bb,bits);out=np.empty_like(a);m=(1<<bits)-1
 f=[lambda x,y:x+y,lambda x,y:x^y,lambda x,y:x*y,lambda x,y:x-y][op]
 exp=pack([f(x,y)&m for x,y in zip(aa,bb)],bits)
 samples={routes[i]:[] for i in candidates}
 for i in candidates:
  go(bits,i,op,a,b,out);assert np.array_equal(out,exp),(bits,i,op);checks+=len(a)
 for _ in range(reps):
  order=list(candidates);rng.shuffle(order)
  for i in order:
   t=time.perf_counter_ns();go(bits,i,op,a,b,out);samples[routes[i]].append((time.perf_counter_ns()-t)/len(a))
 med={k:statistics.median(v) for k,v in samples.items()}
 return dict(bits=bits,op=ops[op],n=len(a),ns=med,samples_ns=samples,best=min(med,key=med.get),storage_bytes=a.shape[1]*8)

def fixture(bits,n):
 m=(1<<bits)-1;e=[0,1,m,m-1,1<<(bits-1),(1<<(bits-1))-1]
 pairs=[(a,b) for a in e for b in e]+[(rng.getrandbits(bits),rng.getrandbits(bits)) for _ in range(n-36)]
 return list(map(list,zip(*pairs)))
scale=[]
for bits in [128,256,512,1024,2048,4096,8192,16384,32768,65536,131072]:
 n=max(96,min(4096,2**20//(bits//8)))
 aa,bb=fixture(bits,n)
 for op in range(4):
  cs=[0,1] if op!=2 else ([0,1,2] if bits<=8192 else [1,2]);scale.append(measure(bits,aa,bb,op,cs))
 print('scale',bits,[(r['op'],r['best'],round(min(r['ns'].values()),2)) for r in scale[-4:]],flush=True)
required=3434; aa,bb=fixture(1717,512); exact=[x*y for x,y in zip(aa,bb)];assert max(x.bit_length() for x in exact)==required
widths=list(range(3434,6535)); representatives=sorted({3434,6534}|{w for w in widths if w%64 in (0,1)})
# Verify random and edge inputs at every individual bit width.
ix=[0,1,12,14,15,20,36,37];va=[aa[i] for i in ix];vb=[bb[i] for i in ix];ve=[x*y for x,y in zip(va,vb)]
for bits in widths:
 a,b=pack(va,bits),pack(vb,bits);out=np.empty_like(a);expected=pack(ve,bits)
 for route in [0,1,2]:
  go(bits,route,2,a,b,out);assert np.array_equal(out,expected),(bits,route);checks+=len(a)
print('every width verified',len(widths),flush=True)
scan=[]
for bits in representatives:scan.append(measure(bits,aa,bb,2,[0,1,2]))
print('scan representatives',len(scan),flush=True)
shortlist={3434,3456,4096,6144,6534}
for route in routes:shortlist.update(r['bits'] for r in sorted(scan,key=lambda r:r['ns'][route])[:3])
ha,hb=fixture(1717,2048);hold=[]
order=list(shortlist);rng.shuffle(order)
for bits in order:hold.append(measure(bits,ha,hb,2,[0,1,2],11))
hold.sort(key=lambda r:r['bits'])
pad=[]
for bits in [8192,16384,32768,65536,131072]:pad.append(measure(bits,ha[:512],hb[:512],2,[1,2],7))
width_checks=0;overwide=0
for _ in range(10000):
 a=rng.getrandbits(rng.randrange(0,8193));b=rng.getrandbits(rng.randrange(0,8193))
 bound=0 if not a or not b else a.bit_length()+b.bit_length(); actual=(a*b).bit_length();assert actual<=bound;assert bound-actual<=1;overwide+=bound!=actual;width_checks+=1
result=dict(checks=checks,width_inference_checks=width_checks,width_inference_overestimate=overwide,scale=scale,scan=scan,holdout=hold,padding=pad,all_widths_verified=len(widths),representatives=len(representatives),cpu=platform.processor(),seed=20261207)
(P/'results.json').write_text(json.dumps(result,indent=2));print('checks',checks,'width',width_checks,flush=True)
for r in hold+pad:print('same',r['bits'],{k:round(v,2) for k,v in r['ns'].items()},flush=True)

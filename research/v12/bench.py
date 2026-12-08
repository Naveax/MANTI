import ctypes as c, numpy as np, random,time,json,platform,statistics
from pathlib import Path
lib=c.CDLL(str(Path(__file__).resolve().with_name('libwide.so')))
run=lib.run;run.argtypes=[c.c_int]*3+[c.c_void_p]*4+[c.c_size_t];run.restype=c.c_int
names=['add','sub','mul','xor','and','or','shl','shr','div','mod']; impls=['limb32','limb64','boost_fixed']
def pack(xs,bits):return np.array([[(x>>(64*j))&((1<<64)-1) for j in range(bits//64)] for x in xs],dtype=np.uint64)
def unpack(a):return [sum(int(x)<<(64*j) for j,x in enumerate(row)) for row in a]
def execute(bits,impl,op,a,b,s,out):
 assert run(bits,impl,op,a.ctypes.data,b.ctypes.data,s.ctypes.data,out.ctypes.data,len(a))==1

def oracle(a,b,s,bits,op):
 m=(1<<bits)-1
 return [((x+y,x-y,x*y,x^y,x&y,x|y,x<<k,x>>k,x//y if y else 0,x%y if y else 0)[op])&m for x,y,k in zip(a,b,s)]
rng=random.Random(20261207); results=[]; checks=0
for bits in [128,256,512,1024]:
 m=(1<<bits)-1; edges=[0,1,2,m,m-1,1<<(bits-1), (1<<(bits-1))-1, (1<<32)-1,1<<32,(1<<64)-1,1<<64]
 pairs=[(x,y) for x in edges for y in edges]+[(rng.getrandbits(bits),rng.getrandbits(bits)) for _ in range(2048)]+[(rng.getrandbits(bits),rng.getrandbits(rng.randrange(1,bits+1))) for _ in range(512)]
 aa,bb=map(list,zip(*pairs)); ss=[rng.choice([0,1,31,32,63,64,bits-1,bits,bits+1,rng.randrange(bits+2)]) for _ in pairs];a=pack(aa,bits);b=pack(bb,bits);s=np.array(ss,np.uint32);o=np.empty_like(a)
 for op in range(10):
  expect=pack(oracle(aa,bb,ss,bits,op),bits)
  for impl in range(3):
   execute(bits,impl,op,a,b,s,o);assert np.array_equal(o,expect),(bits,op,impl,np.where(o!=expect));checks+=len(a)
  # Timing: same exact batch across all candidates; smaller for long division
  n=2048 if op>=8 else 65536
  aa2=[rng.getrandbits(bits) for _ in range(n)];bb2=[rng.getrandbits(rng.randrange(1,bits+1)) for _ in range(n)];ss2=[rng.randrange(bits+2) for _ in range(n)]
  at,bt,st=pack(aa2,bits),pack(bb2,bits),np.array(ss2,np.uint32);ot=np.empty_like(at);expected=pack(oracle(aa2,bb2,ss2,bits,op),bits)
  samples=[[] for _ in impls]
  for i in range(3):execute(bits,i,op,at,bt,st,ot);assert np.array_equal(ot,expected);checks+=n
  for rep in range(9):
   order=list(range(3));rng.shuffle(order)
   for i in order:
    t=time.perf_counter_ns();execute(bits,i,op,at,bt,st,ot);samples[i].append((time.perf_counter_ns()-t)/n)
  med={k:statistics.median(v) for k,v in zip(impls,samples)};results.append(dict(bits=bits,op=names[op],n=n,ns=med,samples_ns=dict(zip(impls,samples)),best=min(med,key=med.get)))
 print(bits,[(r['op'],r['best'],round(min(r['ns'].values()),2)) for r in results if r['bits']==bits],flush=True)
Path('results.json').write_text(json.dumps(dict(checks=checks,platform=platform.platform(),seed=20261207,results=results),indent=2));print('checks',checks)

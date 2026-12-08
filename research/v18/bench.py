import ctypes as C, numpy as np, random, time, statistics, json, platform, subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
L=C.CDLL(str(P/'libarithmetic.so')); ptr=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS'); sz=C.c_size_t
L.multiply.argtypes=[ptr,ptr,ptr,sz,sz,sz,C.c_int,sz];L.multiply.restype=None
L.add_batch.argtypes=[ptr,ptr,ptr,ptr,sz,sz,C.c_int];L.add_batch.restype=None
MASK=(1<<64)-1
MODES={'school':(0,0),'gmp_mpn':(1,0),'gmp_mpz':(2,0),'karatsuba_256':(3,256),'karatsuba_1024':(3,1024),'karatsuba_4096':(3,4096),'toom3_256':(4,256),'toom3_4096':(4,4096)}
def limbs(xs,n):return np.frombuffer(b''.join(x.to_bytes(8*n,'little') for x in xs),dtype='<u8').copy().reshape(-1,n)
def ints(a):return [int.from_bytes(row.tobytes(),'little') for row in a]
def runmul(a,b,out,mode):
 i,t=MODES[mode];L.multiply(a,b,out,len(a),a.shape[1],b.shape[1],i,t)
def data(bits,bits2,count,seed):
 r=random.Random(seed);a=[r.getrandbits(bits) for _ in range(count)];b=[r.getrandbits(bits2) for _ in range(count)]
 for i,(x,y) in enumerate([(0,0),(1,(1<<bits2)-1),((1<<bits)-1,(1<<bits2)-1),((1<<bits)-1,1)]):
  if i<count:a[i]=x;b[i]=y
 return a,b
def measure(fs,reps=7,target=.0007):
 rng=random.Random(777);samples={k:[] for k in fs};loops={}
 for k,f in fs.items():
  t=time.perf_counter_ns();f();dt=max(1,time.perf_counter_ns()-t);loops[k]=max(1,min(100,int(target*1e9/dt)))
 for _ in range(reps):
  keys=list(fs);rng.shuffle(keys)
  for k in keys:
   f=fs[k];n=loops[k];t=time.perf_counter_ns()
   for _ in range(n):f()
   samples[k].append((time.perf_counter_ns()-t)/n)
 return {k:statistics.median(v) for k,v in samples.items()}
def checkmul(bits,bits2,count,seed,modes):
 x,y=data(bits,bits2,count,seed);a=limbs(x,(bits+63)//64);b=limbs(y,(bits2+63)//64);o=np.empty((count,a.shape[1]+b.shape[1]),np.uint64);ref=[u*v for u,v in zip(x,y)]
 for mode in modes:
  runmul(a,b,o,mode);assert ints(o)==ref,(bits,bits2,mode)
 return a,b,o,count*len(modes)
def main():
 checks=0; widths=list(range(1,257))+[257,319,320,321,511,512,513,1023,1024,1025,2047,2048,2049,4095,4096,4097,8191,8192,8193,16384,32768,65536,131072,262144,524288,1048576]
 for bits in widths:
  modes=list(MODES) if bits<=8193 else ['gmp_mpn','gmp_mpz','toom3_4096'];_,_,_,c=checkmul(bits,bits,12 if bits<=8193 else 4,10+bits,modes);checks+=c
 print('correctness widths',len(widths),'comparisons',checks,flush=True)
 rows=[]
 for bits in [64,128,256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576]:
  count=max(8,min(512,262144//bits));modes=list(MODES) if bits<=4096 else ['school','gmp_mpn','gmp_mpz','toom3_4096'] if bits<=32768 else ['gmp_mpn','gmp_mpz','toom3_4096']
  a,b,o,c=checkmul(bits,bits,count,99+bits,modes);checks+=c
  times=measure({k:lambda k=k:runmul(a,b,o,k) for k in modes});times={k:v/count for k,v in times.items()};rows.append(dict(bits=bits,count=count,ns=times));print('mul',bits,{k:round(v,1) for k,v in times.items()},flush=True)
 sweep=[]
 for bits in [5,17,31,33,65,97,129,193,255,513,1025,4097]:
  x,y=data(bits,bits,128,999+bits);ref=[u*v for u,v in zip(x,y)];groups={}
  for w in range(bits,max(bits+65,257)):groups.setdefault((w+63)//64,[]).append(w)
  for n,ws in groups.items():
   a=limbs(x,n);b=limbs(y,n);o=np.empty((len(a),2*n),np.uint64);modes=['school','gmp_mpn']
   for k in modes:runmul(a,b,o,k);assert ints(o)==ref;checks+=len(a)
   times=measure({k:lambda k=k:runmul(a,b,o,k) for k in modes},7,.0003);sweep.append(dict(bits=bits,width_start=ws[0],width_end=ws[-1],limbs=n,ns={k:v/len(a) for k,v in times.items()}))
 adds=[];addchecks=0
 for n in [1,2,3,4,5,7,8,9,16,32,64,128,256,512,1024]:
  count=max(32,min(1024,8192//n));x,y=data(64*n,64*n,count,n+94);a=limbs(x,n);b=limbs(y,n);o=np.empty_like(a);carry=np.empty(count,np.uint64);ref=[u+v for u,v in zip(x,y)]
  for m in range(3):
   L.add_batch(a,b,o,carry,count,n,m);assert [v+(int(c)<<(64*n)) for v,c in zip(ints(o),carry)]==ref;addchecks+=count
  times=measure({str(m):lambda m=m:L.add_batch(a,b,o,carry,count,n,m) for m in range(3)});adds.append(dict(limbs=n,count=count,ns={k:v/count for k,v in times.items()},serial_depth=n,prefix_depth=(n-1).bit_length()));print('add',n,adds[-1]['ns'],flush=True)
 out=dict(machine=platform.platform(),cpu=next(x.split(':',1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),gmp=subprocess.check_output(['dpkg-query','-W','-f=${Version}','libgmp10'],text=True),correctness_widths=widths,mul_checks=checks,add_checks=addchecks,multiplication=rows,width_sweep=sweep,addition=adds)
 (P/'results.json').write_text(json.dumps(out,indent=2));print('FINAL',checks,addchecks,len(sweep),sum(r['width_end']-r['width_start']+1 for r in sweep),flush=True)
if __name__=='__main__':main()

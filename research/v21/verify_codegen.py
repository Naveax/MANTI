import numpy as np,ctypes as C,subprocess,time,json,random
from pathlib import Path
from engine import Plan,expected
from codegen import emit
from bench import mat
root=Path('generated');root.mkdir(exist_ok=True);rng=np.random.default_rng(5678);rows=[];count=0
for dt,bits in ((np.float32,7),(np.float32,15),(np.float64,7),(np.float64,30)):
 for kind in ('permutation','shear'):
  n=262147;e=-8;x=np.ldexp(rng.integers(-(1<<(bits-1)),1<<(bits-1),(n,3),dtype=np.int64).astype(dt),e)
  if kind=='permutation':
   m=[]
   for j in range(16):
    a=np.zeros((3,4),np.int64);a[np.arange(3),rng.permutation(3)]=rng.choice([-1,1],3);a[:,3]=rng.integers(-3,4,3);m.append(a)
   m=np.array(m)
  else:m=mat(rng,16)
  ref=expected(x,m,e);p=Plan(x,m,e,'compose_soa');f=Plan(x,m,e,'compose_float');name=f'{dt.__name__}_{bits}_{kind}';src=root/(name+'.cu');src.write_text(emit(p));so=root/(name+'.so');t=time.perf_counter_ns();subprocess.run(['g++','-x','c++','-O3','-march=x86-64-v3','-std=c++17','-fPIC','-shared','-ffp-contract=off','-fno-fast-math',str(src),'-o',str(so)],check=True);compile_ms=(time.perf_counter_ns()-t)/1e6
  l=C.CDLL(str(so.resolve()));l.uacg_run.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];l.uacg_run.restype=None;out=np.empty_like(ref)
  def gen():l.uacg_run(p.q.ctypes.data,out.ctypes.data,n);return out
  funcs={'generated':gen,'generic_int':p.run,'generic_float':f.run}
  for k,fn in funcs.items():assert fn().tobytes()==ref.tobytes(),(name,k);count+=ref.size
  samples={k:[] for k in funcs};rr=random.Random(1)
  for j in range(21):
   order=list(funcs);rr.shuffle(order)
   for k in order:t=time.perf_counter_ns();funcs[k]();samples[k].append((time.perf_counter_ns()-t)/1e6)
  times={k:float(np.median(v)) for k,v in samples.items()};base=min(times['generic_int'],times['generic_float']);delta=base-times['generated'];rows.append(dict(name=name,times_ms=times,compile_ms=compile_ms,speed=base/times['generated'],compile_break_even=compile_ms/delta if delta>0 else None));print(rows[-1],flush=True)
Path('codegen_results.json').write_text(json.dumps(dict(rows=rows,compared_values=count),indent=2));print('COUNTS',count)

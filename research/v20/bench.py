import json, time, random, platform, sys, hashlib
from pathlib import Path
import numpy as np
from engine import MatrixPlan,prepare,grid_encode,affine_exact,affine_reference
P=Path(__file__).parent
# Use archived V19 as additional baseline when available.
try:
 sys.path.insert(0,str(P.parent/'uacg_v19')); import importlib.util
 spec=importlib.util.spec_from_file_location('v19',P.parent/'uacg_v19'/'engine.py'); old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
except (OSError,FileNotFoundError):old=None

def med(fn,n=7):
 fn(); times=[]
 for _ in range(n):
  t=time.perf_counter_ns();fn();times.append(time.perf_counter_ns()-t)
 return float(np.median(times))/1e6

def data(m,k,n,kind,seed,bits):
 r=np.random.default_rng(seed);a=r.integers(0,1<<bits,(m,k),dtype=np.uint32);b=r.integers(0,1<<bits,(k,n),dtype=np.uint32)
 if kind=='cluster':a*=np.repeat(r.random((m,(k+15)//16))<.10,16,axis=1)[:,:k]
 elif kind!='dense':a*=r.random(a.shape)<float(kind)
 return a,b

def ref(a,b):return a.astype(np.uint64)@b.astype(np.uint64)
def check(o,ref):
 assert o.dtype==np.uint64 and np.array_equal(o,ref)
 return o.size

def main():
 rows=[]; checks=0; trials=0; validated=0
 for m,k,n in [(64,129,65),(128,257,128)]:
  for kind in ['0.01','0.05','0.2','0.5','cluster','dense']:
   for bits in [7,16]:
    a,b=data(m,k,n,kind,321,bits);pr=prepare(a,b);r=ref(a,b)
    # Independent exact arithmetic spot checks.
    for i,j in [(0,0),(m-1,n-1),(m//2,n//2)]:assert int(r[i,j])==sum(int(x)*int(y) for x,y in zip(a[i],b[:,j]));checks+=1
    plans={}
    for mode in ('numpy','scipy'):
     plans[mode]=MatrixPlan(a,b,mode,prepared=pr)
    for mode in ('dense','csr'):
     for t in sorted(set(range(1,33))|{40,48,56,64,72,80,96,112,128,160,192,256}):
      if t<=max(n,32):plans[f'{mode}:{t}']=MatrixPlan(a,b,mode,t,pr)
    if old is not None:
     for mode in old.candidates(a,b):
      if mode in ('avx2','vnni','native8','native16','native32'):
       plans['v19:'+mode]=old.Plan(a,b,mode)
    keys=list(plans);random.Random(13).shuffle(keys);times={}
    for name in keys:
     p=plans[name];checks+=check(p.compute(),r);times[name]=med(p.compute,5);trials+=1
    # Keep 3 best new candidates plus independent strongest conventional candidates.
    new=sorted((x for x in times if ':' in x and not x.startswith('v19:')),key=times.get)[:3]
    base=sorted((x for x in times if x in ('numpy','scipy') or x.startswith('v19:')),key=times.get)
    def make(name,a,b):
     if name.startswith('v19:'):return old.Plan(a,b,name.split(':')[1])
     mode,_,tile=name.partition(':');return MatrixPlan(a,b,mode,int(tile or 64))
    ver={x:[] for x in new+base};full={x:[] for x in new+base}
    for seed in (777,999):
     a2,b2=data(m,k,n,kind,seed,bits);r2=ref(a2,b2)
     for name in new+base:
      p=make(name,a2,b2);checks+=check(p.compute(),r2);ver[name].append(med(p.compute,11));full[name].append(med(lambda:make(name,a2,b2).compute(),5))
    baseline=min(base,key=lambda x:sum(ver[x]));eligible=[x for x in new if all(v<=min(ver[b][i] for b in base)*.95 for i,v in enumerate(ver[x]))];best=min(eligible,key=lambda x:sum(ver[x])) if eligible else baseline
    base_full=min(base,key=lambda x:sum(full[x]));eligible_full=[x for x in new if all(v<=min(full[b][i] for b in base)*.95 for i,v in enumerate(full[x]))];best_full=min(eligible_full,key=lambda x:sum(full[x])) if eligible_full else base_full
    validated+=bool(eligible)
    row=dict(shape=[m,k,n],kind=kind,bits=bits,density=float(np.count_nonzero(a)/a.size),bound=pr[2],train=times,verify=ver,full=full,baseline=baseline,best=best,speed=sum(ver[baseline])/sum(ver[best]),baseline_full=base_full,best_full=best_full,speed_full=sum(full[base_full])/sum(full[best_full]));rows.append(row)
    print(m,k,n,kind,bits,best,round(row['speed'],2),best_full,round(row['speed_full'],2),flush=True)
    (P/'matrix.json').write_text(json.dumps(dict(rows=rows,checks=checks,trials=trials,validated=validated,hardware=platform.processor(),v19=old is not None),indent=2))
 # float grid test exact across bit widths, exponent, values, including fallback.
 rng=np.random.default_rng(999);fc=0;cases=0;modes={};frows=[]
 for dt in (np.float16,np.float32,np.float64):
  for bits in range(1,18):
   for ex in (-12,-5,0,4):
    for a,c in ((1,1),(3,2),(13,5)):
     q=rng.integers(-(1<<(bits-1)),1<<(bits-1),4099,dtype=np.int64);v=rng.integers(-4,5,4099)
     with np.errstate(all='ignore'):x=np.ldexp(q.astype(np.float64),ex).astype(dt);y=np.ldexp(v.astype(np.float64),ex).astype(dt)
     z,mode=affine_exact(x,y,a,c,ex);rr=affine_reference(x,y,a,c);assert z.tobytes()==rr.tobytes(),(dt,bits,ex,a,c,mode);fc+=z.size;cases+=1;modes[mode]=modes.get(mode,0)+1
  for x in [np.array([-0.,0.,1.],dt),np.array([np.inf,-np.inf,np.nan],dt),np.array([.1,.3,1.],dt),np.array([np.nextafter(dt(0),dt(1)),0,1],dt)]:
   z,mode=affine_exact(x,x,3,2,0);assert z.tobytes()==affine_reference(x,x,3,2).tobytes();fc+=z.size;cases+=1;modes[mode]=modes.get(mode,0)+1
  q=rng.integers(-100,101,262147,dtype=np.int16);x=np.ldexp(q.astype(dt),-5);y=x.copy();enc=grid_encode(x,-5)
  frows.append(dict(dtype=str(np.dtype(dt)),raw=x.nbytes,encoded=enc.nbytes,reference_ms=med(lambda:affine_reference(x,y,2,2),11),exact_ms=med(lambda:affine_exact(x,y,2,2,-5),11)))
 (P/'float.json').write_text(json.dumps(dict(checks=fc,cases=cases,modes=modes,rows=frows),indent=2));print('float',fc,cases,modes,frows,flush=True)
if __name__=='__main__':main()

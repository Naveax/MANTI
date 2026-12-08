import numpy as np,time,json,platform,random
from engine import candidates,expected,Plan
from pathlib import Path

def mat(rng,s):
 # elementary integer shear/reflection/permutation, bounded translation
 m=[]
 for i in range(s):
  a=np.eye(3,4,dtype=np.int64);j,k=rng.choice(3,2,replace=False);a[j,k]=rng.choice([-1,1]);a[j,3]=rng.integers(-5,6);m.append(a)
 return np.array(m)
def ns(fn):
 t=time.perf_counter_ns();v=fn();return time.perf_counter_ns()-t,v

def sample(plans,rounds,seed):
 ts={n:[] for n in plans};r=random.Random(seed)
 for i in range(rounds):
  order=list(plans);r.shuffle(order)
  for n in order:ts[n].append(ns(plans[n].run)[0])
 return {n:dict(median_ms=float(np.median(v))/1e6,p95_ms=float(np.percentile(v,95))/1e6) for n,v in ts.items()}

def run():
 rows=[];count=0;cases=0;rejects=0
 for dtype,bits in [(np.float32,7),(np.float32,15),(np.float64,7),(np.float64,15),(np.float64,30)]:
  for stages in (1,4,8,16):
   for n in (4099,262147):
    trials=[]
    for seed in (301,702,1109):
     rng=np.random.default_rng(seed);e=-8
     x=np.ldexp(rng.integers(-(1<<(bits-1)),1<<(bits-1),size=(n,3),dtype=np.int64).astype(dtype),e)
     m=mat(rng,stages);ref=expected(x,m,e);plans={};build={}
     for mode in ('staged','fused','grid','grid_soa','compose_int','compose_soa','compose_float'):
      try:t,p=ns(lambda:Plan(x,m,e,mode))
      except ValueError:continue
      assert p.run().tobytes()==ref.tobytes(),(dtype,bits,stages,n,seed,mode)
      count+=ref.size;cases+=1;plans[mode]=p;build[mode]=t/1e6
     times=sample(plans,9,seed)
     trials.append(dict(seed=seed,times=times,build_ms=build))
    common=set.intersection(*(set(t['times']) for t in trials));baseline=min(('staged','fused'),key=lambda k:trials[0]['times'][k]['median_ms'])
    # selection training only; conservative against fastest conventional path in both verification datasets
    def timeat(t,k):return t['times'][k]['median_ms']
    def base(t):return min(timeat(t,k) for k in ('staged','fused'))
    selected=min(common,key=lambda k:timeat(trials[0],k))
    ratios=[base(t)/timeat(t,selected) for t in trials]
    accepted=selected not in ('staged','fused') and min(ratios[1:])>=1.05
    best=selected if accepted else 'baseline'
    rows.append(dict(dtype=np.dtype(dtype).name,bits=bits,stages=stages,n=n,selected=best,training_winner=selected,ratios=ratios,trials=trials,accepted=accepted))
    print(rows[-1]['dtype'],bits,stages,n,best,'ratios',*[round(v,2) for v in ratios],flush=True)
 # independent correctness incl signs, zero, cancellation and range fallback
 rng=np.random.default_rng(123);edge=0
 for dtype in (np.float32,np.float64):
  for i in range(150):
   n=17;e=int(rng.integers(-20,21));x=np.ldexp(rng.integers(-4,5,(n,3)).astype(dtype),e);x[0]=0;m=mat(rng,int(rng.integers(1,17)));ref=expected(x,m,e)
   for name,p in candidates(x,m,e):assert p.run().tobytes()==ref.tobytes(),(name,i);count+=ref.size;edge+=1
  # non-grid, negative zero, rounding risk: require optimization rejection; native reference verified for finite
  for x,m,e in [(np.array([[.1,0,1]],dtype),mat(rng,4),0),(np.array([[-0.,0,1]],dtype),mat(rng,4),0),(np.array([[2.**(np.finfo(dtype).nmant),1,1]],dtype),np.repeat(np.array([[[2,0,0,0],[0,2,0,0],[0,0,2,0]]]),4,axis=0),0)]:
   got=dict(candidates(x,m,e));assert set(got)=={'staged','fused'};rejects+=1
   for p in got.values():assert p.run().tobytes()==expected(x,m,e).tobytes();count+=x.size
  for bad in (np.empty((0,3),dtype),np.ones((3,2),dtype),np.ones((3,3),np.int32)):
   try:Plan(bad,mat(rng,1),0,'staged');raise AssertionError('invalid accepted')
   except ValueError:rejects+=1
 out=dict(cpu=platform.processor(),rows=rows,compared_values=count,benchmark_correctness_cases=cases,edge_cases=edge,rejected_cases=rejects)
 Path('results.json').write_text(json.dumps(out,indent=2));print('COUNTS',count,cases,edge,rejects, 'accepted',sum(r['accepted'] for r in rows))
if __name__=='__main__':run()

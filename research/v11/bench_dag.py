from fixtures import *
from dag import DAG,reference

def fixture(dt,width,depth,mode):
 n=width*(depth+1);ops=np.zeros(n,np.uint8);a=np.zeros(n,np.int64);b=a.copy();x=data(dt,(width,))
 for level in range(1,depth+1):
  j=np.arange(level*width,(level+1)*width);p=(level-1)*width;ops[j]=rng.choice([1,2,4],width);a[j]=p+np.arange(width)
  b[j]=p+(np.arange(width) if mode=='local' else rng.integers(width,size=width))
 return x,ops,a,b
r={'tests':{},'benchmarks':[]}
for dt in ['uint32','uint64','int64','float32','float64']:
 count=reject=0
 for mode in ['local','mixed']:
  x,o,a,b=fixture(dt,32,8,mode);s=DAG(x,o,a,b);d=DAG(x,o,a,b);au=DAG(x,o,a,b);check(s.v,reference(x,o,a,b));count+=1
  for j in range(100):
   ids=rng.choice(x.size,int(rng.integers(0,x.size+1)),replace=False).astype(np.int64);v=data(dt,(ids.size,));x[ids]=v;s.update(ids,v);d.update(ids,v,'dense');ref=reference(x,o,a,b);check(s.v,ref);check(d.v,ref);au.update(ids,v,'auto');check(au.v,ref);count+=3
  for ids in [np.array([0,0]),np.array([-1]),np.array([32]),np.array([2**64-1],np.uint64)]:
   prev=s.v.copy()
   try:s.update(ids,data(dt,ids.shape));raise AssertionError('invalid accepted')
   except ValueError:pass
   check(s.v,prev);reject+=1
 r['tests'][dt]={'bitwise_checks':count,'rejected':reject};print(dt,r['tests'][dt],flush=True)
 if dt not in ['uint64','float64']:continue
 for mode in ['local','mixed']:
  x,o,a,b=fixture(dt,8192,12,mode);s=DAG(x,o,a,b);d=DAG(x,o,a,b);au=DAG(x,o,a,b);n=x.size
  for fraction in [.0001,.001,.01,.1,1]:
   ids=rng.choice(n,max(1,int(n*fraction)),replace=False).astype(np.int64);vv=[rng.uniform(-8,8,ids.shape).astype(dt) if dt=='float64' else data(dt,ids.shape) for _ in range(2)];tt={'dense':[],'sparse':[],'auto':[]};ev=[]
   for j in range(14):
    for name,eng in ([('dense',d),('sparse',s),('auto',au)] if j%2==0 else [('auto',au),('sparse',s),('dense',d)]):
     t=time.perf_counter_ns();_,k=eng.update(ids,vv[j%2],name);ms=(time.perf_counter_ns()-t)/1e6
     if j>=3:tt[name].append(ms)
     if j>=3 and name=='sparse':ev.append(k)
    check(s.v,d.v);check(au.v,d.v)
   row={'dtype':dt,'mode':mode,'fraction':fraction,'nodes':o.size,'derived_nodes':o.size-n,'median_evaluated':float(np.median(ev)),'times':{q:stats(v) for q,v in tt.items()}};r['benchmarks'].append(row);print(dt,mode,fraction,row['median_evaluated'],{q:round(float(np.median(v)),6) for q,v in tt.items()},flush=True)
open('dag_results.json','w').write(json.dumps(r,indent=2))

import numpy as np,json,time,statistics as st
from pathlib import Path
from dag import DAG
from test29 import make,same

def run():
 rows=[];checks=0
 for dtype in (np.float32,np.float64):
  for kind in ('forest','chain','dag'):
   for seed in (101,202,303):
    r=np.random.default_rng(seed);n=16387;p,a=make(r,n,dtype,kind);eng={k:DAG(p,a) for k in ('sparse','scan','full')}
    counts=sorted(set([0,1,17,164,819,1639,4096,n]));local=a.copy()
    for c in counts:
     samples={k:[] for k in eng};stats={k:[] for k in eng}
     for rep in range(7):
      ids=r.choice(n,c,replace=False);v=local[ids].copy();v[:,:,3]+=dtype(0.125);local[ids]=v
      for k in r.permutation(list(eng)):
       t=time.perf_counter_ns();s=eng[k].update(ids,v,k);samples[k].append(time.perf_counter_ns()-t);stats[k].append(s)
      expected=eng['full'].snapshot();checks+=same(eng['scan'].snapshot(),expected)+same(eng['sparse'].snapshot(),expected)
     rows.append(dict(dtype=dtype.__name__,kind=kind,seed=seed,n=n,patch=c,ns={k:st.median(v) for k,v in samples.items()},samples=samples,stats=stats))
    for e in eng.values():e.close()
    print(dtype.__name__,kind,seed,flush=True)
 thresholds=[0,1,17,164,819,1639,4096,n];profiles=[]
 for d in ('float32','float64'):
  for kind in ('forest','chain','dag'):
   tr=[x for x in rows if x['dtype']==d and x['kind']==kind and x['seed']==101]
   candidates=[(sum(x['ns']['sparse' if x['patch']<=t else m] for x in tr),t,m) for t in thresholds for m in ('scan','full')]
   _,t,m=min(candidates);held=[]
   for s in (202,303):
    r=[x for x in rows if x['dtype']==d and x['kind']==kind and x['seed']==s];full=sum(x['ns']['full'] for x in r);sel=sum(x['ns']['sparse' if x['patch']<=t else m] for x in r);held.append(full/sel)
   profiles.append(dict(dtype=d,kind=kind,max_sparse_patch=t,n=n,dense=m,heldout=held,accepted=min(held)>=1.05))
 Path('bench_results.json').write_text(json.dumps(dict(rows=rows,checks=checks,profiles=profiles),indent=2));print('checks',checks);print(profiles)
if __name__=='__main__':run()

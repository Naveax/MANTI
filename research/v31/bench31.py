import numpy as np,json,time,random,sys
from pathlib import Path
from dag31 import DAG
from dag30 import DAG as Old
from test31 import make,same
N=8195

def scenario(dt,kind,seed):
 r=np.random.default_rng(seed);p,a=make(r,N,dt,kind);a[:,:,:3]+=r.uniform(-.00001,.00001,(N,3,3)).astype(dt)
 patches={}
 for label,c in [('small',N//100),('full',N)]:
  ids=r.choice(N,c,replace=False);v=a[ids].copy();v[:,:,3]+=dt(.03125);x=a.copy();x[ids]=v
  e=Old(p,x);expected=e.snapshot();e.close();patches[label]=(ids,a[ids].copy(),v,expected)
 return p,a,patches

def measure(e,fn,patch,reps):
 ids,orig,v,expected=patch;ts=[]
 for j in range(reps):
  fn(ids,orig);t=time.perf_counter_ns();fn(ids,v);ts.append(time.perf_counter_ns()-t)
 checks=same(e.snapshot(),expected);fn(ids,orig)
 return dict(ns=float(np.median(ts)),samples=ts,checks=checks)

def baseline(p,a,patch,reps):
 e=Old(p,a);res={}
 for mode in ('sparse','scan','full','auto'):
  res[mode]=measure(e,lambda i,v:e.update(i,v,mode),patch,reps)
 e.close();return res

def main():
 rows=[];held=[];rng=random.Random(31)
 for dt in (np.float32,np.float64):
  for kind in ('wide','forest','dag','chain','star'):
   p,a,patches=scenario(dt,kind,310);minimum=int(max((j for ps in p for j in ps),default=0)).bit_length();records={k:[] for k in patches};base={k:baseline(p,a,v,5) for k,v in patches.items()}
   widths=list(range(minimum,33));rng.shuffle(widths)
   for b in widths:
    e=DAG(p,a,b);configs=[(t,d) for t in range(1,5) for d in (False,True)];rng.shuffle(configs)
    for t,d in configs:
     for label,patch in patches.items():
      result=measure(e,lambda i,v:e.update(i,v,t,d,256),patch,3);records[label].append(dict(bits=b,threads=t,dirty=d,bytes=e.parent_bytes,**result))
    e.close()
   winners={k:min(v,key=lambda z:z['ns']) for k,v in records.items()};rows.append(dict(dtype=np.dtype(dt).name,kind=kind,n=N,minimum=minimum,edges=sum(map(len,p)),base=base,candidates=records,winners=winners))
   for seed in (311,312):
    pp,aa,pt=scenario(dt,kind,seed)
    for label,w in winners.items():
     baseline_results=baseline(pp,aa,pt[label],9);e=DAG(pp,aa,w['bits']);res=measure(e,lambda i,v:e.update(i,v,w['threads'],w['dirty'],256),pt[label],9);serial=measure(e,lambda i,v:e.update(i,v,1,w["dirty"],256),pt[label],9);e.close();held.append(dict(dtype=np.dtype(dt).name,kind=kind,label=label,seed=seed,bits=w['bits'],threads=w['threads'],dirty=w['dirty'],new=res,serial=serial,base=baseline_results,speed=min(x['ns'] for x in baseline_results.values())/res['ns'],auto_speed=baseline_results['auto']['ns']/res['ns']))
   print(np.dtype(dt).name,kind,'widths',len(widths),'winner',[(k,v['bits'],v['threads'],v['dirty'],round(v['ns']/1000,1)) for k,v in winners.items()], 'held',[(x['label'],x['seed'],round(x['speed'],3)) for x in held[-4:]],flush=True)
   Path('bench_results.json').write_text(json.dumps(dict(rows=rows,held=held)))
if __name__=='__main__':main()

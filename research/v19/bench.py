import random,time,statistics,json
from engine import *
def median(funcs,rep=5):
 t={k:[] for k in funcs};r=random.Random(812)
 for _ in range(rep):
  keys=list(funcs);r.shuffle(keys)
  for k in keys:
   f=funcs[k];start=time.perf_counter_ns();f();elapsed=max(1,time.perf_counter_ns()-start);loops=min(40,max(1,100000//elapsed));start=time.perf_counter_ns()
   for j in range(loops):f()
   t[k].append((time.perf_counter_ns()-start)/loops)
 return {k:statistics.median(v) for k,v in t.items()}
def data(bits,m,n,k,seed):
 r=np.random.default_rng(seed);a=r.integers(0,1<<bits,size=(m,k),dtype=np.uint64);b=r.integers(0,1<<bits,size=(k,n),dtype=np.uint64);a[0,0]=(1<<bits)-1;b[0,0]=(1<<bits)-1;return a,b
def ref(a,b):return (a.astype(object)@b.astype(object)).tolist()
def eq(out,ref):return (out.tolist() if isinstance(out,np.ndarray) else out)==ref
def main():
 rows=[];checks=0;choices={};scenarios=[(b,16,16,33) for b in range(1,33)]+[(b,64,64,257) for b in (3,5,7,8,9,12,15,16,24,32)]+[(b,32,32,1024) for b in (3,7,12,15,16)]
 for bits,m,n,k in scenarios:
  trials=[]
  for seed in (110,229,386):
   a,b=data(bits,m,n,k,seed);expected=ref(a,b);opts=candidates(a,b);base=opts[0];plans={name:Plan(a,b,name) for name in opts}
   for name,p in plans.items():assert eq(p.compute(),expected),(bits,name);checks+=m*n
   trials.append(median({name:p.compute for name,p in plans.items()},5))
  cand=min(opts,key=lambda name:statistics.median(t[name] for t in trials[:2]));chosen=cand if all(t[cand]<=.95*t[base] for t in trials) else base
  a,b=data(bits,m,n,k,456);expected=ref(a,b);full=median({name:lambda name=name:Plan(a,b,name).compute() for name in sorted({base,chosen})},7)
  final=chosen if full[chosen]<=.95*full[base] else base
  key=f'{m}:{n}:{k}:{bits}:{bits}:{info(a,b)[-1]}';choices[key]=final
  p=Plan(a,b,profile={'hardware':HARDWARE,'choices':choices});assert p.mode==final and eq(p.compute(),expected);checks+=m*n
  rows.append(dict(bits=bits,m=m,n=n,k=k,need=info(a,b)[-1],base=base,resident=chosen,selected=final,ns=trials,full_ns=full,speed=statistics.median(t[base]/t[chosen] for t in trials),full_speed=full[base]/full[final]));print(bits,m,n,k,base,chosen,final,round(rows[-1]['speed'],2),round(rows[-1]['full_speed'],2),flush=True)
 (P/'profile.json').write_text(json.dumps({'hardware':HARDWARE,'choices':choices},indent=2));(P/'matrix.json').write_text(json.dumps({'checks':checks,'rows':rows},indent=2));print('MATRIX CHECKS',checks,flush=True)
if __name__=='__main__':main()

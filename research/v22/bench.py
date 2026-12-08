import numpy as np,time,json,random,platform
from engine import Plan,Blend,reference,physical,quaternion,step
from pathlib import Path

def timing(plans,seed,rep=9):
 rng=random.Random(seed);times={k:[] for k in plans}
 for p in plans.values():p.run()
 for _ in range(rep):
  keys=list(plans);rng.shuffle(keys)
  for k in keys:
   t=time.perf_counter_ns();plans[k].run();times[k].append((time.perf_counter_ns()-t)/1e6)
 return {k:{'median_ms':float(np.median(v)),'samples_ms':v} for k,v in times.items()}
def check(p,ref):
 global comparisons,checks
 y=p.run();assert y.tobytes()==ref.tobytes(),(getattr(p,'mode',None),np.count_nonzero(y!=ref));comparisons+=ref.size;checks+=1

def make_chain(rng,k,kind):
 m=np.tile(np.eye(3,4,dtype=np.int64),(k,1,1))
 if kind=='half_shear':
  m[:,:,:3]*=2;m[:,0,1]=rng.choice([-1,1],k);m[:,1,2]=rng.choice([-1,1],k);m[:,:,3]=rng.integers(-3,4,(k,3));return m,[1]*k
 if kind=='half_scale':
  m[:,:,3]=rng.integers(-3,4,(k,3));return m,[1]*k
 qs=[(1,1,1,1),(1,0,1,0),(1,0,0,1),(0,1,0,0)];a=[quaternion(qs[int(rng.integers(4))]) for _ in range(k)];return np.array([v[0] for v in a]),[v[1] for v in a]
def blend_ref(x,m,w,s,g,e):
 f,_=physical(m,e,[0]*4,x.dtype);w=np.ldexp(w.astype(x.dtype),-s);out=None
 for j in range(4):
  z=step(x,f[j])*w[g,j,None];out=z if out is None else out+z
 return out
comparisons=checks=0;rows=[];rejected=0
for dtype in (np.float32,np.float64):
 for kind in ('half_shear','half_scale','quaternion'):
  for k in (1,4,8,16):
   for n in (4099,262147):
    trials=[]
    for seed in (111,222,333):
     rng=np.random.default_rng(seed);e=-4;x=np.ldexp(rng.integers(-63,64,(n,3)).astype(dtype),e);m,s=make_chain(rng,k,kind);f,_=physical(m,e,s,x.dtype);ref=reference(x,f);plans={};prep={}
     for mode in ('staged','fused','int','float'):
      t=time.perf_counter_ns()
      try:p=Plan(x,m,e,s,mode)
      except ValueError:rejected+=1;continue
      prep[mode]=(time.perf_counter_ns()-t)/1e6;check(p,ref);plans[mode]=p
     trials.append({'timing':timing(plans,seed),'build_ms':prep})
    common=set.intersection(*(set(t['timing']) for t in trials));base=lambda t:min(t['timing'][v]['median_ms'] for v in ('staged','fused'));cand=[v for v in common if v not in ('staged','fused')];winner=min(cand,key=lambda v:trials[0]['timing'][v]['median_ms']) if cand else None;ratios=[base(t)/t['timing'][winner]['median_ms'] for t in trials] if winner else [];accepted=bool(ratios and min(ratios)>=1.05)
    rows.append(dict(type='chain',dtype=np.dtype(dtype).name,kind=kind,stages=k,n=n,winner=winner,accepted=accepted,ratios=ratios,trials=trials));print(rows[-1]['dtype'],kind,k,n,winner,accepted,ratios,flush=True)
for dtype in (np.float32,np.float64):
 for groups in (1,16,256,4096):
  for layout in ('random','clustered'):
   trials=[];n=262147
   for seed in (111,222,333):
    rng=np.random.default_rng(seed);e=-4;s=4;x=np.ldexp(rng.integers(-127,128,(n,3)).astype(dtype),e);m=rng.integers(-2,3,(4,3,4),dtype=np.int64);w=rng.multinomial(2**s,[.25]*4,size=groups).astype(np.int64);g=rng.integers(0,groups,n,dtype=np.uint32)
    if layout=='clustered':g.sort()
    ref=blend_ref(x,m,w,s,g,e);plans={};prep={}
    for name,opt in [('base',False),('group',True)]:
     t=time.perf_counter_ns();p=Blend(x,m,e,w,s,g,opt);prep[name]=(time.perf_counter_ns()-t)/1e6;check(p,ref);plans[name]=p
    trials.append({'timing':timing(plans,seed),'build_ms':prep})
   ratios=[t['timing']['base']['median_ms']/t['timing']['group']['median_ms'] for t in trials];rows.append(dict(type='blend',dtype=np.dtype(dtype).name,groups=groups,layout=layout,n=n,winner='group',accepted=min(ratios)>=1.05,ratios=ratios,trials=trials));print('blend',np.dtype(dtype).name,groups,layout,ratios,flush=True)
x=np.ones((3,3),np.float32);m=np.eye(3,4,dtype=np.int64)[None];bad=[lambda:Plan(x+np.float32(.1),m,0,[0],'int'),lambda:Plan(-np.zeros_like(x),m,0,[0],'int'),lambda:Plan(x,m*2**25,0,[0],'int'),lambda:Plan(x,m,-127,[0],'int'),lambda:quaternion((1,2,3,4)),lambda:quaternion((0,0,0,0)),lambda:Blend(x,np.repeat(m,4,axis=0),0,[[1,1,1,1]],1,[0,0,0],True),lambda:Blend(x,np.repeat(m,4,axis=0),0,[[1,1,1,1]],2,[0,1,0],True)]
for f in bad:
 try:f()
 except ValueError:continue
 raise AssertionError('invalid accepted')
def h(a,b):
 w,x,y,z=a;v,p,q,r=b;return (w*v-x*p-y*q-z*r,w*p+x*v+y*r-z*q,w*q-x*r+y*v+z*p,w*r+x*q-y*p+z*v)
qchecks=0
for q in [(1,1,1,1),(1,0,1,0),(1,0,0,1),(0,1,0,0),(2,2,2,2),(-1,1,-1,1)]:
 a,s=quaternion(q);norm=sum(v*v for v in q)
 for v in np.random.default_rng(55).integers(-128,129,(1000,3)):
  r=h(h(q,(0,*map(int,v))),(q[0],-q[1],-q[2],-q[3]));assert all(int(a[i,:3]@v)*norm==r[i+1]*(1<<s) for i in range(3));qchecks+=3
out=dict(cpu=platform.processor(),comparisons=comparisons,checks=checks,rejected_candidates=rejected,invalid_checks=len(bad),quaternion_coordinate_checks=qchecks,rows=rows)
Path('results.json').write_text(json.dumps(out,indent=2));print('TOTAL',comparisons,checks,rejected,len(bad),qchecks,flush=True)

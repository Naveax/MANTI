import json,time,pathlib,platform
import numpy as np
from engine import ExactEngineV9,StencilEngine
from v8_engine import ExactEngine,oracle,closure,stencil,stencil_sparse,U
P=pathlib.Path(__file__).parent; R=np.random.default_rng(20261207);n=2**20
x=R.integers(0,2**32,n,dtype=U);y=R.integers(0,2**32,n,dtype=U);k=R.integers(0,4,n,dtype=np.uint8)
def eq(a,b):assert a.tobytes()==b.tobytes()
def ref_s(x):return np.roll(x,1)+U(3)*x+np.roll(x,-1)
class LegacyStencil:
 def __init__(self,x):self.x=x.copy();self.out=ref_s(x)
 def update(self,ids,x):
  if np.any(ids<0) or np.any(ids>=self.x.size) or np.unique(ids).size!=ids.size:raise ValueError('ids')
  if not ids.size:return
  self.x[ids]=x.copy()
  if ids.size<=self.x.size*.01:stencil_sparse(self.x,self.out,closure(ids,self.x.size))
  else:stencil(self.x,self.out)
 def snapshot(self):return self.out.copy()
rows=[]
for kind in ('independent','stencil'):
 for layout in ('contiguous','random'):
  for frac in (0,.0001,.001,.01,.1,1.):
   m=int(n*frac);ids=R.choice(n,m,replace=False) if layout=='random' else np.arange(m,dtype=np.int64);xx=x.copy()
   if kind=='independent':eng={'v8':ExactEngine(x,y,k,.01),'v9':ExactEngineV9(x,y,k,.01)};ref=lambda:oracle(xx,y,k)
   else:eng={'v8_closure':LegacyStencil(x),'v9_direct':StencilEngine(x,.01,False),'v9_boundary':StencilEngine(x,.01,True)};ref=lambda:ref_s(xx)
   for e in eng.values():e.update(ids,x=x[ids]);eq(e.snapshot(),ref())
   ts={s:[] for s in eng}
   for rep in range(7):
    v=R.integers(0,2**32,m,dtype=U);xx[ids]=v
    for s in R.permutation(list(eng)):
     t=time.perf_counter_ns();eng[s].update(ids,x=v);ts[s].append((time.perf_counter_ns()-t)/1e6)
    expected=ref()
    for e in eng.values():eq(e.snapshot(),expected)
   row=dict(kind=kind,layout=layout,fraction=frac,times={s:dict(median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),raw_ms=t) for s,t in ts.items()});rows.append(row);print(kind,layout,frac,{s:round(t['median_ms'],5) for s,t in row['times'].items()},flush=True)
checks=invalid=0
for size in (0,1,2,31,257,8192):
 a=x[:size].copy();b=y[:size].copy();c=k[:size].copy();e=ExactEngineV9(a,b,c,.01)
 for step in range(64):
  ids=R.choice(size,int(R.choice([0,min(1,size),min(17,size),size])),replace=False);va=R.integers(0,2**32,ids.size,dtype=U);vb=R.integers(0,2**32,ids.size,dtype=U);vc=R.integers(0,4,ids.size,dtype=np.uint8);mode=step%5;kw={}
  if mode in (0,3):kw['x']=va;a[ids]=va
  if mode in (1,3):kw['y']=vb;b[ids]=vb
  if mode in (2,3):kw['k']=vc;c[ids]=vc
  e.update(ids,**kw);eq(e.snapshot(),oracle(a,b,c));checks+=1
 if size:
  for ids,kw in [(np.array([-1]),{}),(np.array([size]),{}),(np.array([0,0]),{}),(np.array([0,2**64-1],np.uint64),{}),(np.array([0]),{'k':np.array([4],np.uint8)}),(np.array([0]),{'x':np.array([1],np.uint64)}),(np.array([0]),{'x':np.array([7],U),'y':np.array([1],np.uint64)}),(np.array([0.]),{})]:
   before=e.snapshot()
   try:e.update(ids,**kw)
   except ValueError:pass
   else:raise AssertionError('invalid input accepted')
   eq(e.snapshot(),before);assert not np.any(e._marks);eq(e._x,a);eq(e._y,b);eq(e._k,c);invalid+=1
  e.update(np.array([0]),x=np.array([123],U));a[0]=123;eq(e.snapshot(),oracle(a,b,c));checks+=1
for size in (1,2,3,31,257,8192):
 a=x[:size].copy();eng=[StencilEngine(a,.01,True),StencilEngine(a,1.,True),StencilEngine(a,.01,False),StencilEngine(a,1.,False)]
 for i in range(64):
  ids=R.choice(size,int(R.choice([0,1,min(3,size),size])),replace=False);v=R.integers(0,2**32,ids.size,dtype=U);a[ids]=v
  for e in eng:e.update(ids,x=v);eq(e.snapshot(),ref_s(a));checks+=1
report=dict(platform=platform.platform(),seed=20261207,n=n,scope='CPU public update API, known dirty IDs; caller preparation and snapshot excluded; validation writes compute included; 7 interleaved repeats; full oracle verified after every repeat',rows=rows,state_checks=checks,invalid_cases=invalid,mismatches=0)
(P/'results.json').write_text(json.dumps(report,indent=2));print('STATE',checks,'INVALID',invalid,flush=True)

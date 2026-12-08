import json,time,platform,pathlib
from engine import *
P=pathlib.Path(__file__).parent;R=np.random.default_rng(20261207);n=2**20
x=R.integers(0,2**32,n,dtype=U);y=R.integers(0,2**32,n,dtype=U);k=R.integers(0,4,n,dtype=np.uint8)
old=oracle(x,y,k);out=np.empty_like(x)
def eq(a,b):assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
def compare(candidates,expected,initial):
    for f in candidates.values():out[:]=initial;f();eq(expected,out)
    times={s:[] for s in candidates}
    for _ in range(15):
        for s in R.permutation(list(candidates)):
            t=time.perf_counter_ns();candidates[s]();times[s].append((time.perf_counter_ns()-t)/1e6)
    return {s:dict(median_ms=float(np.median(a)),p95_ms=float(np.percentile(a,95)),samples_ms=a) for s,a in times.items()}
t=time.perf_counter_ns();order,offsets=grouping(k);setup=(time.perf_counter_ns()-t)/1e6
full=compare({'dense':lambda:dense(x,y,k,out),'grouped':lambda:grouped(x,y,out,order,offsets)},old,np.zeros_like(x))
rows=[];fractions=[0,.0001,.001,.01,.05,.1,.25,.5,1.]
for phase in ('train','holdout'):
    for frac in fractions:
        ids=np.sort(R.choice(n,int(n*frac),replace=False)).astype(np.int64);xx=x.copy();yy=y.copy();kk=k.copy();xx[ids]^=U(0x12345678);yy[ids]^=U(99);kk[ids]^=np.uint8(1)
        expected=oracle(xx,yy,kk)
        paths=compare({'dense':lambda:dense(xx,yy,kk,out),'sparse_known':lambda:sparse(xx,yy,kk,out,ids),'scan_unknown':lambda:scan(xx,yy,kk,x,y,k,out)},expected,old)
        rows.append(dict(phase=phase,fraction=frac,dirty=ids.size,paths=paths))
train=[r for r in rows if r['phase']=='train'];threshold=min([-1]+fractions,key=lambda t:sum(r['paths']['sparse_known' if r['fraction']<=t else 'dense']['median_ms'] for r in train))
for r in rows:
    r['selected']='sparse_known' if r['fraction']<=threshold else 'dense';r['speedup']=r['paths']['dense']['median_ms']/r['paths'][r['selected']]['median_ms']
sr=[];orig=np.roll(x,1)+U(3)*x+np.roll(x,-1)
for frac in fractions:
    ids=np.sort(R.choice(n,int(n*frac),replace=False));xx=x.copy();xx[ids]^=U(123);expected=np.roll(xx,1)+U(3)*xx+np.roll(xx,-1);cl=closure(ids,n)
    paths=compare({'dense':lambda:stencil(xx,out),'sparse_with_closure':lambda:stencil_sparse(xx,out,closure(ids,n))},expected,orig);sr.append(dict(fraction=frac,closure_count=cl.size,paths=paths))
eng=ExactEngine(x[:8192],y[:8192],k[:8192],max(0,threshold));a=x[:8192].copy();b=y[:8192].copy();c=k[:8192].copy();counts={}
for step in range(128):
    ids=R.choice(a.size,int(R.choice([0,1,8,64,1024,8192])),replace=False);va=R.integers(0,2**32,ids.size,dtype=U);vb=R.integers(0,2**32,ids.size,dtype=U);vc=R.integers(0,4,ids.size,dtype=np.uint8);route=eng.update(ids,va,vb,vc);counts[route]=counts.get(route,0)+1;a[ids]=va;b[ids]=vb;c[ids]=vc;eq(eng.snapshot(),oracle(a,b,c))
for ids,kwargs in [(np.array([-1]),{}),(np.array([8192]),{}),(np.array([0,0]),{}),(np.array([0]),{'k':np.array([9],np.uint8)}),(np.array([0]),{'x':np.array([1],np.uint64)})]:
    before=eng.snapshot()
    try:eng.update(ids,**kwargs)
    except ValueError:pass
    else:raise AssertionError('invalid input accepted')
    eq(before,eng.snapshot())
report=dict(seed=20261207,n=n,platform=platform.platform(),scope='CPU only',full=full,group_setup_ms=setup,threshold=threshold,updates=rows,stencil=sr,stateful=dict(frames=128,routes=counts,invalid_cases=5,mismatches=0),notes=['warm preallocated kernel times; input construction excluded; dirty list known for sparse','stencil sparse includes closure generation','training threshold not a hardware guarantee','uint32 modular exactness only'])
(P/'cpu_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(full={s:v['median_ms'] for s,v in full.items()},threshold=threshold,holdout=[(r['fraction'],r['selected'],round(r['speedup'],3),round(r['paths']['dense']['median_ms'],4),round(r['paths'][r['selected']]['median_ms'],4),round(r['paths']['scan_unknown']['median_ms'],4)) for r in rows if r['phase']=='holdout'],stateful=report['stateful'],stencil=[(r['fraction'],r['closure_count'],round(r['paths']['dense']['median_ms']/r['paths']['sparse_with_closure']['median_ms'],3)) for r in sr]),indent=2))

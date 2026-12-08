import numpy as np, time, json, pathlib
from engine import ExactEngine,oracle
R=np.random.default_rng(20261207);n=2**20; x=R.integers(0,2**32,n,dtype=np.uint32);y=R.integers(0,2**32,n,dtype=np.uint32);k=R.integers(0,4,n,dtype=np.uint8)
rows=[]
for frac in (0,.0001,.001,.01,.05,1.):
    m=int(n*frac);ids=np.sort(R.choice(n,m,replace=False));a=ExactEngine(x,y,k,.01);b=ExactEngine(x,y,k,0.);a.update(ids,x=x[ids]);b.update(ids,x=x[ids]);ta=[];tb=[];xx=x.copy()
    for i in range(15):
        v=R.integers(0,2**32,m,dtype=np.uint32);xx[ids]=v
        for e,ts in ((a,ta),(b,tb)) if i%2==0 else ((b,tb),(a,ta)):
            t=time.perf_counter_ns();e.update(ids,x=v);ts.append((time.perf_counter_ns()-t)/1e6)
        assert a.snapshot().tobytes()==b.snapshot().tobytes()==oracle(xx,y,k).tobytes()
    rows.append(dict(fraction=frac,adaptive_ms=float(np.median(ta)),dense_ms=float(np.median(tb)),speedup=float(np.median(tb)/np.median(ta))))
pathlib.Path(__file__).with_name('api_results.json').write_text(json.dumps({'scope':'public update API; input payload prepared; validation, duplicate checking, write, execution included; snapshot excluded; both skip empty updates','rows':rows},indent=2));print(json.dumps(rows,indent=2))

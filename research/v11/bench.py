from fixtures import *
r={'platform':platform.platform(),'numpy':np.__version__,'numba':numba.__version__,'tests':{},'benchmarks':[],'scope':'CPU only, independent lanes'}
for dt in ['uint32','uint64','int64','float32','float64']:
 p=program(dt);a=Compiled(p,False);b=Compiled(p,True);count=reject=0
 for n in [1,7,33,257,4096]:
  x=data(dt,(4,n));ref=p.oracle(x);check(a.run(x),ref);check(b.run(x),ref);count+=2
  for route in ['full','sparse','auto']:
   s=State(b,x,route=route);xx=x.copy()
   for j in range(16):
    u=[]
    for ch in rng.choice(4,size=int(rng.integers(1,5)),replace=False):
     ids=rng.choice(n,size=int(rng.integers(0,n+1)),replace=False).astype(np.int64);v=data(dt,(ids.size,));u.append((int(ch),ids,v));xx[ch,ids]=v
    s.update(u);check(s.out,p.oracle(xx));check(s.x,xx);count+=2
   for bad in [[(0,np.array([0]),x[0,:1]),(1,np.array([n]),x[1,:1])],[(0,np.array([0,0]),np.repeat(x[0,:1],2))],[(4,np.array([0]),x[0,:1])],[(0,np.array([0]),np.array([0],dtype=np.int8))],[(0,np.array([0]),x[0,:1]),(0,np.array([0]),x[0,:1])],[(0,np.array([-1]),x[0,:1])],[(0,np.array([2**64-1],np.uint64),x[0,:1])]]:
    old=s.x.copy();o=s.out.copy()
    try:s.update(bad);raise AssertionError('invalid update accepted')
    except ValueError:pass
    check(s.x,old);check(s.out,o);reject+=1
 r['tests'][dt]={'bitwise_checks':count,'rejected_batches_unchanged':reject,'ops_original':a.op_count,'ops_optimized':b.op_count,'passes':b.optimizations};print(dt,r['tests'][dt],flush=True)
 if dt in ('uint64','float64'):
  n=2**18;x=data(dt,(4,n));oa=a.run(x);ob=b.run(x);check(oa,ob);tt={'original':[],'optimized':[]}
  for j in range(17):
   ks=[('original',a,oa),('optimized',b,ob)]
   for name,k,out in (ks if j%2==0 else ks[::-1]):
    t=time.perf_counter_ns();k.run(x,out);tt[name].append((time.perf_counter_ns()-t)/1e6)
  r['benchmarks'].append({'dtype':dt,'kind':'dense','n':n,'times':{k:stats(v) for k,v in tt.items()}})
  for frac in [0,.0001,.001,.01,.05,.25,1]:
   k=int(n*frac);ids=rng.choice(n,k,replace=False).astype(np.int64);u=[[(0,ids,data(dt,(k,))),(1,ids,data(dt,(k,)))] for _ in range(2)];ss={q:State(b,x,route=q) for q in ['full','sparse','auto']};tt={q:[] for q in ss};routes={}
   for j in range(12):
    order=list(ss);random.Random(j).shuffle(order)
    for q in order:
     t=time.perf_counter_ns();routes[q]=ss[q].update(u[j%2]);elapsed=(time.perf_counter_ns()-t)/1e6
     if j:tt[q].append(elapsed)
    for q in ['sparse','auto']:check(ss[q].out,ss['full'].out)
   r['benchmarks'].append({'dtype':dt,'kind':'update','fraction':frac,'n':n,'routes':routes,'times':{q:stats(v) for q,v in tt.items()}});print(dt,frac,{q:round(float(np.median(v)),6) for q,v in tt.items()},flush=True)
 open('results.json','w').write(json.dumps(r,indent=2))

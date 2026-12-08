from fixtures import *
r={'tests':{},'seed':20261207}
for dt in ['uint32','uint64','int64','float32','float64']:
 count=0
 for trial in range(5):
  p=Program(dt,4);zero=p.const(0);one=p.const(1);pool=list(range(6));
  for i in range(36):
   op=['add','sub','mul','neg'][rng.integers(4)];left=int(rng.choice(pool));right=int(rng.choice(pool[:6] if op=='mul' else pool));j=p.op(op,left) if op=='neg' else p.op(op,left,right);pool.append(j)
   if i%5==0:pool.append(p.op(op,left) if op=='neg' else p.op(op,left,right))
  p.output(pool[-1],pool[-4],pool[-7],zero);a=Compiled(p,False);b=Compiled(p,True)
  for n in [1,19,4096]:
   x=data(dt,(4,n));ref=p.oracle(x);check(a.run(x),ref);check(b.run(x),ref);count+=2
 # explicit ordered cancellation; must preserve distinct FP results
 if dt.startswith('float'):
  p=Program(dt,3);p.output(p.op('add',p.op('add',0,1),2),p.op('add',0,p.op('add',1,2)))
  x=np.array([[1e20],[-1e20],[3]],dtype=dt);ref=p.oracle(x);assert ref[0,0]==3 and ref[1,0]==0;check(Compiled(p).run(x),ref);count+=1
 r['tests'][dt]={'bitwise_checks':count};print(dt,count,flush=True)
open('fuzz_results.json','w').write(json.dumps(r,indent=2))

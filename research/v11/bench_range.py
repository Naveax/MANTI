from fixtures import *
from engine import choose_dense
r={'tests':{},'ranges':[],'tuning':[]}
for dt in ['uint32','uint64','int64','float32','float64']:
 p=program(dt);k=Compiled(p);checks=rejects=0
 for n in [1,17,513]:
  x=data(dt,(4,n));s=State(k,x);xx=x.copy()
  for j in range(30):
   u=[]
   for ch in rng.choice(4,size=int(rng.integers(1,5)),replace=False):
    start=int(rng.integers(n+1));v=data(dt,(int(rng.integers(n-start+1)),));u.append((int(ch),start,v));xx[ch,start:start+v.size]=v
   s.update_ranges(u);check(s.x,xx);check(s.out,p.oracle(xx));checks+=2
  for bad in [[(0,0,x[0,:1]),(1,n,x[1,:1])],[(0,-1,x[0,:1])],[(0,0,x[0,:1]),(0,0,x[0,:1])],[(0,0,np.array([1],np.int8))],[(5,0,x[0,:1])]]:
   old=s.x.copy();out=s.out.copy()
   try:s.update_ranges(bad);raise AssertionError('accepted invalid')
   except ValueError:pass
   check(s.x,old);check(s.out,out);rejects+=1
  for badout in [np.empty((1,n),dt),np.empty((3,n),np.int8),x[:3],np.empty((3,n*2),dt)[:,::2]]:
   try:k.run(x,badout);raise AssertionError('accepted bad buffer')
   except ValueError:rejects+=1
 r['tests'][dt]={'bitwise_checks':checks,'rejected':rejects};print(dt,r['tests'][dt],flush=True)
 if dt not in ('uint64','float64'):continue
 n=2**18;x=data(dt,(4,n));selected,tune=choose_dense(p,x,21);hold=data(dt,(4,n));check(selected.run(hold),p.oracle(hold));r['tuning'].append({'dtype':dt,**tune,'holdout_exact':True})
 for f in [.0001,.001,.01,.05,.25,1]:
  m=int(f*n);start=(n-m)//2;ids=np.arange(start,start+m,dtype=np.int64);vv=[[data(dt,(m,)) for _ in range(2)] for j in range(2)];a=State(k,x);b=State(k,x);tt={'indexed':[],'ranges':[]}
  for j in range(14):
   v=vv[j%2];u=[(i,ids,v[i]) for i in range(2)];w=[(i,start,v[i]) for i in range(2)]
   for name,s,arg in ([('indexed',a,u),('ranges',b,w)] if j%2==0 else [('ranges',b,w),('indexed',a,u)]):
    t=time.perf_counter_ns();(s.update if name=='indexed' else s.update_ranges)(arg);elapsed=(time.perf_counter_ns()-t)/1e6
    if j>=3:tt[name].append(elapsed)
   check(a.out,b.out);check(a.x,b.x)
  r['ranges'].append({'dtype':dt,'fraction':f,'n':n,'times':{q:stats(v) for q,v in tt.items()}});print(dt,f,{q:round(float(np.median(v)),6) for q,v in tt.items()},flush=True)
open('range_results.json','w').write(json.dumps(r,indent=2))

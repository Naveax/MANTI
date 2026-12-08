from bench import *
for name,types in [('narrow_mul',[V,V,V,Z,U]),('narrow_div',[V,V,V,V,Z,U])]:
 f=getattr(L,name);f.argtypes=types;f.restype=None
rng=np.random.default_rng(55); rows=[]; checks=0
for b in range(1,32):
 a=rng.integers(0,1<<b,N,dtype=np.uint64);v=rng.integers(1,1<<b,N,dtype=np.uint64)
 dt=lambda b:np.dtype('u'+str(next(k for k in (1,2,4,8) if k*8>=b)))
 na=a.astype(dt(b));nv=v.astype(dt(b))
 for op,w in [('mul',2*b),('div',b+2)]:
  pa,pb=pack(a,w),pack(v,w);po=np.empty_like(pa);pr=np.empty_like(pa)
  if op=='mul':
   out=np.empty(N,dt(2*b));f=lambda:L.multiply(p(pa),p(pb),p(po),len(po),w,b);base=lambda:L.narrow_mul(p(na),p(nv),p(out),N,b)
   base();f();assert np.array_equal(out,a*v) and np.array_equal(unpack(po,w,N),a*v);checks+=N*2
  else:
   out=np.empty_like(na);rem=np.empty_like(na)
   if N%(64//w):
    for j in range(N%(64//w),64//w):pb[-1]|=np.uint64(1<<(j*w))
   f=lambda:L.divide(p(pa),p(pb),p(po),p(pr),len(po),w,b);base=lambda:L.narrow_div(p(na),p(nv),p(out),p(rem),N,b)
   base();f();assert np.array_equal(out,a//v) and np.array_equal(rem,a%v) and np.array_equal(unpack(po,w,N),a//v) and np.array_equal(unpack(pr,w,N),a%v);checks+=N*4
  # divisor 1 is known for b=1: also use native copy/zero fill as baseline
  if op=='div' and b==1:base=lambda:(np.copyto(out,na),rem.fill(0))
  if op=='mul' and b==1:base=lambda:np.copyto(out,na)
  ts=[];bs=[]
  for i in range(21):
   for fn,arr in ((f,ts),(base,bs)) if i%2==0 else ((base,bs),(f,ts)):
    t=time.perf_counter_ns();fn();arr.append(time.perf_counter_ns()-t)
  rows.append(dict(op=op,b=b,w=w,packed_ns=S.median(ts),native_ns=S.median(bs),wins=sum(x<y for x,y in zip(ts,bs))))
pathlib.Path('narrow.json').write_text(json.dumps(dict(rows=rows,comparisons=checks),indent=2))
for op in ('mul','div'):
 print(op,sorted((d for d in rows if d['op']==op),key=lambda d:d['native_ns']/d['packed_ns'],reverse=True)[:5])
print('checks',checks)

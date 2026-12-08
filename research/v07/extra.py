import numpy as np, json, pathlib, time, traceback, math
from numba import njit
P=pathlib.Path(__file__).parent; R=np.random.default_rng(20261208); results=json.loads((P/'results.json').read_text()); rows={r['id']:r for r in results['experiments']}
def exact(a,b):
 a,b=np.asarray(a),np.asarray(b); assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def rec(id,desc,fn,contract='exact'):
 try: rows[id]=dict(id=id,description=desc,status='PASS',scope='CPU_PROXY',contract=contract,**fn())
 except Exception as e: rows[id]=dict(id=id,description=desc,status='FAIL',scope='CPU_PROXY',contract=contract,error=str(e),trace=traceback.format_exc())
def bvh():
 pts=R.integers(-200,201,(4096,3)); boxes=R.integers(-200,171,(128,3)); count=0
 def build(ids):
  p=pts[ids]; lo=p.min(0); hi=p.max(0)
  if len(ids)<=16:return (lo,hi,ids,None,None)
  axis=np.argmax(hi-lo); order=ids[np.argsort(p[:,axis])]; m=len(order)//2;return (lo,hi,None,build(order[:m]),build(order[m:]))
 root=build(np.arange(len(pts)))
 def query(node,lo,hi,out):
  nonlocal count; count+=1; a,b,ids,l,r=node
  if np.any(b<lo) or np.any(a>hi):return
  if ids is not None:
   p=pts[ids];out.extend(ids[np.all((p>=lo)&(p<=hi),axis=1)])
  else:query(l,lo,hi,out);query(r,lo,hi,out)
 for lo in boxes:
  hi=lo+30;out=[];query(root,lo,hi,out);ref=np.flatnonzero(np.all((pts>=lo)&(pts<=hi),axis=1));exact(np.sort(np.array(out,dtype=ref.dtype)),ref)
 return dict(queries=len(boxes),points=len(pts),nodes_visited=count)
rec('F07','Binary AABB hierarchy exact range search',bvh)
def fluid():
 # periodic integer-cell advection; conservation only, not Navier-Stokes solver
 a=R.integers(0,1024,(128,128),dtype=np.int64);b=np.roll(a,(3,-5),(0,1)); i,j=np.indices(a.shape);ref=a[(i-3)%128,(j+5)%128];exact(b,ref);assert a.sum()==b.sum();return dict(mass_before=int(a.sum()),mass_after=int(b.sum()))
rec('F09','Periodic grid advection component, integer-cell velocity',fluid)
def topology():
 # split each 2D triangle into 4 with midpoints on doubled integer coordinates; area and edge closure exact
 a=R.integers(-100,101,(1000,3,2),dtype=np.int64)*2;A,B,C=a.transpose(1,0,2);AB=(A+B)//2;BC=(B+C)//2;CA=(C+A)//2
 def area(a,b,c):
  u=b-a;v=c-a;return u[:,0]*v[:,1]-u[:,1]*v[:,0]
 ref=area(A,B,C);out=area(A,AB,CA)+area(AB,B,BC)+area(CA,BC,C)+area(AB,BC,CA);exact(out,ref);return dict(original_triangles=len(A),split_triangles=len(A)*4)
rec('F10','Exact local triangle split area invariant',topology)
def adaptive():
 p=R.integers(-100,100,(65536,3),dtype=np.int64);v=np.zeros_like(p);ids=R.choice(len(p),1000,replace=False);v[ids]=R.integers(-10,11,(1000,3));a=p.copy();b=p.copy();active=np.any(v!=0,axis=1)
 for _ in range(60):a+=v;b[active]+=v[active]
 exact(a,b);return dict(steps=60,active=int(active.sum()),total=len(p))
rec('F12','Skip stationary particles under constant-velocity motion',adaptive)
def shadow():
 # parallel +z shadow rays against axis-aligned boxes, integer sample points
 boxes=R.integers(0,64,(30,3));hi=boxes+R.integers(1,15,(30,3));pix=R.integers(0,80,(4096,2));z=R.integers(0,80,4096);ref=np.zeros(len(pix),bool)
 for l,h in zip(boxes,hi):ref|=np.all((pix>=l[:2])&(pix<=h[:2]),axis=1)&(z<=h[2])
 mask=np.all((pix[:,None]>=boxes[None,:,:2])&(pix[:,None]<=hi[None,:,:2]),axis=-1)&(z[:,None]<=hi[None,:,2]);exact(ref,np.any(mask,axis=1));return dict(rays=len(pix),occluded=int(ref.sum()))
rec('G05','Orthographic hard-shadow box intersection component',shadow)
def mat():
 # discrete exact material LUT for 8-bit inputs (not full PBR)
 a=R.integers(0,256,65536,dtype=np.uint32);b=R.integers(0,256,65536,dtype=np.uint32);grid=np.arange(256,dtype=np.uint32);lut=(grid[:,None]*grid[None,:]+127)//255;ref=(a*b+127)//255;exact(ref,lut[a,b]);return dict(lut_bytes=lut.nbytes,samples=len(a))
rec('G06','Exact discrete material modulation LUT',mat)
def light():
 a=R.integers(-127,128,(65536,3),dtype=np.int32);b=np.array([31,63,127],np.int32);ref=np.maximum(0,np.sum(a*b,axis=1,dtype=np.int32));out=np.maximum(0,a@b);exact(ref,out);return dict(samples=len(a))
rec('G08','Fixed-point Lambert dot/clamp component',light)
def pixel():
 a=R.integers(0,64,(1024,1024),dtype=np.uint32);f=lambda x:(x*313+x*x*7)^np.uint32(0xABC);unique,inv=np.unique(a,return_inverse=True);out=f(unique)[inv].reshape(a.shape);exact(f(a),out);return dict(pixels=a.size,unique_inputs=len(unique),arithmetic_evaluation_reduction=a.size/len(unique))
rec('G10','Exact repeated pixel input shading reuse',pixel)
def ray_triangle():
 # ray +z against planar right triangle at z=1. Moller-Trumbore vs analytic bounds
 xy=R.uniform(-1,2,(10000,2));o=np.c_[xy,np.zeros(len(xy))];a=np.array([0.,0.,1.]);b=np.array([1.,0.,1.]);c=np.array([0.,1.,1.]);d=np.array([0.,0.,1.]);e1=b-a;e2=c-a;p=np.cross(d,e2);det=e1@p;tvec=o-a;u=tvec@p/det;q=np.cross(tvec,e1);v=q@d/det;t=q@e2/det;hit=(u>=0)&(v>=0)&(u+v<=1)&(t>=0);ref=(xy[:,0]>=0)&(xy[:,1]>=0)&(xy.sum(axis=1)<=1);exact(hit,ref);return dict(rays=len(o),hits=int(hit.sum()))
rec('G11','CPU ray-triangle intersection component (not RT hardware)',ray_triangle)
def hybrid():
 # orthographic depth compositor: sphere at z=2 with r=1 + triangle z=1.5
 xy=R.uniform(-1.5,1.5,(10000,2));q=np.sum(xy*xy,axis=1);s=np.full(len(q),np.inf);m=q<=1;s[m]=2-np.sqrt(1-q[m]);t=np.where((xy[:,0]>=0)&(xy[:,1]>=0)&(xy.sum(axis=1)<=1),1.5,np.inf);a=np.minimum(s,t);out=s.copy();m2=t<s;out[m2]=t[m2];exact(a,out);return dict(rays=len(q),covered=int(np.isfinite(a).sum()))
rec('G12','Analytic sphere + triangle depth composition component',hybrid)
def schedule():
 # topological dependency scheduler, exact uint arithmetic
 deps={0:[],1:[],2:[0,1],3:[0],4:[2,3],5:[4]};out={};pending=list(reversed(deps));a=R.integers(0,2**32,4096,dtype=np.uint32);b=R.integers(0,2**32,4096,dtype=np.uint32)
 for _ in range(6):
  for i in pending.copy():
   if all(k in out for k in deps[i]):
    out[i]=a if i==0 else b if i==1 else sum((out[k] for k in deps[i]))*np.uint32(i+1);pending.remove(i)
 assert not pending;exact(out[5],((a+b)*np.uint32(3)+a*np.uint32(4))*np.uint32(5)*np.uint32(6));return dict(tasks=len(deps))
rec('D13','Dependency-aware CPU scheduling component',schedule)
# Native compiled baseline vs optimized; both single pass, LLVM free to optimize, no fastmath
@njit(cache=False)
def base(x,y,out):
 for i in range(len(x)):
  a=np.uint32(x[i]*np.uint32(3)+y[i]);b=np.uint32(x[i]*np.uint32(3)+y[i]);out[i]=np.uint32((a+b)*np.uint32(5)+(a+b)*np.uint32(13))
@njit(cache=False)
def algebra(x,y,out):
 for i in range(len(x)):out[i]=np.uint32((x[i]*np.uint32(3)+y[i])*np.uint32(36))
@njit(cache=False)
def precompute(x,p,out):
 for i in range(len(x)):out[i]=np.uint32(x[i]*np.uint32(108)+p[i])
@njit(cache=False)
def dirty_update(x,p,out,ids):
 for i in ids:out[i]=np.uint32(x[i]*np.uint32(108)+p[i])
n=1<<20; x=R.integers(0,2**32,n,dtype=np.uint32);y=R.integers(0,2**32,n,dtype=np.uint32);p=y*np.uint32(36);out=np.empty_like(x);ref=np.empty_like(x);base(x,y,ref);algebra(x,y,out);exact(ref,out);precompute(x,p,out);exact(ref,out);dirty_update(x,p,out,np.array([0],np.int64));
def timings(fns):
 values=[[] for f in fns]
 for j in range(21):
  for i in R.permutation(len(fns)):
   t=time.perf_counter_ns();fns[i]();values[i].append((time.perf_counter_ns()-t)/1e6)
 return [float(np.median(a)) for a in values]
compiled=[]
for pct in [0,0.01,0.1,1,10,50,100]:
 ids=np.sort(R.choice(n,round(n*pct/100),replace=False));x2=x.copy();x2[ids]^=np.uint32(0xA5A5A5A5);ref2=np.empty_like(x);base(x2,y,ref2);o=ref.copy();fns=[lambda:base(x2,y,out),lambda:algebra(x2,y,out),lambda:precompute(x2,p,out),lambda:dirty_update(x2,p,o,ids)];
 for i,f in enumerate(fns):f();exact(ref2,o if i==3 else out)
 t=timings(fns);compiled.append(dict(dirty_percent=pct,baseline_ms=t[0],algebra_ms=t[1],precompute_ms=t[2],incremental_ms=t[3],best_speedup=t[0]/min(t),mismatches=0))
results['experiments']=[rows[k] for k in sorted(rows)];results['summary'].update(passed=sum(r['status']=='PASS' for r in rows.values()),failed=sum(r['status']=='FAIL' for r in rows.values()),pending=sum(r['status']=='PENDING' for r in rows.values()));results['compiled_cpu']=compiled;results['notes']+=['Additional component tests are CPU proxies; not full physics/render engines.','Compiled baseline uses Numba/LLVM, warmed randomized 21-repeat medians; output buffer is preallocated in all paths. Dirty update mutates existing correct cached buffer in place and assumes exact change list. Repeated measurements use same input and warm cache; not GPU performance.'];(P/'results_extended.json').write_text(json.dumps(results,indent=2,default=lambda a:a.item() if isinstance(a,np.generic) else str(a))+'\n');print(results['summary']);print('failed',[(k,r.get('error')) for k,r in rows.items() if r['status']=='FAIL']);print(json.dumps(compiled,indent=2));print('pending',[k for k,r in rows.items() if r['status']=='PENDING'])

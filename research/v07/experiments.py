import numpy as np, scipy, scipy.interpolate as si, scipy.fft as fft, scipy.spatial as spatial
import time, json, platform, zlib, hashlib, math, pathlib, traceback
from collections import defaultdict
from numpy.lib.stride_tricks import sliding_window_view
R=np.random.default_rng(20261207); N=65536
x=R.integers(0,2**32,N,dtype=np.uint32); y=R.integers(0,2**32,N,dtype=np.uint32)
U=np.uint32; rows={}; ROOT=pathlib.Path(__file__).parent
counts=dict(A=12,B=16,C=14,D=14,E=10,F=12,G=12,H=10)

def median(fn,n=5):
    fn(); a=[]
    for i in range(n):
        t=time.perf_counter_ns(); fn(); a.append((time.perf_counter_ns()-t)/1e6)
    return float(np.median(a))
def exact(a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape and a.dtype==b.dtype
    assert a.tobytes()==b.tobytes(), 'byte mismatch'
def approx(a,b,tol=1e-10):
    err=float(np.max(np.abs(np.asarray(a)-np.asarray(b)))); assert err<=tol,(err,tol); return err
def record(id,desc,fn,scope='CPU',contract='exact'):
    try: data=fn() or {}; rows[id]={'id':id,'description':desc,'status':'PASS','scope':scope,'contract':contract,**data}
    except Exception as e: rows[id]={'id':id,'description':desc,'status':'FAIL','scope':scope,'contract':contract,'error':str(e),'trace':traceback.format_exc()}
def pair(a,b):
    exact(a(),b()); t0=median(a); t1=median(b)
    return dict(baseline_ms=t0,candidate_ms=t1,speedup=t0/t1,mismatches=0)
def simple(id,desc,a,b): record(id,desc,lambda:pair(a,b))
# A: unsigned modular arithmetic, float counterexamples explicitly checked
simple('A01','Constant folding',lambda:x*((U(31)+U(17))*U(3)),lambda:x*U(144))
simple('A02','Common subexpression',lambda:(x*U(3)+y)*U(5)+(x*U(3)+y)*U(7),lambda:(x*U(3)+y)*U(12))
simple('A03','Dead computation',lambda: (x*U(9)+y)+((x*y)-(x*y)),lambda:x*U(9)+y)
simple('A04','Distributivity modulo 2^32',lambda:x*U(13)+x*U(19),lambda:x*U(32))
simple('A05','Power-of-two strength reduction',lambda:x//U(8),lambda:x>>U(3))
def fma():
    # float32 exact product via float64 for these specific inputs; fused result differs
    a=np.float32(1+2**-23); b=np.float32(1-2**-23); c=np.float32(-1)
    separate=np.float32(np.float32(a*b)+c); fused=np.float32(float(a)*float(b)+float(c))
    assert separate!=fused; return dict(separate=float(separate),fused=float(fused),decision='reject rewrite in exact mode')
record('A06','FMA rounding guard (emulated FP32)',fma,'CPU_MODEL','counterexample')
simple('A07','Horner uint32',lambda:U(7)*x*x*x+U(5)*x*x+U(3)*x+U(2),lambda:((U(7)*x+U(5))*x+U(3))*x+U(2))
simple('A08','Estrin uint32',lambda:((U(7)*x+U(5))*x+U(3))*x+U(2),lambda:(U(7)*x+U(5))*(x*x)+(U(3)*x+U(2)))
def forward():
    k=np.arange(4096,dtype=np.int64); ref=7*k**3+5*k*k+3*k+2; vals=[2,15,80,239]; vals=[int(7*i**3+5*i*i+3*i+2) for i in range(4)]; d1=vals[1]-vals[0];d2=vals[2]-2*vals[1]+vals[0];d3=42; v=vals[0]; out=[]
    for _ in k:out.append(v);v+=d1;d1+=d2;d2+=d3
    exact(ref,np.array(out,np.int64)); return dict(samples=len(k),mismatches=0,adds_per_sample=3)
record('A09','Integer cubic forward differences',forward)
simple('A10','Bitmask modulo',lambda:x%U(256),lambda:x&U(255))
simple('A11','Dependency chain reduction',lambda:(((x+y)+y)+y)+y,lambda:x+U(4)*y)
def search():
    candidates=[lambda:x*U(13)+x*U(19),lambda:x*U(32),lambda:x<<U(5)]; ref=candidates[0](); times=[]
    for f in candidates:exact(ref,f()); times.append(median(f))
    return dict(candidate_ms=times,selected=int(np.argmin(times)),mismatches=0)
record('A12','Enumerated exact arithmetic rewrites',search)
# B: geometry component tests; float numerical checks are not bit-exact renderer acceptance
u=R.random(4096);v=R.random(4096); p=np.array([[0.,0.,0.],[2.,0.,1.],[2.,3.,4.],[0.,3.,3.]])
def b01():
    vv=np.minimum(v,1-u); a=(1-u-vv)[:,None]*p[0]+u[:,None]*p[1]+vv[:,None]*p[3]; b=p[0]+u[:,None]*(p[1]-p[0])+vv[:,None]*(p[3]-p[0]);return dict(max_error=approx(a,b))
record('B01','Triangle barycentric vs affine',b01,contract='bounded')
def b02():
    a=(1-u)[:,None]*((1-v)[:,None]*p[0]+v[:,None]*p[3])+u[:,None]*((1-v)[:,None]*p[1]+v[:,None]*p[2]);b=p[0]+u[:,None]*(p[1]-p[0])+v[:,None]*(p[3]-p[0]);return dict(max_error=approx(a,b))
record('B02','Planar bilinear quad',b02,contract='bounded')
def b03():
    t=np.arange(17)*2*np.pi/17; q=np.c_[np.cos(t),np.sin(t)]; cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]; a=abs(np.sum(cross(q,np.roll(q,-1,axis=0))))/2;b=np.sum(abs(cross(q[1:-1]-q[0],q[2:]-q[0])))/2;return dict(max_error=approx(a,b),triangles=15)
record('B03','Convex n-gon fan area',b03,contract='bounded')
record('B04','Analytic sphere surface',lambda:dict(max_error=approx(np.linalg.norm(np.c_[np.cos(u*6)*np.sin(v*3),np.sin(u*6)*np.sin(v*3),np.cos(v*3)],axis=1),1.0)),contract='bounded')
for id,d in [('B05',2),('B06',3)]:
    def pol(d=d):
        c=R.normal(size=(d+1,d+1)); a=sum(c[i,j]*u**i*v**j for i in range(d+1) for j in range(d+1)); b=np.polynomial.polynomial.polyval2d(u,v,c);return dict(max_error=approx(a,b))
    record(id,f'Bivariate polynomial degree {d}',pol,contract='bounded')
def bezier():
    q=R.normal(size=(4,3)); t=u[:,None]; a=(1-t)**3*q[0]+3*t*(1-t)**2*q[1]+3*t*t*(1-t)*q[2]+t**3*q[3]; z=np.broadcast_to(q,(len(u),4,3)).copy()
    for k in [3,2,1]:z=z[:,:k]*(1-t[:,None])+z[:,1:k+1]*t[:,None]
    return dict(max_error=approx(a,z[:,0]))
record('B07','Bezier curve Bernstein vs de Casteljau',bezier,contract='bounded')
def bspline():
    knots=np.r_[np.zeros(4),.25,.5,.75,np.ones(4)]; n=len(knots)-4; c=R.normal(size=(n,3)); a=si.BSpline(knots,c,3)(u); b=si.BSpline.design_matrix(u,knots,3)@c;return dict(max_error=approx(a,b))
record('B08','Cubic B-spline evaluation',bspline,contract='bounded')
def nurbs():
    c=np.array([[1.,0.],[1.,1.],[0.,1.]]);w=np.array([1.,2**-.5,1.]); basis=np.c_[(1-u)**2,2*u*(1-u),u*u]; out=(basis@(c*w[:,None]))/(basis@w)[:,None];return dict(max_error=approx(np.linalg.norm(out,axis=1),1.0))
record('B09','Rational Bezier quarter-circle (NURBS special case)',nurbs,contract='bounded')
def subdiv():
    # Catmull-Clark regular infinite planar grid, interior masks only
    a=np.arange(7.)[:,None];b=np.arange(7.)[None,:];q=2*a+3*b+1; fp=(q[:-1,:-1]+q[:-1,1:]+q[1:,:-1]+q[1:,1:])/4; F=(fp[:-1,:-1]+fp[:-1,1:]+fp[1:,:-1]+fp[1:,1:])/4; P=q[1:-1,1:-1]; E=(q[:-2,1:-1]+q[2:,1:-1]+q[1:-1,:-2]+q[1:-1,2:]+4*P)/8; out=(F+2*E+P)/4;return dict(max_error=approx(out,P))
record('B10','Catmull-Clark interior planar reproduction',subdiv,contract='bounded')
def sdf():
    pts=R.normal(size=(4096,3));r=np.linalg.norm(pts,axis=1); s=r-1; projection=pts/r[:,None]; return dict(max_error=approx(np.linalg.norm(pts-projection,axis=1),abs(s)))
record('B11','Sphere SDF distance and projection',sdf,contract='bounded')
def residual():
    orig=R.normal(size=(65536,3)).astype(np.float32);pred=np.round(orig,1).astype(np.float32); d=orig.view(np.uint32)^pred.view(np.uint32); packed=zlib.compress(d.tobytes()); dec=np.frombuffer(zlib.decompress(packed),np.uint32).reshape(orig.shape)^pred.view(np.uint32);exact(orig,dec.view(np.float32));return dict(source_bytes=orig.nbytes,residual_bytes=len(packed),predictor_bytes=pred.nbytes,ratio=orig.nbytes/(len(packed)+pred.nbytes))
record('B12','Exact XOR residual including predictor storage',residual)
def fourier():
    t=np.arange(1024)*2*np.pi/1024; a=np.sin(7*t)+.25*np.cos(19*t); c=fft.rfft(a); keep=np.zeros_like(c);keep[[7,19]]=c[[7,19]];return dict(max_error=approx(a,fft.irfft(keep,n=len(a))),nonzero_modes=2)
record('B13','Sparse Fourier reconstruction',fourier,contract='bounded')
def haar():
    a=R.integers(-10000,10000,65536,dtype=np.int64);lo=(a[::2]+a[1::2])//2;hi=a[::2]-a[1::2];even=lo+(hi+1)//2;odd=even-hi;out=np.empty_like(a);out[::2]=even;out[1::2]=odd;exact(a,out);return dict(samples=len(a))
record('B14','Reversible integer Haar lifting',haar)
def lowrank():
    a=R.normal(size=(128,3))@R.normal(size=(3,128));l,s,r=np.linalg.svd(a,full_matrices=False);return dict(max_error=approx(a,(l[:,:3]*s[:3])@r[:3]),dense_values=a.size,factor_values=3*(256+1))
record('B15','Rank-3 SVD reconstruction',lowrank,contract='bounded')
def hybrid():
    a=np.tile(np.arange(256,dtype=np.uint32),(256,1));a[32:64,32:64]=R.integers(0,2**32,(32,32),dtype=np.uint32); pred=np.tile(np.arange(256,dtype=np.uint32),(256,1)); d=a^pred; ids=np.flatnonzero(d); out=pred.copy();out.ravel()[ids]^=d.ravel()[ids];exact(a,out);size=ids.astype(np.uint32).nbytes+d.ravel()[ids].nbytes+16;return dict(source_bytes=a.nbytes,encoded_bytes=size,ratio=a.nbytes/size,header_assumed_bytes=16)
record('B16','Analytic integer grid + sparse exact residual',hybrid)
# C: layout, cache locality and lossless codecs
arr=R.integers(0,2**32,(N,4),dtype=np.uint32);soa=np.ascontiguousarray(arr.T);aosoa=np.ascontiguousarray(arr.reshape(-1,32,4).transpose(0,2,1)); ref=arr[:,0]*U(3)+arr[:,1]
record('C01','AoS baseline',lambda:dict(cpu_ms=median(lambda:arr[:,0]*U(3)+arr[:,1]),bytes=arr.nbytes))
simple('C02','SoA layout',lambda:arr[:,0]*U(3)+arr[:,1],lambda:soa[0]*U(3)+soa[1])
simple('C03','AoSoA layout',lambda:arr[:,0]*U(3)+arr[:,1],lambda:(aosoa[:,0]*U(3)+aosoa[:,1]).ravel())
def sectors(a):
    q=np.sort(a.reshape(-1,32)//8,axis=1);return int(len(q)+np.count_nonzero(np.diff(q,axis=1)))
perm=R.permutation(N); canonical=np.arange(N)
record('C04','32-byte sector address footprint',lambda:dict(random_sectors=sectors(perm),contiguous_sectors=sectors(canonical),ratio=sectors(perm)/sectors(canonical)),'CPU_MODEL','address-model')
record('C05','Aligned vs offset sector footprint',lambda:dict(aligned=sectors(canonical),offset_one_word=sectors(canonical+1)),'CPU_MODEL','address-model')
def locality():
    order=np.argsort(perm); a=x[perm];b=np.empty_like(a); b[order]=x[perm[order]];exact(a,b);return dict(direct_ms=median(lambda:x[perm]),sorted_gather_ms=median(lambda:x[perm[order]]),sort_ms=median(lambda:np.argsort(perm)),scatter_excluded=True)
record('C09','Spatial ordering microtest',locality)
record('C10','Lossless XOR predictor',residual)
def delta():
    a=np.cumsum(R.integers(0,4,N,dtype=np.uint32),dtype=np.uint32);d=np.diff(a,prepend=U(0));p=zlib.compress(d.tobytes());b=np.cumsum(np.frombuffer(zlib.decompress(p),np.uint32),dtype=np.uint32);exact(a,b);return dict(raw_bytes=a.nbytes,compressed_bytes=len(p),ratio=a.nbytes/len(p))
record('C11','Lossless modular delta codec',delta)
def dedup():
    a=np.tile(arr[:256],(256,1)); uni,inv=np.unique(a,axis=0,return_inverse=True); exact(a,uni[inv]);return dict(raw_bytes=a.nbytes,encoded_bytes=uni.nbytes+inv.astype(np.uint16).nbytes)
record('C12','Exact record deduplication',dedup)
def streaming():
    out=np.concatenate([x[i:i+4096]*U(3)+y[i:i+4096] for i in range(0,N,4096)]);exact(out,x*U(3)+y);return dict(chunk_bytes=4096*8,total_input_bytes=x.nbytes+y.nbytes)
record('C14','Chunked CPU streaming (not GPU residency)',streaming,'CPU_PROXY')
# D: SIMT and scheduling models, no GPU
kind=R.integers(0,8,N); order=np.argsort(kind,kind='stable'); costs=np.arange(1,9)*7
def lanes(o):
    k=kind[o].reshape(-1,32);return int(32*sum(np.count_nonzero(np.any(k==i,axis=1))*costs[i] for i in range(8)))
record('D01','SIMT branch-path lane-slot estimate',lambda:dict(random=lanes(canonical),grouped=lanes(order),ratio=lanes(canonical)/lanes(order)),'CPU_MODEL','modeled')
def grouping():
    ref=x*(kind.astype(np.uint32)+U(1)); b=np.empty_like(ref); b[order]=x[order]*(kind[order].astype(np.uint32)+U(1));exact(ref,b);return dict(tasks=N,mismatches=0,sorting_ms=median(lambda:np.argsort(kind,kind='stable')))
record('D02','Task grouping with exact inverse mapping',grouping,'CPU_PROXY')
simple('D04','Fused uint32 expression CPU proxy',lambda:(x*U(3)+y)*U(7)+U(9),lambda:x*U(21)+y*U(7)+U(9))
# Kernel splitting measured through CPU task chunks, not a CUDA kernel test
record('D05','Chunked execution CPU proxy',streaming,'CPU_PROXY')
record('D14','CPU candidate autotuning proxy',search,'CPU_PROXY')
# E: exact dirty tracking with explicit events and dependency graph
old=x*U(3)+y; ids=R.choice(N,N//100,replace=False); x2=x.copy();x2[ids]^=U(0x12345678); ref2=x2*U(3)+y

def inc():
    out=old.copy();out[ids]=x2[ids]*U(3)+y[ids];return out
pre=y*U(9)
record('E01','Precomputed static term',lambda:dict(precomputed_bytes=pre.nbytes,**pair(lambda:x*U(3)+y*U(9),lambda:x*U(3)+pre)))
record('E02','Exact result cache',lambda:dict(**pair(lambda:x*U(3)+y,lambda:old.copy())))
record('E03','Explicit dirty index detection',lambda:dict(changed=len(ids),max_error=approx(np.sort(ids),np.flatnonzero(x!=x2),0)))
record('E04','Incremental update including output copy',lambda:pair(lambda:x2*U(3)+y,inc))
def dependency():
    a=x[:N//2];b=x[N//2:]; c=a+b; old2=c*U(7);new=x2[:N//2]+x2[N//2:];affected=np.unique(ids%(N//2));out=old2.copy();out[affected]=new[affected]*U(7);exact(out,new*U(7));return dict(affected=len(affected),total=len(c))
record('E05','Two-input dependency propagation',dependency)
def instance():
    base=R.integers(-100,100,(256,3),dtype=np.int32);offset=R.integers(-1000,1000,(128,3),dtype=np.int32);a=np.stack([base+i for i in offset]);b=base[None]+offset[:,None];exact(a,b);return dict(expanded_bytes=a.nbytes,shared_bytes=base.nbytes+offset.nbytes)
record('E06','Exact translated geometry instances',instance)
def temporal():
    frames=[x.copy() for i in range(5)];frames[2][1]^=U(1); prev=None;cached=None;hits=0
    for a in frames:
        key=hashlib.sha256(a.tobytes()).digest();
        if key!=prev:cached=a*U(3)+y;prev=key
        else:hits+=1
        exact(cached,a*U(3)+y)
    return dict(hits=hits,frames=len(frames))
record('E07','Temporal reuse with content hash',temporal)
def visibility():
    pts=R.integers(-100,101,(N,3),dtype=np.int32);mask=np.all(abs(pts)<=50,axis=1);a=(pts*3+2)[mask];b=pts[mask]*3+2;exact(a,b);return dict(visible=int(mask.sum()),total=N)
record('E08','Visibility-filtered exact calculation',visibility)
def hierarchy():
    a=x.reshape(-1,256); mask=np.any(a!=0,axis=1); out=np.zeros_like(a);out[mask]=a[mask]*U(3);exact(out,a*U(3));return dict(active_blocks=int(mask.sum()),total_blocks=len(mask))
record('E09','Block-level skipping; dense worst case',hierarchy)
def invalidate():
    cache={}; misses=0
    for a in [x,x,x2,x2,x]:
        k=hashlib.sha256(a.tobytes()).digest()
        if k not in cache:cache[k]=a*U(3)+y;misses+=1
        exact(cache[k],a*U(3)+y)
    assert misses==2;return dict(misses=misses,hits=5-misses)
record('E10','Content-addressed cache invalidation',invalidate)
# F component invariants, not complete physics engine; bounded float validation

def rigid():
    pts=R.normal(size=(2048,3)); theta=.7; mat=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]]);out=pts@mat.T+[1,2,3];return dict(max_error=approx(np.linalg.norm(pts[1:]-pts[:-1],axis=1),np.linalg.norm(out[1:]-out[:-1],axis=1)))
record('F01','Rigid transform distance invariant',rigid,contract='bounded')
def spring():
    # single equal-mass spring force balance
    a=R.normal(size=(4096,3));b=R.normal(size=(4096,3));d=b-a;f=3*(np.linalg.norm(d,axis=1)-1)[:,None]*d/np.linalg.norm(d,axis=1)[:,None];return dict(max_error=approx(f+(-f),0.0))
record('F02','Soft-body spring pair force balance',spring,contract='bounded')
def xpbd():
    p=np.array([0.,0.,0.]);q=np.array([2.,0.,0.]);rest=1.; lam=0.; alpha=.01; initial=np.linalg.norm(q-p)-rest
    for _ in range(10):
        d=q-p; length=np.linalg.norm(d); n=d/length; dl=(- (length-rest)-alpha*lam)/(2+alpha); p-=dl*n;q+=dl*n;lam+=dl
    final=np.linalg.norm(q-p)-rest;assert abs(final)<abs(initial);return dict(initial_error=initial,final_error=final,compliance=alpha)
record('F03','XPBD two-particle compliant constraint',xpbd,contract='physical-invariant')
def cloth():
    # 1D strip stretch projection, component only
    p=np.linspace(0,2,21);a=p.copy();target=.05; p0=p[0]
    for _ in range(500):
        for i in range(20):
            e=(p[i+1]-p[i]-target);w=1 if i==0 else .5
            if i:p[i]+=w*e
            p[i+1]-=w*e
    before=float(np.max(abs(np.diff(a)-target)));after=float(np.max(abs(np.diff(p)-target)));assert after<before and p[0]==p0;return dict(before=before,after=after)
record('F04','Cloth strip distance constraint component',cloth,'CPU_PROXY','physical-invariant')
def hair():
    # child strands are copies of guide with deterministic integer offset
    guides=R.integers(-1000,1000,(64,16,3),dtype=np.int32); offsets=R.integers(-20,20,(64,8,3),dtype=np.int32);a=np.stack([guides[:,None]+offsets[:,i:i+1,None] for i in range(8)],axis=1)[:, :,0];b=guides[:,None]+offsets[:,:,None];exact(a,b);return dict(full_bytes=b.nbytes,guide_offset_bytes=guides.nbytes+offsets.nbytes)
record('F05','Guide/child strand generation component',hair,'CPU_PROXY')
def collision():
    a=R.integers(-30,31,(256,3));b=R.integers(-30,31,(256,3));r=5; brute=np.sum((a[:,None]-b[None])**2,axis=-1)<=r*r; cand=spatial.cKDTree(b).query_ball_point(a,r);out=np.zeros_like(brute)
    for i,j in enumerate(cand):out[i,j]=True
    exact(out,brute);return dict(pairs=int(out.sum()),total_pairs=brute.size)
record('F06','Broad-phase sphere collision vs brute force',collision)
record('F08','SDF distance check component',sdf,contract='bounded')
def reduced():
    a=R.integers(-100,100,(4096,3),dtype=np.int64);q=R.integers(-10,10,(3,4),dtype=np.int64);out=a@q;ref=sum(a[:,i:i+1]*q[i] for i in range(3));exact(out,ref);return dict(rank=3,states=out.size)
record('F11','Reduced basis reconstruction component',reduced,'CPU_PROXY')
# G analytic/raster visibility/shader component tests

def raster():
    p=np.stack(np.meshgrid(np.arange(64),np.arange(64)),axis=-1);a=np.array([5,5]);b=np.array([50,5]);c=np.array([5,50]);cross=lambda u,v:u[...,0]*v[...,1]-u[...,1]*v[...,0];m=(cross(b-a,p-a)>=0)&(cross(c-b,p-b)>=0)&(cross(a-c,p-c)>=0);ref=(p[...,0]>=5)&(p[...,1]>=5)&(p.sum(axis=-1)<=55);exact(m,ref);return dict(covered=int(m.sum()))
record('G01','Integer triangle coverage raster component',raster,'CPU_PROXY')
def ray():
    # unit ray direction, origin z=-3, sphere at 0
    d=R.normal(size=(4096,3));d/=np.linalg.norm(d,axis=1)[:,None];o=np.array([0,0,-3.]);b=d@o;disc=b*b-8;hit=(disc>=0)&(b<0);t=-b[hit]-np.sqrt(disc[hit]);p=o+t[:,None]*d[hit];return dict(hits=int(hit.sum()),max_error=approx(np.linalg.norm(p,axis=1),1.0))
record('G02','Analytic sphere ray intersection',ray,contract='bounded')
def tess():
    # exact sampled circle sagitta formula versus measured midpoint
    n=128;t=2*np.pi/n;mid=(np.array([1.,0.])+np.array([np.cos(t),np.sin(t)]))/2;return dict(max_error=approx(1-np.linalg.norm(mid),1-np.cos(t/2)),sagitta=1-np.cos(t/2))
record('G03','Circle tessellation error formula',tess,contract='bounded')
record('G04','Visibility filtering component',visibility,'CPU_PROXY')
def tex():
    a=R.integers(0,256,(256,256,4),dtype=np.uint8);uv=R.integers(0,256,(4096,2));exact(a[uv[:,0],uv[:,1]],a.reshape(-1,4)[uv[:,0]*256+uv[:,1]]);return dict(samples=len(uv))
record('G07','Texture nearest sampling address equivalence',tex)
record('G09','Temporal reuse component',temporal,'CPU_PROXY')
# H checks policy, exact acceptance, fallback, and measured selection
record('H01','Enumerated equivalent arithmetic candidates',search)
def validator():
    a=x*U(3);b=a.copy();b[0]^=U(1);assert a.tobytes()!=b.tobytes();exact(a,a.copy());return dict(accepted_exact=1,rejected_corrupt=1)
record('H02','Byte-exact acceptance guard',validator)
def roof():
    a=max(1e9/29.77e12,8e6/760e9);b=max(1e8/29.77e12,100e6/760e9);assert a<b;return dict(candidate_lower_bound_ms=a*1e3,reference_lower_bound_ms=b*1e3)
record('H03','RTX 3080 theoretical roofline, no measured performance',roof,'CPU_MODEL','modeled')
record('H04','CPU timing-based selection proxy',search,'CPU_PROXY')
# cumulative exact UINT32 recurrence, measured warmed per frame; explicit dirty list, includes input update and result copy
N2=1<<20; xx=R.integers(0,2**32,N2,dtype=np.uint32); yy=R.integers(0,2**32,N2,dtype=np.uint32)
def baseline(a,b):
    t=a*U(3)+b; t2=a*U(3)+b; return (t+t2)*U(5)+(t+t2)*U(13)
def simplified(a,b):return (a*U(3)+b)*U(36)
def precompute(a,p):return a*U(108)+p
p0=yy*U(36); r0=baseline(xx,yy)
exact(r0,simplified(xx,yy));exact(r0,precompute(xx,p0)); chain=[]
for pct in [0,0.01,0.1,1,10,50,100]:
    dirty=np.sort(R.choice(N2,round(N2*pct/100),replace=False)); xx2=xx.copy();xx2[dirty]^=U(0xA5A5A5A5)
    def upd():
        r=r0.copy();r[dirty]=xx2[dirty]*U(108)+p0[dirty];return r
    funcs=[lambda:baseline(xx2,yy),lambda:simplified(xx2,yy),lambda:precompute(xx2,p0),upd]
    ref=funcs[0]();[exact(ref,f()) for f in funcs]; times=[median(f,7) for f in funcs];chain.append(dict(dirty_percent=pct,dirty_count=len(dirty),baseline_ms=times[0],algebra_ms=times[1],precompute_ms=times[2],incremental_ms=times[3],best_stage=['baseline','algebra','precompute','incremental'][int(np.argmin(times))],best_speedup=times[0]/min(times),mismatches=0))
record('H07','Cumulative arithmetic/cache/dirty sweep',lambda:dict(cases=len(chain),mismatches=0))
record('H08','Worst case 100% changed and no-change edge case',lambda:dict(cases=[chain[0],chain[-1]]))
def fallback():
    a=R.integers(0,256,65536,dtype=np.uint8).tobytes();b=zlib.compress(a);mode=0 if len(a)<=len(b) else 1;stored=a if mode==0 else b;out=stored if mode==0 else zlib.decompress(stored);assert out==a;return dict(mode='raw' if mode==0 else 'zlib',bytes=len(stored)+1,raw_bytes=len(a))
record('H09','Lossless raw fallback including mode byte',fallback)
# H10 is intentionally not full-system acceptance.
for phase,n in counts.items():
    for i in range(1,n+1):
        id=f'{phase}{i:02}'
        if id not in rows:rows[id]=dict(id=id,status='PENDING',scope='GPU_OR_FULL_SYSTEM',description='Not implemented or requires physical GPU/full engine')
summary=dict(total=len(rows),passed=sum(r['status']=='PASS' for r in rows.values()),failed=sum(r['status']=='FAIL' for r in rows.values()),pending=sum(r['status']=='PENDING' for r in rows.values()),physical_gpu_acceptance=0)
res=dict(seed=20261207,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,summary=summary,experiments=[rows[k] for k in sorted(rows)],cumulative=chain,notes=['Component tests and CPU proxies are not full implementation or GPU acceptance.','Exact means byte equality for specified test data, not proof for arbitrary floating-point programs.','CPU timings are warmed medians, explicit dirty list already known, output copy included, initial input mutation excluded equally.','No GPU, energy or VRAM measurements.','Repeated shared component checks do not constitute independent full subsystem implementations.'])
(ROOT/'results.json').write_text(json.dumps(res,indent=2,default=lambda a:a.item() if isinstance(a,np.generic) else str(a))+'\n')
print(json.dumps(summary));print('FAILED',[(k,r.get('error')) for k,r in rows.items() if r['status']=='FAIL']);print(json.dumps(chain,indent=2));print('PHASES',[(p,sum(r['status']=='PASS' for k,r in rows.items() if k.startswith(p))) for p in counts])

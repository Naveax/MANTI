import numpy as np, time, json, platform, hashlib
N=1<<20
rng=np.random.default_rng(20261207)
x=rng.integers(0,2**32,N,dtype=np.uint32)
y=rng.integers(0,2**32,N,dtype=np.uint32)
kind=rng.integers(0,8,N,dtype=np.int32)
src=rng.permutation(N).astype(np.int32)
C=np.arange(5,13,dtype=np.uint32); D=np.arange(13,21,dtype=np.uint32); CD=C+D
canonical=np.arange(N,dtype=np.int32)
t0=time.perf_counter()
group=np.argsort(kind,kind='stable').astype(np.int32)
local=np.lexsort((src,kind)).astype(np.int32)
inv_local=np.empty(N,np.int32); inv_local[local]=canonical
inv_src=np.empty(N,np.int32); inv_src[src]=canonical
packed_x=x[src[local]].copy(); packed_y=y[local].copy()
bounds=np.r_[0,np.cumsum(np.bincount(kind,minlength=8))]
mask_indices=[np.flatnonzero(kind==k) for k in range(8)]
prep_ms=(time.perf_counter()-t0)*1000

def rec(a,b,k,opt):
    a=a.copy()
    for _ in range(k+1):
        if opt:
            t=a*np.uint32(3)+b
            a=(t+t)*CD[k]
        else:
            t1=a*np.uint32(3)+b; t2=a*np.uint32(3)+b
            a=(t1+t2)*C[k]+(t1+t2)*D[k]
    return a

def original(xx,opt=False):
    result=np.empty(N,np.uint32)
    for k,ids in enumerate(mask_indices): result[ids]=rec(xx[src[ids]],y[ids],k,opt)
    return result

def scheduled(xx,order):
    out=np.empty(N,np.uint32)
    for k in range(8):
        ids=order[bounds[k]:bounds[k+1]]
        out[ids]=rec(xx[src[ids]],y[ids],k,True)
    return out

def packed(xx):
    # Full frame includes input packing and output scatter to canonical order.
    xp=xx[src[local]]
    out=np.empty(N,np.uint32)
    for k in range(8):
        sl=slice(bounds[k],bounds[k+1]); out[local[sl]]=rec(xp[sl],packed_y[sl],k,True)
    return out

def sector_count(address):
    sectors=np.sort(address.reshape(-1,32)//8,axis=1)
    return int(len(sectors)+np.count_nonzero(np.diff(sectors,axis=1)))

def lane_rounds(order):
    kk=kind[order].reshape(-1,32)
    # SIMT branch-path model: all lanes issue each represented class's recurrence.
    present=np.stack([(kk==k).any(axis=1) for k in range(8)],axis=1)
    return int(32*np.sum(present*np.arange(1,9)))

def timing(fn):
    fn(); arr=[]
    for _ in range(7):
        t=time.perf_counter(); fn(); arr.append((time.perf_counter()-t)*1000)
    return round(float(np.median(arr)),3)

def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()
ref=original(x)
changed=np.sort(rng.choice(N,N//100,replace=False)); x2=x.copy(); x2[changed]^=np.uint32(0xA5A5A5A5)
ref2=original(x2)
ids_dirty=inv_src[changed]

def incremental():
    out=ref.copy()
    # Include identification of dependent tasks from explicit change list, and grouping.
    positions=np.sort(inv_local[inv_src[changed]])
    for k in range(8):
        jj=positions[(positions>=bounds[k]) & (positions<bounds[k+1])]; ii=local[jj]
        out[ii]=rec(x2[src[ii]],packed_y[jj],k,True)
    return out

rows=[]
for name,order,ops,fn,fn2,layout in [
    ('S0 baseline',canonical,9,lambda:original(x),lambda:original(x2),False),
    ('S1 algebra',canonical,4,lambda:original(x,True),lambda:original(x2,True),False),
    ('S2 + group',group,4,lambda:scheduled(x,group),lambda:scheduled(x2,group),False),
    ('S3 + local',local,4,lambda:scheduled(x,local),lambda:scheduled(x2,local),False),
    ('S4 + packed',local,4,lambda:packed(x),lambda:packed(x2),True)]:
    a=fn(); b=fn2(); assert np.array_equal(a,ref) and np.array_equal(b,ref2)
    rows.append(dict(stage=name, mismatches=int(np.count_nonzero(b!=ref2)), useful_iop=int(np.sum(kind+1))*ops, modeled_lane_iop=lane_rounds(order)*ops, source_sectors=sector_count(canonical if layout else src[order]), output_sectors=sector_count(order), cpu_ms=timing(fn2)))
a=incremental(); assert np.array_equal(a,ref2)
rows.append(dict(stage='S5 + incremental',mismatches=0,useful_iop=int(np.sum(kind[ids_dirty]+1))*4,modeled_lane_iop=None,source_sectors=None,output_sectors=None,cpu_ms=timing(incremental)))
res=dict(N=N,seed=20261207,changed=int(len(changed)),changed_outputs=int(np.count_nonzero(ref!=ref2)),prep_ms=round(prep_ms,3),platform=platform.platform(),numpy=np.__version__,hash_initial=digest(ref),hash_changed=digest(ref2),rows=rows,notes=['Arithmetic is modulo 2**32 uint32; no float or GPU tests.', 'SIMT branch-path estimate assumes each distinct class in a warp executes its entire recurrence serially; actual compilers may use a shared loop or predication.', 'Sectors are 32-byte source/output address footprint per warp, not measured DRAM traffic; input packing and output scatter may offset benefits.', 'CPU uses vectorized NumPy with seven repetitions, median, includes canonical output; timings are not GPU speed.', 'Incremental assumes explicit exact change list and a one-to-one source dependency. It reuses the packed schedule and y values, reads only changed x values, and includes a full output copy.'])
print(json.dumps(res,indent=2)); open(__file__.replace('benchmark.py','results.json'),'w').write(json.dumps(res,indent=2)+'\n')

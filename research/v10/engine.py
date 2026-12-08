"""V10 exact single-writer periodic grid and general CSR graph engines.
FP32 contract: round after each add, ordered left fold, no fastmath.
UINT32 contract: arithmetic modulo 2**32. No concurrent mutation.
"""
import numpy as np
from numba import njit, prange
from v9_engine import validate_ids

@njit(inline='always',fastmath=False)
def point(x,i,shape):
    nz,ny,nx=shape; plane=nx*ny
    a=i%nx; b=(i//nx)%ny; c=i//plane
    l=i-1 if a else i+nx-1; r=i+1 if a+1<nx else i-nx+1
    d=i-nx if b else i+(ny-1)*nx; u=i+nx if b+1<ny else i-(ny-1)*nx
    # Explicit order and dtype inherited from x. uint32 cast at output is modular.
    v=x[i]+x[i]; v=v+x[i]; v=v+x[l]; v=v+x[r]; v=v+x[d]; v=v+x[u]
    if nz>1:
        f=i-plane if c else i+(nz-1)*plane; g=i+plane if c+1<nz else i-(nz-1)*plane
        v=v+x[f]; v=v+x[g]
    return v

@njit(fastmath=False)
def dense(x,out,shape):
    for i in range(x.size):out[i]=point(x,i,shape)

@njit(fastmath=False,parallel=True)
def dense_parallel(x,out,shape):
    for i in prange(x.size):out[i]=point(x,i,shape)

@njit(fastmath=False)
def dense_grid(x,out,shape):
    # Hoist coordinate division out of inner loop, no per-point division/modulo.
    nz,ny,nx=shape; plane=nx*ny
    for z in range(nz):
        prevz=((z-1)%nz)*plane; nextz=((z+1)%nz)*plane; zp=z*plane
        for y in range(ny):
            row=zp+y*nx; prevy=zp+((y-1)%ny)*nx; nexty=zp+((y+1)%ny)*nx
            for a in range(nx):
                i=row+a; l=row+(a-1 if a else nx-1); r=row+(a+1 if a+1<nx else 0)
                v=x[i]+x[i]; v=v+x[i]; v=v+x[l]; v=v+x[r]; v=v+x[prevy+a]; v=v+x[nexty+a]
                if nz>1:v=v+x[prevz+y*nx+a];v=v+x[nextz+y*nx+a]
                out[i]=v

@njit(fastmath=False,parallel=True)
def dense_grid_parallel(x,out,shape):
    nz,ny,nx=shape;plane=nx*ny
    for rowid in prange(nz*ny):
        z=rowid//ny;y=rowid%ny;zp=z*plane;row=zp+y*nx
        prevz=((z-1)%nz)*plane;nextz=((z+1)%nz)*plane
        prevy=zp+((y-1)%ny)*nx;nexty=zp+((y+1)%ny)*nx
        for a in range(nx):
            i=row+a;l=row+(a-1 if a else nx-1);r=row+(a+1 if a+1<nx else 0)
            v=x[i]+x[i];v=v+x[i];v=v+x[l];v=v+x[r];v=v+x[prevy+a];v=v+x[nexty+a]
            if nz>1:v=v+x[prevz+y*nx+a];v=v+x[nextz+y*nx+a]
            out[i]=v

@njit(fastmath=False)
def write(ids,vals,x,bits,vbits,changed):
    n=0
    for j in range(ids.size):
        i=ids[j]
        if bits[i]!=vbits[j]:
            x[i]=vals[j];changed[n]=i;n+=1
    return n

@njit(inline='always')
def add(i,marks,affected,n):
    if not marks[i]:marks[i]=1;affected[n]=i;return n+1
    return n

@njit(fastmath=False)
def closure(ids,n,shape,marks,affected):
    nz,ny,nx=shape;plane=nx*ny; k=0
    for j in range(n):
        i=ids[j];a=i%nx;b=(i//nx)%ny;c=i//plane
        k=add(i,marks,affected,k)
        k=add(i-1 if a else i+nx-1,marks,affected,k)
        k=add(i+1 if a+1<nx else i-nx+1,marks,affected,k)
        k=add(i-nx if b else i+(ny-1)*nx,marks,affected,k)
        k=add(i+nx if b+1<ny else i-(ny-1)*nx,marks,affected,k)
        if nz>1:
            k=add(i-plane if c else i+(nz-1)*plane,marks,affected,k)
            k=add(i+plane if c+1<nz else i-(nz-1)*plane,marks,affected,k)
    for j in range(k):marks[affected[j]]=0
    return k

@njit(fastmath=False)
def sparse(x,out,shape,affected,n):
    for j in range(n):
        i=affected[j];out[i]=point(x,i,shape)

class GridEngine:
    def __init__(self,x,route='auto',threshold=.015):
        x=np.asarray(x)
        if x.ndim not in (2,3) or not x.size or x.dtype not in (np.dtype('uint32'),np.dtype('float32')):raise ValueError('invalid grid')
        if x.dtype==np.float32 and (not np.isfinite(x).all() or np.any(np.abs(x)>1e30)):raise ValueError('invalid float domain')
        if route not in ('auto','dense','grid','parallel','parallel_grid','sparse') or not 0<=threshold<=1:raise ValueError('invalid route')
        self.original_shape=x.shape;self.shape=(1,*x.shape) if x.ndim==2 else x.shape
        self.x=x.flatten();self.out=np.empty_like(self.x);self.route=route;self.threshold=threshold
        self.valid=np.zeros(x.size,np.uint8);self.mark=np.zeros(x.size,np.uint8);self.changed=np.empty(x.size,np.int64);self.affected=np.empty(x.size,np.int64)
        dense_grid(self.x,self.out,self.shape)
    def update(self,ids,vals):
        ids=np.asarray(ids);vals=np.asarray(vals)
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or vals.dtype!=self.x.dtype or vals.shape!=ids.shape:raise ValueError('invalid payload')
        ids=np.ascontiguousarray(ids,dtype=np.int64);vals=np.ascontiguousarray(vals)
        if vals.dtype==np.float32 and (not np.isfinite(vals).all() or np.any(np.abs(vals)>1e30)):raise ValueError('invalid float domain')
        if not validate_ids(ids,self.valid):raise ValueError('invalid ids')
        if not ids.size:return 'skip'
        n=write(ids,vals,self.x,self.x.view(np.uint32),vals.view(np.uint32),self.changed)
        if not n:return 'skip'
        route=self.route
        if route=='auto':route='sparse' if n<=self.x.size*self.threshold else 'grid'
        if route=='sparse':
            k=closure(self.changed,n,self.shape,self.mark,self.affected)
            sparse(self.x,self.out,self.shape,self.affected,k)
        else:{'grid':dense_grid,'dense':dense,'parallel':dense_parallel,'parallel_grid':dense_grid_parallel}[route](self.x,self.out,self.shape)
        return route
    def snapshot(self):return self.out.reshape(self.original_shape).copy()

@njit(fastmath=False)
def graph_point(x,ptr,edges,i):
    v=x[i]+x[i]
    for j in range(ptr[i],ptr[i+1]):v=v+x[edges[j]]
    return v
@njit(fastmath=False)
def graph_dense(x,out,ptr,edges):
    for i in range(x.size):out[i]=graph_point(x,ptr,edges,i)
@njit(fastmath=False)
def graph_closure(changed,n,ptr,edges,mark,affected):
    k=0
    for j in range(n):
        i=changed[j];k=add(i,mark,affected,k)
        for e in range(ptr[i],ptr[i+1]):k=add(edges[e],mark,affected,k)
    for j in range(k):mark[affected[j]]=0
    return k
@njit(fastmath=False)
def graph_sparse(x,out,ptr,edges,affected,n):
    for j in range(n):
        i=affected[j];out[i]=graph_point(x,ptr,edges,i)
class GraphEngine:
    """Arbitrary directed dependency lists, one ordered stencil step (not recursive DAG)."""
    def __init__(self,x,ptr,edges,route='auto',threshold=.02):
        x=np.asarray(x);ptr=np.asarray(ptr);edges=np.asarray(edges)
        if x.ndim!=1 or not x.size or x.dtype!=np.uint32 or ptr.dtype.kind not in 'iu' or edges.dtype.kind not in 'iu' or ptr.shape!=(x.size+1,) or edges.ndim!=1:raise ValueError('invalid graph')
        ptr=ptr.astype(np.int64);edges=edges.astype(np.int64)
        if ptr[0]!=0 or ptr[-1]!=edges.size or np.any(ptr[1:]<ptr[:-1]) or np.any(edges<0) or np.any(edges>=x.size):raise ValueError('invalid CSR')
        if route not in ('auto','dense','sparse') or not 0<=threshold<=1:raise ValueError('invalid route')
        rows=np.repeat(np.arange(x.size,dtype=np.int64),np.diff(ptr));order=np.argsort(edges,kind='stable')
        self.rptr=np.r_[0,np.cumsum(np.bincount(edges,minlength=x.size))];self.redges=rows[order]
        self.ptr=ptr;self.edges=edges;self.x=x.copy();self.out=np.empty_like(x);self.route=route;self.threshold=threshold
        self.valid=np.zeros(x.size,np.uint8);self.mark=np.zeros(x.size,np.uint8);self.changed=np.empty(x.size,np.int64);self.affected=np.empty(x.size,np.int64)
        graph_dense(self.x,self.out,ptr,edges)
    def update(self,ids,vals):
        ids=np.asarray(ids);vals=np.asarray(vals)
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or vals.dtype!=np.uint32 or vals.shape!=ids.shape:raise ValueError('invalid payload')
        ids=np.ascontiguousarray(ids,dtype=np.int64);vals=np.ascontiguousarray(vals)
        if not validate_ids(ids,self.valid):raise ValueError('invalid ids')
        n=write(ids,vals,self.x,self.x,vals,self.changed)
        if not n:return 'skip'
        route=self.route
        if route=='auto':route='sparse' if n<=self.x.size*self.threshold else 'dense'
        if route=='sparse':
            k=graph_closure(self.changed,n,self.rptr,self.redges,self.mark,self.affected)
            graph_sparse(self.x,self.out,self.ptr,self.edges,self.affected,k)
        else:graph_dense(self.x,self.out,self.ptr,self.edges)
        return route
    def snapshot(self):return self.out.copy()

@njit(fastmath=False)
def graph_delta(ids,vals,x,out,rptr,redges):
    n=0
    for j in range(ids.size):
        i=ids[j];v=vals[j];old=x[i]
        if v==old:continue
        d=np.uint32(v-old);x[i]=v;n+=1
        out[i]=np.uint32(out[i]+d+d)
        for e in range(rptr[i],rptr[i+1]):
            k=redges[e];out[k]=np.uint32(out[k]+d)
    return n
class DeltaGraphEngine(GraphEngine):
    """Exact delta propagation only for this linear modular UINT32 operator."""
    def update(self,ids,vals):
        if self.route=='dense':return super().update(ids,vals)
        ids=np.asarray(ids);vals=np.asarray(vals)
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or vals.dtype!=np.uint32 or vals.shape!=ids.shape:raise ValueError('invalid payload')
        ids=np.ascontiguousarray(ids,dtype=np.int64);vals=np.ascontiguousarray(vals)
        if not validate_ids(ids,self.valid):raise ValueError('invalid ids')
        if self.route=='auto' and ids.size>self.x.size*self.threshold:
            n=write(ids,vals,self.x,self.x,vals,self.changed)
            if n:graph_dense(self.x,self.out,self.ptr,self.edges)
            return 'dense' if n else 'skip'
        n=graph_delta(ids,vals,self.x,self.out,self.rptr,self.redges)
        return 'delta' if n else 'skip'

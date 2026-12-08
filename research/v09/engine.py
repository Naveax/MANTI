"""Exact modular uint32 execution; sequential single-writer API."""
import numpy as np
from numba import njit
from v8_engine import scalar, dense, stencil, U

@njit(fastmath=False)
def validate_ids(ids, marks):
    count=0
    valid=True
    for i in ids:
        if i<0 or i>=marks.size or marks[i]:
            valid=False
            break
        marks[i]=1
        count+=1
    for j in range(count): marks[ids[j]]=0
    return valid

@njit(fastmath=False)
def commit(ids,x,y,k,out,vx,vy,vk,hx,hy,hk,sparse):
    changed=0
    for j in range(ids.size):
        i=ids[j]
        a=vx[j] if hx else x[i]
        b=vy[j] if hy else y[i]
        c=vk[j] if hk else k[i]
        if a!=x[i] or b!=y[i] or c!=k[i]:
            x[i]=a;y[i]=b;k[i]=c
            changed+=1
            if sparse:out[i]=scalar(a,b,c)
    if not sparse and changed:dense(x,y,k,out)
    return changed

@njit(fastmath=False)
def commit_stencil(ids,x,v,out,sparse):
    n=x.size;changed=0
    # Apply every input before evaluating any dependent output.
    for j in range(ids.size):
        i=ids[j]
        if x[i]!=v[j]:x[i]=v[j];changed+=1
    if not changed:return changed
    if not sparse:stencil(x,out);return changed
    # Duplicate work on neighboring positions is harmless. No sort/allocation.
    for i in ids:
        for d in range(-1,2):
            p=(i+d+n)%n
            out[p]=U(x[(p-1+n)%n]+U(3)*x[p]+x[(p+1)%n])
    return changed

@njit(fastmath=False)
def commit_stencil_fast(ids,x,v,out,sparse):
    n=x.size;changed=0
    for j in range(ids.size):
        i=ids[j]
        if x[i]!=v[j]:x[i]=v[j];changed+=1
    if not changed:return changed
    if not sparse:
        if n==1:out[0]=U(U(5)*x[0]);return changed
        out[0]=U(x[n-1]+U(3)*x[0]+x[1]);out[n-1]=U(x[n-2]+U(3)*x[n-1]+x[0])
        for p in range(1,n-1):out[p]=U(x[p-1]+U(3)*x[p]+x[p+1])
        return changed
    for i in ids:
        for d in range(-1,2):
            p=i+d
            if p<0:p+=n
            elif p>=n:p-=n
            l=p-1 if p>0 else n-1
            r=p+1 if p<n-1 else 0
            out[p]=U(x[l]+U(3)*x[p]+x[r])
    return changed

class Validated:
    def _ids(self,ids):
        ids=np.asarray(ids)
        if ids.ndim!=1 or ids.dtype.kind not in 'iu':raise ValueError('invalid ids')
        # Unsigned values outside signed int64 range become negative; rejected below.
        ids=np.ascontiguousarray(ids,dtype=np.int64)
        if not validate_ids(ids,self._marks):raise ValueError('invalid ids')
        return ids
    def snapshot(self):return self._out.copy()

def payload(v,ids,dtype):
    if v is None:return np.empty(0,dtype=dtype)
    v=np.asarray(v)
    if v.dtype!=dtype or v.shape!=ids.shape:raise ValueError('invalid values')
    return np.ascontiguousarray(v)

class ExactEngineV9(Validated):
    def __init__(self,x,y,k,threshold=.01):
        x,y,k=map(np.asarray,(x,y,k))
        if x.ndim!=1 or x.shape!=y.shape or x.shape!=k.shape or x.dtype!=U or y.dtype!=U or k.dtype!=np.uint8 or np.any(k>3):raise ValueError('invalid inputs')
        if not 0<=threshold<=1:raise ValueError('invalid threshold')
        self._x=x.copy();self._y=y.copy();self._k=k.copy();self._out=np.empty_like(x);self._marks=np.zeros(x.size,np.uint8);self.threshold=threshold
        dense(self._x,self._y,self._k,self._out)
    def update(self,ids,x=None,y=None,k=None):
        ids=self._ids(ids)
        a,b,c=payload(x,ids,U),payload(y,ids,U),payload(k,ids,np.uint8)
        if np.any(c>3):raise ValueError('invalid values')
        if not ids.size or (x is None and y is None and k is None):return 'skip'
        sparse=ids.size<=self._x.size*self.threshold
        changed=commit(ids,self._x,self._y,self._k,self._out,a,b,c,x is not None,y is not None,k is not None,sparse)
        return 'skip' if not changed else ('sparse' if sparse else 'dense')

class StencilEngine(Validated):
    def __init__(self,x,threshold=.01,fast=True):
        x=np.asarray(x)
        if x.ndim!=1 or x.dtype!=U or not x.size or not 0<=threshold<=1:raise ValueError('invalid inputs')
        self._x=x.copy();self._out=np.empty_like(x);self._marks=np.zeros(x.size,np.uint8);self.threshold=threshold;self.fast=fast;stencil(self._x,self._out)
    def update(self,ids,x):
        ids=self._ids(ids);v=payload(x,ids,U)
        if x is None:raise ValueError('missing payload')
        sparse=ids.size<=self._x.size*self.threshold
        f=commit_stencil_fast if self.fast else commit_stencil
        changed=f(ids,self._x,v,self._out,sparse)
        return 'skip' if not changed else ('sparse' if sparse else 'dense')

@njit(fastmath=False)
def commit_range(start,m,x,y,k,out,vx,vy,vk,hx,hy,hk):
    changed=0
    for j in range(m):
        i=start+j
        a=vx[j] if hx else x[i]
        b=vy[j] if hy else y[i]
        c=vk[j] if hk else k[i]
        if a!=x[i] or b!=y[i] or c!=k[i]:
            x[i]=a;y[i]=b;k[i]=c;out[i]=scalar(a,b,c);changed+=1
    return changed

class RangeEngine(ExactEngineV9):
    def update_range(self,start,count,x=None,y=None,k=None):
        if any(not isinstance(v,(int,np.integer)) or isinstance(v,(bool,np.bool_)) for v in (start,count)):
            raise ValueError('invalid range')
        start,count=int(start),int(count)
        if start<0 or count<0 or start+count>self._x.size:raise ValueError('invalid range')
        def val(v,dt):
            if v is None:return np.empty(0,dtype=dt)
            v=np.asarray(v)
            if v.dtype!=dt or v.shape!=(count,):raise ValueError('invalid payload')
            return np.ascontiguousarray(v)
        a,b,c=val(x,U),val(y,U),val(k,np.uint8)
        if np.any(c>3):raise ValueError('invalid operation')
        if not count or (x is None and y is None and k is None):return 'skip'
        changed=commit_range(start,count,self._x,self._y,self._k,self._out,a,b,c,x is not None,y is not None,k is not None)
        return 'range' if changed else 'skip'

@njit(fastmath=False)
def validate_bitset(ids,bits,n):
    count=0;valid=True
    for i in ids:
        if i<0 or i>=n:valid=False;break
        byte=i>>3;mask=np.uint8(1<<(i&7))
        if bits[byte]&mask:valid=False;break
        bits[byte]|=mask;count+=1
    for j in range(count):
        i=ids[j];bits[i>>3]&=np.uint8(255^(1<<(i&7)))
    return valid

class DenseRangeEngine(RangeEngine):
    """Range route: small writes fused; large writes bulk-copy then dense SIMD."""
    def update_range(self,start,count,x=None,y=None,k=None):
        if any(not isinstance(v,(int,np.integer)) or isinstance(v,(bool,np.bool_)) for v in (start,count)):raise ValueError('invalid range')
        start,count=int(start),int(count)
        if start<0 or count<0 or start+count>self._x.size:raise ValueError('invalid range')
        if count<=self._x.size*self.threshold:return super().update_range(start,count,x,y,k)
        fields=[]
        for v,arr in ((x,self._x),(y,self._y),(k,self._k)):
            if v is None:continue
            v=np.asarray(v)
            if v.dtype!=arr.dtype or v.shape!=(count,) or (arr is self._k and np.any(v>3)):raise ValueError('invalid payload')
            fields.append((v,arr))
        if not fields:return 'skip'
        for v,arr in fields:arr[start:start+count]=v
        dense(self._x,self._y,self._k,self._out)
        return 'dense_range'

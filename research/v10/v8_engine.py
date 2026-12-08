import numpy as np
from numba import njit
U=np.uint32
@njit(fastmath=False)
def scalar(x,y,k):
    if k==0:return U((x*U(3)+y)*U(36))
    if k==1:return U(((x*U(7)+U(5))*x+U(3))*x+y)
    if k==2:return U((x^y)*U(2654435761))
    return U((x>>U(5))+(y<<U(3)))
@njit(fastmath=False)
def dense(x,y,k,out):
    for i in range(x.size):out[i]=scalar(x[i],y[i],k[i])
@njit(fastmath=False)
def sparse(x,y,k,out,ids):
    for j in range(ids.size):
        i=ids[j];out[i]=scalar(x[i],y[i],k[i])
@njit(fastmath=False)
def grouped(x,y,out,order,offsets):
    for t in range(4):
        for j in range(offsets[t],offsets[t+1]):
            i=order[j];out[i]=scalar(x[i],y[i],t)
@njit(fastmath=False)
def scan(x,y,k,ox,oy,ok,out):
    for i in range(x.size):
        if x[i]!=ox[i] or y[i]!=oy[i] or k[i]!=ok[i]:out[i]=scalar(x[i],y[i],k[i])
@njit(fastmath=False)
def stencil(x,out):
    n=x.size
    for i in range(n):out[i]=U(x[(i-1)%n]+U(3)*x[i]+x[(i+1)%n])
@njit(fastmath=False)
def stencil_sparse(x,out,ids):
    n=x.size
    for j in range(ids.size):
        i=ids[j];out[i]=U(x[(i-1)%n]+U(3)*x[i]+x[(i+1)%n])
def closure(ids,n):return np.unique(np.concatenate(((ids-1)%n,ids,(ids+1)%n)))
def grouping(k):return np.argsort(k,kind='stable').astype(np.int64),np.r_[0,np.cumsum(np.bincount(k,minlength=4))].astype(np.int64)
def oracle(x,y,k):
    o=np.empty_like(x)
    for t,f in enumerate((lambda a,b:(a*U(3)+b)*U(36),lambda a,b:U(7)*a*a*a+U(5)*a*a+U(3)*a+b,lambda a,b:(a^b)*U(2654435761),lambda a,b:(a>>U(5))+(b<<U(3)))):
        m=k==t;o[m]=f(x[m],y[m])
    return o
class ExactEngine:
    def __init__(self,x,y,k,threshold=.01):
        x,y,k=map(np.asarray,(x,y,k))
        if x.ndim!=1 or x.shape!=y.shape or x.shape!=k.shape or x.dtype!=U or y.dtype!=U or k.dtype!=np.uint8 or np.any(k>3):raise ValueError('invalid inputs')
        if not 0<=threshold<=1:raise ValueError('invalid threshold')
        self._x=x.copy();self._y=y.copy();self._k=k.copy();self._out=np.empty_like(x);self.threshold=threshold;dense(self._x,self._y,self._k,self._out)
    def update(self,ids,x=None,y=None,k=None):
        ids=np.asarray(ids)
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids>=self._x.size) or np.any(ids<0) or np.unique(ids).size!=ids.size:raise ValueError('invalid ids')
        ids=ids.astype(np.int64,copy=False);fields=[]
        for new,arr in ((x,self._x),(y,self._y),(k,self._k)):
            if new is None:continue
            new=np.asarray(new)
            if new.dtype!=arr.dtype or new.shape!=ids.shape or (arr is self._k and np.any(new>3)):raise ValueError('invalid values')
            fields.append((arr,new.copy()))
        if not ids.size or not fields:return 'skip'
        for arr,new in fields:arr[ids]=new
        if ids.size<=self._x.size*self.threshold:sparse(self._x,self._y,self._k,self._out,ids);return 'sparse'
        dense(self._x,self._y,self._k,self._out);return 'dense'
    def snapshot(self):return self._out.copy()

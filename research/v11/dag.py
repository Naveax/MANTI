"""Exact topologically ordered scalar DAG, single writer; independent CPU prototype."""
import numpy as np
from numba import njit
import heapq
from engine import valid,DTYPES
@njit(inline='always',fastmath=False)
def eval_node(v,ops,a,b,i):
    op=ops[i]
    if op==1:v[i]=v[a[i]]+v[b[i]]
    elif op==2:v[i]=v[a[i]]-v[b[i]]
    elif op==3:v[i]=v[a[i]]*v[b[i]]
    else:v[i]=-v[a[i]]
@njit(fastmath=False)
def dense(v,ops,a,b,ninputs):
    for i in range(ninputs,v.size):eval_node(v,ops,a,b,i)
@njit(inline='always')
def enqueue(i,ptr,edges,mark,heap):
    for j in range(ptr[i],ptr[i+1]):
        k=edges[j]
        if not mark[k]:mark[k]=1;heapq.heappush(heap,k)
@njit(fastmath=False)
def sparse(v,bits,ops,a,b,ptr,edges,mark,ids,values,vbits):
    heap=[np.int64(0)];heap.pop();evaluated=0;changed=0
    for j in range(ids.size):
        i=ids[j]
        if bits[i]!=vbits[j]:v[i]=values[j];changed+=1;enqueue(i,ptr,edges,mark,heap)
    while len(heap):
        i=heapq.heappop(heap);mark[i]=0;old=bits[i];eval_node(v,ops,a,b,i);evaluated+=1
        if bits[i]!=old:enqueue(i,ptr,edges,mark,heap)
    return changed,evaluated
class DAG:
    def __init__(self,x,ops,a,b):
        x=np.asarray(x);ops=np.asarray(ops);a=np.asarray(a);b=np.asarray(b)
        if x.ndim!=1 or not x.size or x.dtype.name not in DTYPES or ops.ndim!=1 or ops.size<x.size or ops.dtype.kind not in 'iu' or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or a.shape!=ops.shape or b.shape!=ops.shape:raise ValueError('invalid DAG')
        self.n=x.size;n=ops.size
        if np.any(ops[:self.n]!=0) or np.any((ops[self.n:]<1)|(ops[self.n:]>4)):raise ValueError('invalid op')
        ids=np.arange(self.n,n,dtype=np.int64);aa=a[self.n:];bb=b[self.n:];binary=ops[self.n:]!=4
        if np.any(aa<0) or np.any(aa>=ids) or np.any(bb[binary]<0) or np.any(bb[binary]>=ids[binary]):raise ValueError('not a topological DAG')
        self.ops=ops.astype(np.uint8);self.a=a.astype(np.int64);self.b=b.astype(np.int64)
        parents=np.r_[self.a[self.n:],self.b[self.n:][binary]];children=np.r_[ids,ids[binary]]
        order=np.argsort(parents,kind='stable');self.ptr=np.r_[0,np.cumsum(np.bincount(parents,minlength=n))].astype(np.int64);self.edges=children[order]
        self.v=np.empty(n,x.dtype);self.v[:self.n]=x;self.bits=self.v.view('uint'+str(x.dtype.itemsize*8));self.mark=np.zeros(n,np.uint8);self.validation=np.zeros(self.n,np.uint8)
        dense(self.v,self.ops,self.a,self.b,self.n)
    def update(self,ids,vals,route='sparse'):
        ids=np.asarray(ids);vals=np.asarray(vals)
        if route not in ('dense','sparse','auto') or ids.ndim!=1 or ids.dtype.kind not in 'iu' or vals.dtype!=self.v.dtype or vals.shape!=ids.shape:raise ValueError('invalid update')
        ids=np.ascontiguousarray(ids,dtype=np.int64);vals=np.ascontiguousarray(vals)
        if not valid(ids,self.validation):raise ValueError('invalid ids')
        if route=='auto':
            if ids.size>self.n*.05:
                self.v[ids]=vals;dense(self.v,self.ops,self.a,self.b,self.n);return ids.size,self.v.size-self.n
            return bounded(self.v,self.bits,self.ops,self.a,self.b,self.ptr,self.edges,self.mark,ids,vals,vals.view(self.bits.dtype),self.n,max(16,(self.v.size-self.n)//40))
        if route=='sparse':return sparse(self.v,self.bits,self.ops,self.a,self.b,self.ptr,self.edges,self.mark,ids,vals,vals.view(self.bits.dtype))
        self.v[ids]=vals;dense(self.v,self.ops,self.a,self.b,self.n);return ids.size,self.v.size-self.n

def reference(x,ops,a,b):
    v=np.empty(ops.size,x.dtype);v[:x.size]=x
    with np.errstate(all='ignore'):
        for i in range(x.size,len(ops)):
            op=ops[i];v[i]=np.negative(v[a[i]],dtype=x.dtype) if op==4 else (np.add,np.subtract,np.multiply)[op-1](v[a[i]],v[b[i]],dtype=x.dtype)
    return v

@njit(fastmath=False)
def bounded(v,bits,ops,a,b,ptr,edges,mark,ids,vals,vbits,ninputs,budget):
    # Commit all input changes first, then schedule. Work budget counts node visits
    # and potential reverse-edge visits; abort before scanning a huge fanout.
    heap=[np.int64(0)];heap.pop();changed=0;work=0;ev=0
    changed_ids=np.empty(ids.size,np.int64)
    for j in range(ids.size):
        i=ids[j]
        if bits[i]!=vbits[j]:v[i]=vals[j];changed_ids[changed]=i;changed+=1
    abort=False
    for j in range(changed):
        i=changed_ids[j];work+=ptr[i+1]-ptr[i]
        if work>budget:abort=True;break
        enqueue(i,ptr,edges,mark,heap)
    while len(heap) and not abort:
        i=heapq.heappop(heap);mark[i]=0;old=bits[i];eval_node(v,ops,a,b,i);ev+=1;work+=1
        if bits[i]!=old:
            work+=ptr[i+1]-ptr[i]
            if work>budget:abort=True;break
            enqueue(i,ptr,edges,mark,heap)
        if work>budget:abort=True
    if abort:
        for i in heap:mark[i]=0
        dense(v,ops,a,b,ninputs);ev+=v.size-ninputs
    return changed,ev

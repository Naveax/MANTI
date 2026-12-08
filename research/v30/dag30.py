"""Ordered affine DAG, single writer. Sparse patches are explicit, not inferred."""
import ctypes as C
from pathlib import Path
from collections import deque
import numpy as np
L=C.CDLL(str(Path(__file__).with_name('libdag30.so')));P=C.c_void_p;Z=C.c_size_t;I=C.c_int
L.dag_create.argtypes=[I,Z,P,P,P,P];L.dag_create.restype=P
L.dag_close.argtypes=[I,P];L.dag_close.restype=None
L.dag_update.argtypes=[I,P,Z,P,P,I,C.POINTER(Z)];L.dag_update.restype=I
L.dag_snapshot.argtypes=[I,P,P,I];L.dag_snapshot.restype=None
L.dag_edit.argtypes=[I,P,C.c_uint32,Z,P,C.POINTER(Z)];L.dag_edit.restype=I
L.dag_budget.argtypes=[I,P,Z,P,P,Z,C.POINTER(Z)];L.dag_budget.restype=I

def topology(parents):
 n=len(parents)
 if not 0<n<=1_000_000:raise ValueError('node count')
 children=[[] for _ in range(n)];off=[0];flat=[];deg=[]
 for i,ps in enumerate(parents):
  ps=tuple(ps)
  if len(ps)>n or any(not isinstance(p,(int,np.integer)) or isinstance(p,(bool,np.bool_)) or not 0<=p<n for p in ps) or len(set(ps))!=len(ps):raise ValueError('parent IDs')
  if len(flat)+len(ps)>10_000_000:raise ValueError('edge limit')
  for p in ps:children[p].append(i)
  flat.extend(ps);off.append(len(flat));deg.append(len(ps))
 q=deque(i for i,v in enumerate(deg) if v==0);order=[]
 while q:
  i=q.popleft();order.append(i)
  for c in children[i]:
   deg[c]-=1
   if not deg[c]:q.append(c)
 if len(order)!=n:raise ValueError('cycle')
 return tuple(np.array(x,dtype=np.uint32) for x in (off,flat,order))

class DAG:
 def __init__(self,parents,local,threshold=.08):
  self.p=None;self.threshold=float(threshold)
  if not 0<=self.threshold<=1:raise ValueError('threshold')
  self._install(parents,local)
 def _install(self,parents,local):
  parents=tuple(tuple(p) for p in parents);a=np.asarray(local);n=len(parents)
  if a.dtype not in (np.dtype('float32'),np.dtype('float64')) or a.shape!=(n,3,4):raise ValueError('local shape/dtype')
  if self.p and a.dtype!=self.dtype:raise ValueError('dtype change')
  o,p,r=topology(parents);a=np.ascontiguousarray(a);d=a.itemsize
  candidate=L.dag_create(d,n,*[x.ctypes.data for x in (o,p,r,a)])
  if not candidate:raise ValueError('invalid local/world or allocation failure')
  old=self.p;self.p=candidate;self.n=n;self.dtype=a.dtype;self.parents=list(parents);self.edge_count=len(p)
  if old:L.dag_close(d,old)
 def update(self,ids,values,mode='auto',budget=None):
  if not self.p:raise RuntimeError('closed')
  ids=np.asarray(ids);v=np.asarray(values)
  if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)>self.n or np.any(ids<0) or np.any(ids>=self.n):raise ValueError('IDs')
  if len(ids)>1 and len(np.unique(ids))!=len(ids):raise ValueError('duplicate IDs')
  if v.shape!=(len(ids),3,4) or v.dtype!=self.dtype:raise ValueError('patch values')
  if mode=='auto':mode='sparse' if len(ids)<=self.threshold*self.n else 'scan'
  if budget is None:budget=max(1,self.n//8)
  if not isinstance(budget,int) or not 1<=budget<=self.n:raise ValueError('budget')
  if mode not in ('sparse','scan','full','budget'):raise ValueError('mode')
  ids=np.ascontiguousarray(ids,dtype=np.uint32);v=np.ascontiguousarray(v);s=(Z*3)()
  if mode=='budget':ok=L.dag_budget(self.dtype.itemsize,self.p,len(ids),ids.ctypes.data,v.ctypes.data,budget,s)
  else:ok=L.dag_update(self.dtype.itemsize,self.p,len(ids),ids.ctypes.data,v.ctypes.data,('sparse','scan','full').index(mode),s)
  if not ok:raise ValueError('invalid local/world or allocation failure')
  return dict(evaluated=s[0],changed=s[1],visited=s[2],mode=mode)
 def edit_parents(self,node,parents):
  if not self.p:raise RuntimeError('closed')
  def valid_id(x):return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) and 0<=x<self.n
  ps=tuple(parents)
  if not valid_id(node) or len(ps)>self.n or any(not valid_id(x) for x in ps) or len(set(ps))!=len(ps) or node in ps:raise ValueError('parent IDs')
  # Match the V29 edge bound even on incremental edits.
  edge_delta=len(ps)-len(self.parents[node])
  if self.edge_count+edge_delta>10_000_000:raise ValueError('edge limit')
  a=np.array(ps,dtype=np.uint32);s=(Z*3)();r=L.dag_edit(self.dtype.itemsize,self.p,node,len(a),a.ctypes.data,s)
  if r==2:
   p=self.parents.copy();p[node]=ps;self.replace_topology(p);return dict(mode='rebuild',evaluated=self.n,changed=None,visited=self.n)
  if r!=1:raise ValueError('invalid topology/world or allocation failure')
  self.parents[node]=ps;self.edge_count+=edge_delta
  return dict(mode='incremental',evaluated=s[0],changed=s[1],visited=s[2])
 def snapshot(self,local=False):
  if not self.p:raise RuntimeError('closed')
  a=np.empty((self.n,3,4),dtype=self.dtype);L.dag_snapshot(a.itemsize,self.p,a.ctypes.data,int(local));return a
 def replace_topology(self,parents,local=None):
  if not self.p:raise RuntimeError('closed')
  self._install(parents,self.snapshot(True) if local is None else local)
 def close(self):
  if self.p:L.dag_close(self.dtype.itemsize,self.p);self.p=None
 def __del__(self):self.close()

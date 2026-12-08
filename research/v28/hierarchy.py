import ctypes as C
from pathlib import Path
from collections import deque
import numpy as np
from engine28 import Engine
L=C.CDLL(str(Path(__file__).with_name('libhierarchy.so')));P=C.c_void_p;Z=C.c_size_t
L.hierarchy.argtypes=[C.c_int,Z,P,P,P,P,P,P,C.c_int,C.POINTER(Z)];L.hierarchy.restype=C.c_int

def topology(parent):
 p=np.asarray(parent)
 if p.ndim!=1 or p.dtype.kind not in 'iu' or not 0<len(p)<=1_000_000 or np.any(p < -1) or np.any(p>=len(p)):raise ValueError('parent')
 p=np.array(p,dtype=np.int32,copy=True);children=[[] for _ in p];q=deque()
 for i,v in enumerate(p):
  if v<0:q.append(i)
  else:children[v].append(i)
 order=[]
 while q:
  i=q.popleft();order.append(i);q.extend(children[i])
 if len(order)!=len(p):raise ValueError('cycle')
 return p,np.array(order,dtype=np.uint32)

class Hierarchy:
 def __init__(self,parent,dtype):
  self.p,self.order=topology(parent);self.dtype=np.dtype(dtype)
  if self.dtype not in (np.dtype('float32'),np.dtype('float64')):raise ValueError('dtype')
  self.local=np.zeros((len(self.p),3,4),dtype=self.dtype);self.world=self.local.copy();self.ready=False
 def prepare(self,m,force=False):
  m=np.asarray(m)
  if m.shape!=self.local.shape or m.dtype!=self.dtype or not np.all(np.isfinite(m)) or np.max(np.abs(m),initial=0)>1e10:raise ValueError('local')
  m=np.array(m,order='C',copy=True);out=np.empty_like(m);counts=(Z*2)()
  ok=L.hierarchy(m.itemsize,len(self.p),*[a.ctypes.data for a in (self.p,self.order,m,self.local,self.world,out)],int(force or not self.ready),counts)
  if not ok:raise ValueError('world out of range')
  return m,out,tuple(counts)
 def commit(self,m,out):self.local,self.world,self.ready=m,out,True
 def update(self,m,force=False):
  a,b,c=self.prepare(m,force);self.commit(a,b);return c

class HierarchicalEngine:
 def __init__(self,x,w,j,g,parent,block=256,grouped=False):
  self.h=Hierarchy(parent,np.asarray(x).dtype);self.engine=Engine(x,w,j,g,len(self.h.p),block,grouped)
 def update(self,local,threshold=.35,tile=256,mask=15,force=False):
  m,world,counts=self.h.prepare(local,force);geo=self.engine.update(world,threshold,tile,mask);self.h.commit(m,world);return counts,geo
 def result(self):return self.engine.result()
 def close(self):self.engine.close()

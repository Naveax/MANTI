"""CPU research prototype. Static mesh/weights; dynamic joint matrices. Single writer."""
import ctypes as C
import numpy as np
from pathlib import Path
L=C.CDLL(str(Path(__file__).with_name('libv23.so')))
P=C.c_void_p; Z=C.c_size_t; I=C.c_int
L.create_state.argtypes=[I,Z,Z,Z,P,P,P,P,P];L.create_state.restype=P
L.destroy_state.argtypes=[P];L.destroy_state.restype=None
L.update_state.argtypes=[P,P,I,C.c_double,C.POINTER(Z),C.POINTER(Z),C.POINTER(I)];L.update_state.restype=None
MODES={'dense':0,'group':1,'sparse':2,'adaptive':3,'scan':4,'adaptive_group':6,'adaptive_scan':7,'adaptive_scan_group':8,'group_fast':9,'sparse_fast':10,'scan_fast':11,'adaptive_fast_group':12,'adaptive_fast':13,'adaptive_scan_fast_group':14,'adaptive_scan_fast':15}

def checked(x,w,j,g,nj):
 x=np.asarray(x);w=np.asarray(w);j=np.asarray(j);g=np.asarray(g)
 if x.dtype not in (np.dtype('float32'),np.dtype('float64')) or x.ndim!=2 or x.shape[1]!=3 or not 0<len(x)<2**32:raise ValueError('positions')
 if w.dtype!=x.dtype or w.ndim!=2 or w.shape[1]!=4 or not 0<len(w)<2**32:raise ValueError('weights')
 if type(nj)!=int or not 0<nj<2**32:raise ValueError('joint count')
 if j.dtype.kind not in 'iu' or j.shape!=w.shape or np.any(j<0) or np.any(j>=nj):raise ValueError('joint ids')
 if g.dtype.kind not in 'iu' or g.shape!=(len(x),) or np.any(g<0) or np.any(g>=len(w)):raise ValueError('group ids')
 return tuple(np.array(a,dtype=d,order='C',copy=True) for a,d in [(x,x.dtype),(w,x.dtype),(j,np.uint32),(g,np.uint32)])

class Engine:
 def __init__(self,x,w,j,g,nj,threshold=.3):
  self._p=None;self._x,self._w,self._j,self._g=checked(x,w,j,g,nj);self.nj=nj;self._out=np.empty_like(self._x);self.set_threshold(threshold)
  self._p=L.create_state(self._x.dtype.itemsize*8,len(self._x),len(self._w),nj,*[a.ctypes.data for a in (self._x,self._out,self._w,self._j,self._g)])
  if not self._p:raise MemoryError('native state')
 def set_threshold(self,t):
  if not np.isfinite(t) or not 0<=t<=1.01:raise ValueError('threshold')
  self.threshold=float(t)
 def update(self,m,mode='adaptive'):
  if not self._p:raise RuntimeError('closed')
  m=np.asarray(m)
  if m.shape!=(self.nj,3,4) or m.dtype!=self._x.dtype or mode not in MODES:raise ValueError('matrix/mode')
  m=np.ascontiguousarray(m);a=Z();g=Z();u=I();L.update_state(self._p,m.ctypes.data,MODES[mode],self.threshold,C.byref(a),C.byref(g),C.byref(u));return a.value,g.value,u.value
 def result(self):
  # Return independent snapshot; not included in resident update benchmark.
  if not self._p:raise RuntimeError('closed')
  return self._out.copy()
 def close(self):
  if self._p:L.destroy_state(self._p);self._p=None
 def __del__(self):self.close()

def reference(x,w,j,g,m):
 out=None
 with np.errstate(all='ignore'):
  for k in range(4):
   a=m[j[g,k]];v=np.stack([((x[:,0]*a[:,d,0]+x[:,1]*a[:,d,1])+x[:,2]*a[:,d,2])+a[:,d,3] for d in range(3)],axis=1)*w[g,k,None]
   out=v if out is None else out+v
 return out

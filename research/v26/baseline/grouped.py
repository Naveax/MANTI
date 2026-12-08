import ctypes as C
import numpy as np
from pathlib import Path
from engine import checked
L=C.CDLL(str(Path(__file__).with_name('libv24.so')))
P=C.c_void_p;Z=C.c_size_t;I=C.c_int
L.create_grouped.argtypes=[I,Z,Z,Z,P,P,P,P,P];L.create_grouped.restype=P
L.destroy_state.argtypes=[P];L.destroy_state.restype=None
L.update_state.argtypes=[P,P,I,C.c_double,C.POINTER(Z),C.POINTER(Z),C.POINTER(I)];L.update_state.restype=None
class Grouped:
 def __init__(self,x,w,j,g,nj,threshold=.3):
  self._p=None;self.x,self.w,self.j,self.g=checked(x,w,j,g,nj);self.nj=nj;self.y=np.empty_like(self.x);self.ready=False
  if not np.isfinite(threshold) or not 0<=threshold<=1.01:raise ValueError('threshold')
  self.threshold=float(threshold);
  for a in (self.x,self.w,self.j,self.g):a.setflags(write=False)
  self._p=L.create_grouped(self.x.dtype.itemsize*8,len(self.x),len(self.w),nj,*[a.ctypes.data for a in (self.x,self.y,self.w,self.j,self.g)])
  if not self._p:raise MemoryError('native state')
 def update(self,m,mode='adaptive'):
  if not self._p:raise RuntimeError('closed')
  m=np.asarray(m)
  if m.shape!=(self.nj,3,4) or m.dtype!=self.x.dtype or mode not in ('full','adaptive','gather','adaptive_gather'):raise ValueError('matrix/mode')
  m=np.ascontiguousarray(m);a=Z();g=Z();u=I();L.update_state(self._p,m.ctypes.data,{'full':0,'adaptive':1,'gather':2,'adaptive_gather':3}[mode],self.threshold,C.byref(a),C.byref(g),C.byref(u));self.ready=True;return a.value,g.value,u.value
 def result(self):
  if not self._p or not self.ready:raise RuntimeError('no result')
  return self.y.copy()
 def close(self):
  if self._p:L.destroy_state(self._p);self._p=None
 def __del__(self):self.close()

"""Single writer, bounded finite FP32/64, fixed topology."""
import ctypes as C
from pathlib import Path
import numpy as np
from bitcodec import encode
if not np.core._multiarray_umath.__cpu_features__.get('AVX2',False):raise RuntimeError('AVX2 required')
L=C.CDLL(str(Path(__file__).with_name('libv28.so')));P=C.c_void_p;Z=C.c_size_t
L.inc_create.argtypes=[C.c_char_p,Z,C.c_char_p,Z,C.c_char_p,Z,C.c_int,Z,Z,Z,P,P,P,P];L.inc_create.restype=P
L.inc_close.argtypes=[P];L.inc_close.restype=None
L.inc_update.argtypes=[P,P,P,C.c_double,Z,C.c_uint,C.POINTER(Z),C.POINTER(Z)];L.inc_update.restype=C.c_int
L.inc_bytes.argtypes=[P];L.inc_bytes.restype=Z
L.reorder_xyz.argtypes=[C.c_int,Z,P,P,P];L.reorder_xyz.restype=None
def bounded(a):return bool(np.all(np.isfinite(a)) and np.max(np.abs(a),initial=0)<=1e10)
class Engine:
 def __init__(self,x,w,j,g,nj,block=256,grouped=False):
  self.p=None;self.grouped=grouped;x,w,j,g=map(np.asarray,(x,w,j,g))
  if x.dtype not in (np.dtype('float32'),np.dtype('float64')) or x.ndim!=2 or x.shape[1]!=3 or not 0<len(x)<=100_000_000:raise ValueError('x')
  if w.dtype!=x.dtype or w.ndim!=2 or w.shape[1]!=4 or not 0<len(w)<=1_000_000 or type(nj)!=int or not 0<nj<=1_000_000:raise ValueError('weights/joints')
  if j.shape!=w.shape or j.dtype.kind not in 'iu' or np.any(j<0) or np.any(j>=nj) or g.shape!=(len(x),) or g.dtype.kind not in 'iu' or np.any(g<0) or np.any(g>=len(w)):raise ValueError('indices')
  if not bounded(x) or not bounded(w):raise ValueError('finite bounded input required')
  if type(block)!=int or not 1<=block<=65535:raise ValueError('block')
  ids=np.argsort(g,kind='stable').astype(np.uint32);off=np.r_[0,np.cumsum(np.bincount(g.astype(np.int64),minlength=len(w)))].astype(np.uintp);w=np.ascontiguousarray(w);j=np.ascontiguousarray(j,dtype=np.uint32)
  blobs=[encode(x[ids,d],block) for d in range(3)];self.payload=sum(map(len,blobs));self.inverse=None
  if grouped:
   self.inverse=np.empty(len(ids),dtype=np.uint32);self.inverse[ids]=np.arange(len(ids),dtype=np.uint32);ids=np.arange(len(ids),dtype=np.uint32)
  self._y=np.empty_like(x,order='C');self.nj=nj;self.ready=False
  self.p=L.inc_create(*[v for b in blobs for v in (b,len(b))],x.itemsize,len(x),len(w),nj,*[v.ctypes.data for v in (w,j,ids,off)])
  if not self.p:raise ValueError('native create failed')
 def update(self,m,threshold=.35,tile=256,mask=0):
  if not self.p:raise RuntimeError('closed')
  if type(mask)!=int or not 0<=mask<=15:raise ValueError("mask")
  m=np.asarray(m)
  if m.dtype!=self._y.dtype or m.shape!=(self.nj,3,4) or not np.isfinite(threshold) or not 0<=threshold<=1.01 or type(tile)!=int or not 1<=tile<=2048:raise ValueError('update')
  m=np.ascontiguousarray(m);a=Z();c=Z();ok=L.inc_update(self.p,m.ctypes.data,self._y.ctypes.data,threshold,tile,mask,C.byref(a),C.byref(c))
  if not ok:raise ValueError("matrix values")
  self.ready=True;return a.value,c.value
 def result(self):
  if not self.p or not self.ready:raise RuntimeError('no result')
  if not self.grouped:return self._y.copy()
  out=np.empty_like(self._y);L.reorder_xyz(self._y.itemsize,len(out),self.inverse.ctypes.data,self._y.ctypes.data,out.ctypes.data);return out
 def grouped_result(self):
  if not self.p or not self.ready or not self.grouped:raise RuntimeError("group-order result unavailable")
  return self._y.copy()
 @property
 def memory(self):
  if not self.p:raise RuntimeError('closed')
  return L.inc_bytes(self.p)+self._y.nbytes+(self.inverse.nbytes if self.grouped else 0)
 def close(self):
  if self.p:L.inc_close(self.p);self.p=None
 def __del__(self):self.close()

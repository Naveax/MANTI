"""Compact static-topology DAG; single writer. Rebuild via a new instance for edits."""
import ctypes as C
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'v30'))
from dag30 import topology
L=C.CDLL(str(Path(__file__).with_name('libdag31.so')));P=C.c_void_p;Z=C.c_size_t;I=C.c_int;U=C.c_uint
for name,args,rest in [('create31',[I,Z,P,P,P,P,U],P),('close31',[I,P],None),('update31',[I,P,Z,P,P,I,I,Z],I),('snapshot31',[I,P,P,I],None),('bytes31',[I,P],Z),('codec31',[P,Z,U,P],I)]:
 f=getattr(L,name);f.argtypes=args;f.restype=rest
class DAG:
 def __init__(self,parents,local,bits=None):
  self.p=None;a=np.asarray(local);self.n=len(parents)
  if a.dtype not in (np.dtype('float32'),np.dtype('float64')) or a.shape!=(self.n,3,4):raise ValueError('local shape/dtype')
  o,p,r=topology(parents);self.minimum=int(p.max()).bit_length() if len(p) else 0
  if bits is None:bits=self.minimum
  if type(bits) is not int or not self.minimum<=bits<=32:raise ValueError('width')
  self.bits=bits;self.dtype=a.dtype;a=np.ascontiguousarray(a);self.p=L.create31(a.itemsize,self.n,o.ctypes.data,p.ctypes.data,r.ctypes.data,a.ctypes.data,bits)
  if not self.p:raise ValueError('invalid local/world or allocation')
  self.parent_bytes=L.bytes31(a.itemsize,self.p);self.edges=len(p)
 def update(self,ids,values,threads=1,dirty=True,cutoff=256):
  if not self.p:raise RuntimeError('closed')
  ids=np.asarray(ids);v=np.asarray(values)
  if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)>self.n or np.any(ids<0) or np.any(ids>=self.n):raise ValueError('IDs')
  if v.shape!=(len(ids),3,4) or v.dtype!=self.dtype:raise ValueError('values')
  if type(threads)is not int or not 1<=threads<=64 or type(dirty)is not bool or type(cutoff)is not int or cutoff<1:raise ValueError('policy')
  ids=np.ascontiguousarray(ids,dtype=np.uint32);v=np.ascontiguousarray(v)
  if not L.update31(v.itemsize,self.p,len(ids),ids.ctypes.data,v.ctypes.data,threads,dirty,cutoff):raise ValueError('invalid patch/world or allocation')
 def snapshot(self,local=False):
  if not self.p:raise RuntimeError('closed')
  a=np.empty((self.n,3,4),dtype=self.dtype);L.snapshot31(a.itemsize,self.p,a.ctypes.data,int(local));return a
 def close(self):
  if self.p:L.close31(self.dtype.itemsize,self.p);self.p=None
 def __del__(self):self.close()

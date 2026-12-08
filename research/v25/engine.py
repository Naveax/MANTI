"""Checked CPU prototype, UC24 streams + ordered affine evaluation.
AVX2, little endian, finite arithmetic domain for bitwise arithmetic acceptance.
No runtime GPU support; not thread-safe with concurrent close.
"""
import ctypes as C, struct, sys
from pathlib import Path
import numpy as np
if sys.byteorder!='little': raise RuntimeError('little endian required')
if not np.core._multiarray_umath.__cpu_features__.get('AVX2',False):raise RuntimeError('AVX2 required')
L=C.CDLL(str(Path(__file__).with_name('libv25.so')));P=C.c_void_p;Z=C.c_size_t
L.open_model.argtypes=[C.c_char_p,Z,C.c_char_p,Z,C.c_char_p,Z,Z];L.open_model.restype=P
for name,args in [('close_model',[P]),('decode_model',[P,P]),('run_fused_tile',[P,P,P,Z]),('run_plain',[C.c_int,Z,P,P,P])]:
 f=getattr(L,name);f.argtypes=args;f.restype=None
class Model:
 def __init__(self,blobs,limit=100_000_000):
  self.p=None
  if len(blobs)!=3 or not isinstance(limit,int) or not 0<=limit<=100_000_000 or any(not isinstance(b,bytes) or len(b)<17 for b in blobs):raise ValueError('streams')
  _,d,n,_=struct.unpack_from('<4sBQI',blobs[0]);self.dtype=np.dtype('float32' if d==4 else 'float64');self.shape=(3,n)
  self.p=L.open_model(*[v for b in blobs for v in (b,len(b))],limit)
  if not self.p:raise ValueError('invalid UC24')
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
 def close(self):
  if self.p:L.close_model(self.p);self.p=None
 def __del__(self):self.close()
 def _out(self,out):
  if not self.p:raise RuntimeError('closed')
  if not isinstance(out,np.ndarray) or out.shape!=self.shape or out.dtype!=self.dtype or not out.flags.c_contiguous or not out.flags.writeable:raise ValueError('output')
 def decode(self,out):self._out(out);L.decode_model(self.p,out.ctypes.data)
 def fused(self,out,m,tile=256):
  self._out(out)
  if not isinstance(m,np.ndarray) or m.shape!=(3,4) or m.dtype!=self.dtype or not m.flags.c_contiguous or np.may_share_memory(out,m) or not isinstance(tile,int) or not 1<=tile<=2048:raise ValueError('matrix/tile')
  L.run_fused_tile(self.p,out.ctypes.data,m.ctypes.data,tile)
def plain(x,y,m):
 if x.ndim!=2 or x.shape[0]!=3 or x.dtype not in (np.dtype('float32'),np.dtype('float64')) or y.shape!=x.shape or y.dtype!=x.dtype or m.shape!=(3,4) or m.dtype!=x.dtype or any(not a.flags.c_contiguous for a in (x,y,m)) or not y.flags.writeable or np.may_share_memory(x,y) or np.may_share_memory(m,y):raise ValueError('input')
 L.run_plain(x.itemsize,x.shape[1],x.ctypes.data,y.ctypes.data,m.ctypes.data)

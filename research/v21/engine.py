import ctypes as C
from pathlib import Path
import numpy as np
L=C.CDLL(str(Path(__file__).with_name('libgeom.so')))
L.geom_float.argtypes=[C.c_void_p]*3+[C.c_size_t,C.c_void_p,C.c_size_t,C.c_int,C.c_int];L.geom_float.restype=None
L.geom_grid.argtypes=[C.c_void_p]*2+[C.c_size_t,C.c_void_p,C.c_size_t,C.c_double]+[C.c_int]*4;L.geom_grid.restype=None

def reference(x,m):
 x=x.copy();m=m.astype(x.dtype)
 with np.errstate(all='ignore'):
  for a in m:
   x=np.stack([((x[:,0]*r[0]+x[:,1]*r[1])+x[:,2]*r[2])+r[3] for r in a],axis=1)
 return x

def compose(m):
 out=np.eye(4,dtype=object)
 for a in m:
  b=np.eye(4,dtype=object);b[:3]=a.astype(object);out=b@out
 return out[:3]

def bound(m,b):
 return [sum(abs(int(r[j]))*b[j] for j in range(3))+abs(int(r[3])) for r in m]

def certificate(x,m,e):
 if type(e) is not int or not -20<=e<=20:raise ValueError('lattice exponent')
 if not np.all(np.isfinite(x)) or np.any((x==0)&np.signbit(x)):raise ValueError('special values')
 p=np.finfo(x.dtype).nmant+1;lim=1<<p
 q=np.ldexp(x.astype(np.float64),-e)
 if not np.all(np.isfinite(q)) or np.any(np.abs(q)>lim) or np.any(q!=np.trunc(q)):raise ValueError('not on grid')
 q=q.astype(np.int64)
 if np.ldexp(q.astype(np.float64),e).astype(x.dtype).tobytes()!=x.tobytes():raise ValueError('round trip')
 # matrix coefficients and translation must be exact under the declared FP reference
 if np.any(np.abs(m.astype(object))>lim):raise ValueError('matrix coefficient precision')
 b0=list(map(int,np.max(np.abs(q),axis=0)));b=b0;peak=max(b)
 for a in m:
  b=bound(a,b);peak=max(peak,*b)
  if peak>lim:raise ValueError('rounding possible')
 # e within [-20,20] and x FP32/64: nonzero intermediates normal; zero sign canonicalized by final add of positive zero or cancellation.
 lo,hi=int(q.min()),int(q.max());bits=next(b for b in (8,16,32,64) if -(1<<(b-1))<=lo<=hi<(1<<(b-1)))
 return q.astype('int'+str(bits)),peak,b0

class Plan:
 def __init__(self,x,matrices,exponent,mode):
  x=np.asarray(x);m=np.asarray(matrices)
  if x.dtype not in (np.dtype('float32'),np.dtype('float64')) or x.ndim!=2 or x.shape[1]!=3 or not len(x):raise ValueError('Nx3 FP32/64 required')
  if m.dtype.kind!='i' or m.ndim!=3 or m.shape[1:]!=(3,4) or not len(m) or np.any(m>2**31-1) or np.any(m<-(2**31-1)):raise ValueError('signed integer matrices required')
  if type(exponent) is not int or not -20<=exponent<=20:raise ValueError('exponent')
  self.x=np.array(x,order='C',copy=True);self.out=np.empty_like(self.x);self.scratch=np.empty_like(self.x);self.fp=x.dtype.itemsize*8;self.mode=mode;self.e=exponent
  # translation is defined in lattice units, float linear factors are unscaled.
  self.m=np.array(m,dtype=x.dtype,order='C');self.m[:,:,3]=np.ldexp(self.m[:,:,3],exponent)
  self.q=None;self.acc=None;self.soa=0
  if mode in ('staged','fused'):return
  if mode not in ('grid','grid_soa','compose_int','compose_soa','compose_float'):raise ValueError('mode')
  q,peak,b0=certificate(self.x,m,exponent)
  im=np.array(m,dtype=np.int64,order='C')
  if mode.startswith('compose'):
   c=compose(m);cb=bound(c,b0);peak=max(*cb,max(abs(int(v)) for v in c.flat))
   if peak>2**63-1:raise ValueError('composition accumulator')
   im=np.array([c],dtype=np.int64,order='C')
   if mode=='compose_float':
    if peak>1<<(np.finfo(x.dtype).nmant+1):raise ValueError('composed float not exact')
    self.m=im.astype(x.dtype);self.m[:,:,3]=np.ldexp(self.m[:,:,3],exponent);return
  else:peak=max(peak,int(np.abs(im).max()))
  self.acc=32 if peak<=2**31-1 else 64;self.im=im;self.soa=int(mode.endswith('soa'));self.q=np.ascontiguousarray(q.T if self.soa else q)
  self.x=None;self.scratch=None
 def run(self):
  if self.q is None:L.geom_float(self.x.ctypes.data,self.out.ctypes.data,self.scratch.ctypes.data,len(self.out),self.m.ctypes.data,len(self.m),self.fp,int(self.mode=='fused'))
  else:L.geom_grid(self.q.ctypes.data,self.out.ctypes.data,len(self.out),self.im.ctypes.data,len(self.im),2.**self.e,self.q.dtype.itemsize*8,self.fp,self.acc,self.soa)
  return self.out

def expected(x,m,e):
 f=m.astype(x.dtype);f[:,:,3]=np.ldexp(f[:,:,3],e);return reference(x,f)

def candidates(x,m,e):
 for mode in ('staged','fused','grid','grid_soa','compose_int','compose_soa','compose_float'):
  try:yield mode,Plan(x,m,e,mode)
  except ValueError:
   if mode in ('staged','fused'):raise

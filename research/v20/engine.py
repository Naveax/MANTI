from pathlib import Path
import ctypes as C
import numpy as np
from scipy.sparse import csr_matrix
L=C.CDLL(str(Path(__file__).with_name('libv20.so')))
L.uacg_mat.argtypes=[C.c_void_p]*5+[C.c_size_t]*4+[C.c_int]*2
L.uacg_mat.restype=None

def prepare(a,b):
 a,b=np.asarray(a),np.asarray(b)
 if a.ndim!=2 or b.ndim!=2 or not all(a.shape) or not all(b.shape) or a.shape[1]!=b.shape[0]:raise ValueError('compatible nonempty matrices required')
 if any(x.dtype.kind not in 'ui' or int(x.min())<0 or int(x.max())>0xffffffff for x in (a,b)):raise ValueError('uint32 range required')
 a=np.array(a,dtype=np.uint32,order='C',copy=True);b=np.array(b,dtype=np.uint32,order='C',copy=True)
 # tighter bound: maximum sum of a row times maximum B. Python integer sum avoids overflow.
 rowmax=int(a.sum(axis=1,dtype=np.uint64).max()) if a.shape[1]*int(a.max())<=2**64-1 else max(sum(map(int,r)) for r in a)
 bound=rowmax*int(b.max())
 if bound>2**64-1:raise OverflowError('uint64 result not proven safe; use V19 wide fallback')
 return a,b,bound

class MatrixPlan:
 def __init__(self,a,b,mode='dense',tile=64,prepared=None):
  a,b,bound=prepare(a,b) if prepared is None else prepared
  if mode not in ('dense','csr','numpy','scipy','zero') or not isinstance(tile,int) or not 1<=tile<=4096:raise ValueError('invalid plan')
  if mode=='zero' and bound!=0:raise ValueError('nonzero input')
  self.mode=mode;self.tile=tile;self.m,self.k=a.shape;self.n=b.shape[1];self.narrow=int(bound<=0xffffffff)
  self.out=np.zeros((self.m,self.n),np.uint64);self.a=a;self.b=b;self.ix=self.rp=None
  if mode in ('csr','scipy'):
   s=csr_matrix(a);self.a=np.ascontiguousarray(s.data,np.uint32);self.ix=np.ascontiguousarray(s.indices,np.uint32);self.rp=np.ascontiguousarray(s.indptr,np.uint64)
   if mode=='scipy':self.s=s.astype(np.uint64);self.b=b.astype(np.uint64)
  if mode=='numpy':self.a=a.astype(np.uint64);self.b=b.astype(np.uint64)
 def compute(self):
  if self.mode=='zero':return self.out
  if self.mode=='numpy':return self.a@self.b
  if self.mode=='scipy':return self.s@self.b
  p=lambda a:None if a is None else a.ctypes.data
  L.uacg_mat(p(self.a),p(self.b),p(self.ix),p(self.rp),p(self.out),self.m,self.k,self.n,self.tile,int(self.mode=='csr'),self.narrow)
  return self.out

def grid_encode(x, exponent):
 # Exact dyadic lattice; reject unsupported values, including negative zero.
 x=np.asarray(x);dt=x.dtype
 if dt not in (np.dtype('float16'),np.dtype('float32'),np.dtype('float64')) or not isinstance(exponent,int) or not -20<=exponent<=20:raise ValueError('unsupported lattice')
 if not np.all(np.isfinite(x)) or np.any((x==0)&np.signbit(x)):raise ValueError('nonfinite or negative zero')
 p=np.finfo(dt).nmant+1
 scaled=np.ldexp(x.astype(np.float64),-exponent)
 if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled)>2**p) or np.any(scaled!=np.trunc(scaled)):raise ValueError('not exact lattice')
 q=scaled.astype(np.int64)
 rec=np.ldexp(q.astype(np.float64),exponent).astype(dt)
 if rec.tobytes()!=x.tobytes():raise ValueError('roundtrip mismatch')
 # Minimum signed integer container, not arbitrary packed representation.
 lo=int(q.min(initial=0));hi=int(q.max(initial=0))
 for bits in (8,16,32,64):
  if -(1<<(bits-1))<=lo and hi<(1<<(bits-1)):return q.astype('int'+str(bits))
 raise OverflowError()

def affine_reference(x,y,a,c):
 dt=x.dtype
 with np.errstate(all='ignore'):
  return np.multiply(np.add(np.multiply(x,dt.type(a)),y),dt.type(c))

def affine_exact(x,y,a,c,exponent):
 x,y=np.asarray(x),np.asarray(y)
 if x.dtype!=y.dtype or x.shape!=y.shape or x.dtype not in (np.dtype('float16'),np.dtype('float32'),np.dtype('float64')):raise ValueError('same float arrays required')
 if type(a) is not int or type(c) is not int or not 1<=a<=1024 or not 1<=c<=1024:raise ValueError('positive integer factors required')
 try:
  q,r=grid_encode(x,exponent),grid_encode(y,exponent)
  p=np.finfo(x.dtype).nmant+1
  ma=int(np.abs(q.astype(np.int64)).max(initial=0));mb=int(np.abs(r.astype(np.int64)).max(initial=0));bound=(ma*a+mb)*c
  # all intermediate values exact in target FP; restrict exponent to normal lattice quantum
  if bound>2**p or exponent<np.finfo(x.dtype).minexp or np.ldexp(float(bound),exponent)>np.finfo(x.dtype).max:raise ValueError('unsafe intermediate')
  out=np.ldexp(((q.astype(np.int64)*a+r.astype(np.int64))*c).astype(np.float64),exponent).astype(x.dtype)
  return out,'integer'
 except (ValueError,OverflowError):return affine_reference(x,y,a,c),'float'

L.grid_affine.argtypes=[C.c_void_p]*3+[C.c_size_t,C.c_int64,C.c_int64,C.c_double,C.c_int,C.c_int,C.c_int]
L.grid_affine.restype=None
L.native_affine.argtypes=[C.c_void_p]*3+[C.c_size_t,C.c_int64,C.c_int64,C.c_int]
L.native_affine.restype=None

class GridPlan:
 """Resident FP32/64 exact grid; unsupported inputs rejected before kernel launch."""
 def __init__(self,x,y,a,c,exponent):
  x,y=np.asarray(x),np.asarray(y)
  if x.dtype!=y.dtype or x.shape!=y.shape or x.dtype not in (np.dtype('float32'),np.dtype('float64')):raise ValueError('same FP32/64 arrays required')
  if type(a) is not int or type(c) is not int or not 1<=a<=1024 or not 1<=c<=1024:raise ValueError('positive integer factors required')
  q,r=grid_encode(x,exponent),grid_encode(y,exponent)
  p=np.finfo(x.dtype).nmant+1;ma=int(np.abs(q.astype(np.int64)).max(initial=0));mb=int(np.abs(r.astype(np.int64)).max(initial=0));bound=(ma*a+mb)*c
  if bound>2**p or exponent<np.finfo(x.dtype).minexp or np.ldexp(float(bound),exponent)>np.finfo(x.dtype).max:raise ValueError('unsafe intermediate')
  dt=np.promote_types(q.dtype,r.dtype);self.q=np.ascontiguousarray(q,dtype=dt);self.r=np.ascontiguousarray(r,dtype=dt);self.a=a;self.c=c;self.scale=float(np.ldexp(1.,exponent));self.out=np.empty_like(x,order='C');self.fp=x.dtype.itemsize*8;self.narrow=int(bound<=2**31-1)
 def compute(self):
  L.grid_affine(self.q.ctypes.data,self.r.ctypes.data,self.out.ctypes.data,self.out.size,self.a,self.c,self.scale,self.q.dtype.itemsize*8,self.fp,self.narrow);return self.out

def native_plan(x,y,a,c):
 x=np.ascontiguousarray(x);y=np.ascontiguousarray(y);out=np.empty_like(x)
 def run():
  L.native_affine(x.ctypes.data,y.ctypes.data,out.ctypes.data,out.size,a,c,x.dtype.itemsize*8);return out
 return run

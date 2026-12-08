import ctypes as C
from pathlib import Path
import numpy as np
L=C.CDLL(str(Path(__file__).with_name('libv22.so')))
P=C.c_void_p; Z=C.c_size_t; I=C.c_int
L.run_fp.argtypes=[P,P,P,Z,P,Z,I,I];L.run_int.argtypes=[P,P,Z,P,C.c_double,I,I,I];L.run_blend.argtypes=[P,P,Z,P,P,P,I,I]
for f in (L.run_fp,L.run_int,L.run_blend):f.restype=None

def step(x,a):return np.stack([((x[:,0]*r[0]+x[:,1]*r[1])+x[:,2]*r[2])+r[3] for r in a],axis=1)
def reference(x,m):
 with np.errstate(all='ignore'):
  for a in m:x=step(x,a)
 return x

def inputs(x):
 x=np.asarray(x)
 if x.dtype not in (np.dtype('float32'),np.dtype('float64')) or x.ndim!=2 or x.shape[1]!=3 or not len(x):raise ValueError('Nx3 FP32/64')
 return np.array(x,order='C',copy=True)
def mat(m):
 m=np.asarray(m)
 if m.dtype.kind!='i' or m.ndim!=3 or m.shape[1:]!=(3,4) or not len(m) or np.any(m>2**31-1) or np.any(m<-(2**31-1)):raise ValueError('signed integer matrices')
 return m.astype(object)
def exponent(e):
 if type(e)!=int or not -1022<=e<=1023:raise ValueError('exponent')
def fp_limits(dtype):
 f=np.finfo(dtype);return 1<<(f.nmant+1),int(f.minexp),int(f.maxexp)-1

def safe(b,e,dtype):
 lim,emin,emax=fp_limits(dtype)
 if b>lim or e<emin or (b and e+b.bit_length()-1>emax):raise ValueError('not provably exact')
def rowbounds(m,b):return [sum(abs(int(r[j]))*b[j] for j in range(3))+abs(int(r[3])) for r in m]
def quant(x,e):
 if not np.isfinite(x).all() or np.any((x==0)&np.signbit(x)):raise ValueError('special values')
 with np.errstate(all='ignore'):q=np.ldexp(x.astype(np.float64),-e)
 lim,*_=fp_limits(x.dtype)
 if not np.isfinite(q).all() or np.any(np.abs(q)>lim) or np.any(q!=np.trunc(q)):raise ValueError('off grid')
 q=q.astype(np.int64)
 if np.ldexp(q.astype(np.float64),e).astype(x.dtype).tobytes()!=x.tobytes():raise ValueError('roundtrip')
 b=list(map(int,np.max(np.abs(q),axis=0)));safe(max(b),e,x.dtype)
 return q,b

def compose(m):
 c=np.eye(4,dtype=object)
 for a in m:
  t=np.eye(4,dtype=object);t[:3]=a;c=t@c
 return c[:3]

def physical(m,e,shifts,dtype):
 out=[]
 for a,s in zip(m,shifts):
  e-=s
  with np.errstate(all='ignore'):
   f=np.asarray(a,dtype=dtype);f[:,:3]=np.ldexp(f[:,:3],-s);f[:,3]=np.ldexp(f[:,3],e)
  out.append(f)
 return np.ascontiguousarray(out),e

class Plan:
 def __init__(self,x,m,e,shifts,mode):
  self.x=inputs(x);m=mat(m);exponent(e);shifts=tuple(shifts)
  if len(shifts)!=len(m) or any(type(s)!=int or not 0<=s<=30 for s in shifts):raise ValueError('shifts')
  if not -1022<=e-sum(shifts)<=1023:raise ValueError('final exponent')
  self.m,self.end=physical(m,e,shifts,self.x.dtype);self.out=np.empty_like(self.x);self.tmp=np.empty_like(self.x);self.fp=self.x.dtype.itemsize*8;self.mode=mode
  if mode in ('staged','fused'):return
  if mode not in ('int','float'):raise ValueError('mode')
  q,b=quant(self.x,e);b0=b[:];lim,*_=fp_limits(self.x.dtype)
  for a,s in zip(m,shifts):
   for val in a[:,:3].flat:safe(abs(int(val)),-s,self.x.dtype)
   e-=s;b=rowbounds(a,b);safe(max(b),e,self.x.dtype)
   for val in a[:,3]:safe(abs(int(val)),e,self.x.dtype)
  c=compose(m);peak=max(*rowbounds(c,b0),max(abs(int(v)) for v in c.flat))
  if mode=='float':
   # Single transform has the total scale on the linear coefficients, final grid on translation.
   safe(max(rowbounds(c,b0)),self.end,self.x.dtype)
   for v in c[:,:3].flat:safe(abs(int(v)),-sum(shifts),self.x.dtype)
   for v in c[:,3]:safe(abs(int(v)),self.end,self.x.dtype)
   self.m,_=physical([c],self.end+sum(shifts),[sum(shifts)],self.x.dtype);return
  if peak>2**63-1:raise ValueError('integer overflow')
  self.acc=32 if peak<=2**31-1 else 64
  self.bits=next(k for k in (8,16,32,64) if -(1<<(k-1))<=int(q.min()) and int(q.max())<(1<<(k-1)))
  self.q=np.ascontiguousarray(q.astype('int'+str(self.bits)));self.im=np.ascontiguousarray(c.astype(np.int64));self.x=None;self.tmp=None
 def run(self):
  if self.mode=='int':L.run_int(self.q.ctypes.data,self.out.ctypes.data,len(self.out),self.im.ctypes.data,2.**self.end,self.bits,self.acc,self.fp)
  else:L.run_fp(self.x.ctypes.data,self.out.ctypes.data,self.tmp.ctypes.data,len(self.out),self.m.ctypes.data,len(self.m),self.fp,int(self.mode!='staged'))
  return self.out

def quaternion(q):
 # Integer quaternion, exact rational rotation matrix; denominator must be dyadic.
 if len(q)!=4 or any(type(v)!=int for v in q):raise ValueError('integer quaternion')
 w,x,y,z=q;n=w*w+x*x+y*y+z*z
 if not n or n&(n-1):raise ValueError('non-dyadic norm')
 a=[[n-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),0],[2*(x*y+z*w),n-2*(x*x+z*z),2*(y*z-x*w),0],[2*(x*z-y*w),2*(y*z+x*w),n-2*(x*x+y*y),0]]
 # Reduce common powers of two.
 s=n.bit_length()-1
 while s and all(v%2==0 for r in a for v in r):a=[[v//2 for v in r] for r in a];s-=1
 if s>30 or any(abs(v)>2**31-1 for r in a for v in r):raise ValueError('matrix bounds')
 return np.array(a,dtype=np.int64),s

class Blend:
 def __init__(self,x,m,e,weights,shift,groups,optimized,fast=True):
  self.x=inputs(x);m=mat(m);exponent(e)
  if len(m)!=4 or type(shift)!=int or not 0<=shift<=30:raise ValueError('blend parameters')
  w=np.asarray(weights);g=np.asarray(groups)
  if w.ndim!=2 or w.shape[1]!=4 or not len(w) or w.dtype.kind not in 'iu' or np.any(w<0) or np.any(w>2**shift) or np.any(w.astype(object).sum(axis=1)!=2**shift):raise ValueError('normalized weights')
  if g.shape!=(len(x),) or g.dtype.kind not in 'iu' or np.any(g<0) or np.any(g>=len(w)) or len(w)>2**32:raise ValueError('group')
  self.g=np.ascontiguousarray(g,dtype=np.uint32);self.w=np.ascontiguousarray(np.ldexp(w.astype(self.x.dtype),-shift));self.m,_=physical(m,e,[0]*4,self.x.dtype);self.fp=self.x.dtype.itemsize*8;self.out=np.empty_like(self.x);self.opt=optimized
  if not optimized:return
  _,b=quant(self.x,e)
  bs=[rowbounds(a,b) for a in m]
  for a,bb in zip(m,bs):
   safe(max(bb),e,self.x.dtype)
   for v in a[:,:3].flat:safe(abs(int(v)),0,self.x.dtype)
   for v in a[:,3]:safe(abs(int(v)),e,self.x.dtype)
  if fast:
   # One conservative certificate for all convex weight rows. Integer matmul is safe
   # because nonnegative weights sum to 2^shift, bounding every partial sum.
   try:
    scale=1<<shift
    safe(scale,-shift,self.x.dtype)
    safe(scale*max(max(bb) for bb in bs),e-shift,self.x.dtype)
    mx=[max(abs(int(a[i,j])) for a in m)*scale for i in range(3) for j in range(4)]
    if max(mx)>2**63-1:raise ValueError('wide coefficient')
    for i in range(3):
     safe(sum(mx[4*i+j]*b[j] for j in range(3))+mx[4*i+3],e-shift,self.x.dtype)
     for j in range(3):safe(mx[4*i+j],-shift,self.x.dtype)
     safe(mx[4*i+3],e-shift,self.x.dtype)
    c=(w.astype(np.int64)@m.astype(np.int64).reshape(4,12)).reshape(-1,3,4).astype(self.x.dtype)
    c[:,:,:3]=np.ldexp(c[:,:,:3],-shift);c[:,:,3]=np.ldexp(c[:,:,3],e-shift)
    self.m=np.ascontiguousarray(c);return
   except ValueError:pass
  c=[]
  for row in w.astype(object):
   for v in row:safe(int(v),-shift,self.x.dtype)
   safe(max(sum(int(row[j])*bs[j][i] for j in range(4)) for i in range(3)),e-shift,self.x.dtype)
   a=sum((int(row[j])*m[j] for j in range(4)),start=np.zeros((3,4),dtype=object));safe(max(rowbounds(a,b)),e-shift,self.x.dtype)
   for v in a[:,:3].flat:safe(abs(int(v)),-shift,self.x.dtype)
   for v in a[:,3]:safe(abs(int(v)),e-shift,self.x.dtype)
   c.append(a)
  # Negative zero is possible in weighted zero terms; reference step canonicalizes zero, weights are nonnegative, so sum is +0.
  self.m=np.ascontiguousarray([physical([a],e,[shift],self.x.dtype)[0][0] for a in c])
 def run(self):
  L.run_blend(self.x.ctypes.data,self.out.ctypes.data,len(self.out),self.m.ctypes.data,self.w.ctypes.data,self.g.ctypes.data,self.fp,int(self.opt));return self.out

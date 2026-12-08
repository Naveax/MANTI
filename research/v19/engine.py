from pathlib import Path
import ctypes as C,hashlib,platform,sys
import numpy as np
P=Path(__file__).resolve().parent
L=C.CDLL(str(P/'libkernels.so')); V=C.c_void_p; Z=C.c_size_t
L.capabilities.restype=C.c_int; CAPS=L.capabilities()
L.matrix.argtypes=[V,V,V,Z,Z,Z,C.c_int,C.c_uint]; L.matrix.restype=None
W=C.CDLL(str(P/'libwide.so')); W.wide_matrix.argtypes=[V,V,V,Z,Z,Z];W.wide_matrix.restype=None
for s in (32,64):
 for name,count in [('stages',7),('fused',5)]:
  fn=getattr(L,name+str(s));fn.argtypes=[V]*count+[Z];fn.restype=None
ptr=lambda a:a.ctypes.data
HARDWARE=dict(cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),platform=platform.platform(),binary=hashlib.sha256((P/'libkernels.so').read_bytes()+(P/'libwide.so').read_bytes()).hexdigest(),python=sys.version,numpy=np.__version__,caps=CAPS)
def shape(a,b):
 a=np.asarray(a);b=np.asarray(b)
 if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0] or not all(a.shape) or not all(b.shape):raise ValueError('nonempty compatible 2D matrices required')
 for x in (a,b):
  if x.dtype.kind not in 'iuO' or (x.dtype.kind=='i' and x.min()<0) or (x.dtype.kind=='O' and any(type(v) is not int or v<0 for v in x.flat)):raise ValueError('unsigned integers required')
 return a,b
def info(a,b):
 m,k=a.shape;n=b.shape[1];ma=int(a.max());mb=int(b.max());return m,n,k,ma,mb,(k*ma*mb).bit_length()
def candidates(a,b):
 m,n,k,ma,mb,need=info(a,b);bits=max(ma,mb).bit_length()
 if not ma or not mb:return ['zero']
 opts=['native'+str(next(i for i in (8,16,32) if i>=bits))] if need<=64 and bits<=32 else ['native128'] if bits<=32 and need<=128 else ['python']
 if need<=64 and bits<=15 and CAPS&1:opts.append('avx2')
 if need<=64 and ma<=255 and mb<=127 and CAPS&2:opts.append('vnni')
 if need<=64:opts.append('numpy')
 low=max(need,bits)
 if m*n*k<=20000 or bits>32:opts+=['packed:'+str(w) for w in range(low,low+8)]
 return opts
def packrow(row,w):
 if w%8==0:return int.from_bytes(b''.join(int(x).to_bytes(w//8,'little') for x in row),'little')
 v=0
 for x in reversed(row):v=(v<<w)|int(x)
 return v
class Plan:
 def __init__(self,a,b,mode=None,profile=None):
  a,b=shape(a,b);m,n,k,ma,mb,need=info(a,b);self.shape=m,n,k;self.need=need;self.out=None
  opts=candidates(a,b);key=f'{m}:{n}:{k}:{ma.bit_length()}:{mb.bit_length()}:{need}'
  if mode is None:
   mode=opts[0]
   if profile and profile.get('hardware')==HARDWARE:
    cand=profile.get('choices',{}).get(key)
    if cand in opts:mode=cand
  if mode not in opts:raise ValueError('unsafe/unsupported mode')
  self.mode=mode
  if mode=='zero':self.out=np.zeros((m,n),np.uint64)
  elif mode=='python':self.a=[list(map(int,row)) for row in a];self.b=[list(map(int,row)) for row in b.T]
  elif mode=='native128':
   self.a=np.array(a,dtype=np.uint32,order='C',copy=True);self.b=np.array(b.T,dtype=np.uint32,order='C',copy=True);self.out=np.empty((m,n,2),np.uint64)
  elif mode=='numpy':self.a=np.array(a,dtype=np.uint64,order='C',copy=True);self.b=np.array(b,dtype=np.uint64,order='C',copy=True)
  elif mode.startswith('packed:'):
   self.w=int(mode.split(':')[1]);self.a=[packrow(row,self.w) for row in a];self.b=[packrow(row[::-1],self.w) for row in b.T];self.mask=(1<<self.w)-1;self.shift=(k-1)*self.w
  else:
   width={'native8':8,'native16':16,'native32':32,'avx2':16,'vnni':8}[mode];dt='u'+str(width//8);self.a=np.array(a,dtype=dt,order='C',copy=True);self.b=np.array(b.T,dtype=dt,order='C',copy=True);self.out=np.empty((m,n),np.uint64)
   self.code={'native8':0,'native16':1,'native32':2,'avx2':3,'vnni':4}[mode];self.chunk=max(1,min(65536,((1<<31)-1)//max(1,ma*mb*(4 if mode=='vnni' else 2))))
 def compute(self):
  m,n,k=self.shape
  if self.mode=='zero':return self.out
  if self.mode=='native128':
   W.wide_matrix(ptr(self.a),ptr(self.b),ptr(self.out),m,n,k);return [[int(x[0])+(int(x[1])<<64) for x in row] for row in self.out]
  if self.mode=='numpy':return self.a@self.b
  if self.mode=='python':return [[sum(x*y for x,y in zip(a,b)) for b in self.b] for a in self.a]
  if self.mode.startswith('packed:'):return [[((a*b)>>self.shift)&self.mask for b in self.b] for a in self.a]
  L.matrix(ptr(self.a),ptr(self.b),ptr(self.out),m,n,k,self.code,self.chunk);return self.out
class FloatPlan:
 def __init__(self,a,b,c,d):
  arr=[np.asarray(x) for x in (a,b,c,d)];dt=arr[0].dtype
  if dt not in (np.dtype('float32'),np.dtype('float64')) or any(x.dtype!=dt or x.shape!=arr[0].shape for x in arr):raise ValueError('identical FP32/64 arrays required')
  self.arr=[np.array(x,order='C',copy=True) for x in arr];self.out=np.empty_like(self.arr[0]);self.t=np.empty_like(self.out);self.u=np.empty_like(self.out);self.suffix=str(dt.itemsize*8);self.safe=False
  if all(np.isfinite(x).all() for x in self.arr):
   lim=float(np.finfo(dt).max);ma,mb,mc,md=[float(np.max(np.abs(x),initial=0)) for x in self.arr];self.safe=ma*mb<=lim/4 and mc<=lim/4 and (ma*mb+mc)*md<=lim/4
 def compute(self,fuse=True):
  if fuse and self.safe:getattr(L,'fused'+self.suffix)(*[ptr(x) for x in self.arr],ptr(self.out),self.out.size)
  else:getattr(L,'stages'+self.suffix)(*[ptr(x) for x in self.arr],ptr(self.t),ptr(self.u),ptr(self.out),self.out.size)
  return self.out

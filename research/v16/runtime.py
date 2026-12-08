"""V16 safe entry point for the tested unsigned XOR/add pipeline.
Profiles are machine/size-specific. No automatic GPU claims or unsafe narrowing.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes as C,json,numpy as np
from exact import execute,safe_pipeline_bits
from machine import fingerprint
P=Path(__file__).resolve().parent
lib=C.CDLL(str(P/'libruntime.so'));V=C.c_void_p;Z=C.c_size_t;U=C.c_uint
for name,args in [('native_fixed',[V,V,V,V,Z,U,U,U]),('lane_fixed',[V,V,V,V,Z,U]),('lane_pack',[V,V,Z,U,U]),('lane_unpack',[V,V,Z,U,U])]:
 f=getattr(lib,name);f.argtypes=args;f.restype=None
p=lambda a:a.ctypes.data
def dtype(bits):return np.dtype('u'+str(next(k for k in (1,2,4,8) if 8*k>=bits)))
@dataclass(frozen=True)
class Plan:
 input_bits:int; rounds:int; n:int; mode:str; width:int
class Selector:
 def __init__(self,path=P/'profile.json'):
  j=json.loads(Path(path).read_text());self.n=j['n'];self.profile={(r['input_bits'],r['rounds']):r for r in j['rows']} if j.get('hardware')==fingerprint() else {}
 def choose(self,b,r,n,resident=False,no_memory_growth=False):
  if type(b) is not int or type(r) is not int or type(n) is not int or min(b,r,n)<0:raise ValueError('invalid parameters')
  need=safe_pipeline_bits(b,r)
  if b==0:return Plan(b,r,n,'constant',0)
  if need>64 or r>2**32-1:return Plan(b,r,n,'bigint',need)
  row=self.profile.get((b,r)) if n==self.n and resident else None
  w=row['selected_width'] if row else None
  if w is not None and no_memory_growth and row['packed_bytes']>row['native_bytes']:w=None
  return Plan(b,r,n,'packed' if w is not None else 'native',w if w is not None else dtype(need).itemsize*8)
@dataclass(frozen=True)
class ConstantResult:
 value:int;count:int
 def materialize(self):return [self.value]*self.count
class Prepared:
 def __init__(self,plan,a,b,c):
  self.plan=plan; self.out=None; self.inputs=None; self.ready=False
  if not isinstance(plan,Plan) or any(len(v)!=plan.n for v in (a,b,c)):raise ValueError('length mismatch')
  if type(plan.input_bits) is not int or type(plan.rounds) is not int or type(plan.n) is not int or type(plan.width) is not int or min(plan.input_bits,plan.rounds,plan.n,plan.width)<0:raise ValueError('invalid plan')
  need=safe_pipeline_bits(plan.input_bits,plan.rounds)
  if plan.mode not in ('constant','bigint','native','packed'):raise ValueError('invalid mode')
  if plan.mode=='constant' and (plan.input_bits!=0 or plan.width!=0):raise ValueError('invalid constant plan')
  if plan.mode in ('native','packed') and (plan.rounds>2**32-1 or need>64 or plan.input_bits==0 or not need<=plan.width<=64):raise ValueError('unsafe native plan')
  if plan.mode=='native' and plan.width!=dtype(need).itemsize*8:raise ValueError('invalid native width')
  if plan.mode=='bigint' and plan.width<need:raise ValueError('unsafe bigint plan')
  limit=(1<<plan.input_bits)-1
  if plan.mode in ('constant','bigint'):
   vals=[]
   for v in (a,b,c):
    q=[]
    for x in v:
     if not isinstance(x,(int,np.integer)) or isinstance(x,(bool,np.bool_)) or not 0<=int(x)<=limit:raise ValueError('outside plan range')
     q.append(int(x))
    vals.append(q)
   self.inputs=vals;return
  self.it=dtype(plan.input_bits);self.ot=dtype(need);self.out=np.empty(plan.n,self.ot) if plan.mode=='native' else None;vals=[]
  for v in (a,b,c):
   q=np.asarray(v)
   if q.ndim!=1 or q.dtype.kind not in 'ui' or (q.size and (int(q.min())<0 or int(q.max())>limit)):raise ValueError('outside plan range')
   vals.append(np.array(q,dtype=self.it,order='C',copy=True))
  if plan.mode=='native':self.inputs=vals
  else:
   count=(plan.n+64//plan.width-1)//(64//plan.width);self.inputs=[np.empty(count,np.uint64) for _ in range(3)];self.pout=np.empty(count,np.uint64)
   for v,q in zip(vals,self.inputs):lib.lane_pack(p(v),p(q),plan.n,plan.width,self.it.itemsize)
 def compute(self):
  """Keep result resident in its selected representation; no output copy/decode."""
  q=self.plan
  if q.mode=='constant':self.result=ConstantResult(0,q.n)
  elif q.mode=='bigint':self.result=[execute(a,b,c,q.rounds) for a,b,c in zip(*self.inputs)]
  elif q.mode=='native':lib.native_fixed(*(p(v) for v in self.inputs),p(self.out),q.n,q.rounds,self.it.itemsize,self.ot.itemsize)
  else:lib.lane_fixed(*(p(v) for v in self.inputs),p(self.pout),self.pout.size,q.rounds)
  self.ready=True
  return self
 def materialize(self):
  if not self.ready:raise RuntimeError('compute first')
  q=self.plan
  if q.mode=='constant':return self.result
  if q.mode=='bigint':return self.result.copy()
  if q.mode=='packed':
   out=np.empty(q.n,self.ot);lib.lane_unpack(p(self.pout),p(out),q.n,q.width,self.ot.itemsize);return out
  return self.out.copy()
 def run(self):return self.compute().materialize()

def constant_pipeline(a,b,c,r,n):
 if type(n) is not int or n<0:raise ValueError('invalid count')
 return ConstantResult(execute(a,b,c,r),n)

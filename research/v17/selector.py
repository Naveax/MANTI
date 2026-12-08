'''Validated CPU selector for the exact unsigned chain x=(3*x+b)>>1.
Prepared inputs are immutable by convention; repeat compute uses original inputs.
Only matching measured hardware, size, width and rounds enable packed candidates.
'''
from dataclasses import dataclass
from pathlib import Path
import json,numpy as np
from bench import L,p,pack,unpack,bound
import wide
from machine import fingerprint
P=Path(__file__).resolve().parent
@dataclass(frozen=True)
class Plan:
 bits:int; rounds:int; count:int; width:int; lanes:int; mode:str

def integer(x):
 if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer)):raise ValueError('integer required')
 v=int(x)
 if v<0:raise ValueError('unsigned required')
 return v

def native(a,b,r):
 out=[]
 for x,y in zip(a,b):
  for _ in range(r):x=(3*x+y)>>1
  out.append(x)
 return out

class Prepared:
 def __init__(self,a,b,rounds=8,*,resident=False,profile_path=P/'profile.json',no_memory_growth=False):
  if type(rounds) is not int or rounds<0:raise ValueError('invalid rounds')
  a=[integer(x) for x in a];b=[integer(x) for x in b]
  if len(a)!=len(b):raise ValueError('length mismatch')
  n=len(a);bits=max(max(a,default=0),max(b,default=0)).bit_length();need=bound(bits,rounds)
  self.result=None;self.ready=False;self.constant=None
  if not n or (all(x==a[0] for x in a) and all(x==b[0] for x in b)):
   self.constant=native(a[:1],b[:1],rounds)[0] if n else 0
   self.plan=Plan(bits,rounds,n,0,0,'constant');return
  profile={}
  if Path(profile_path).is_file():
   q=json.loads(Path(profile_path).read_text());profile=q if q.get('hardware')==fingerprint() else {}
  if need<=64 and rounds<=2**32-1:
   size=next(k for k in (1,2,4,8) if 8*k>=need);dt=np.dtype('u'+str(size));w=None
   if resident and n==profile.get('small_n'):
    for row in profile.get('small',[]):
     if (row['b'],row['r'])==(bits,rounds) and row.get('selected'):
      c=row['selected'];w=c['w'] if not no_memory_growth or c['bytes']<=c['native_bytes'] else None
   if w is not None and need<=w<=64:
    self.plan=Plan(bits,rounds,n,w,64//w,'packed64');self.a=pack(np.array(a,np.uint64),w);self.b=pack(np.array(b,np.uint64),w);self.out=np.empty_like(self.a)
   else:
    self.plan=Plan(bits,rounds,n,size*8,1,'native64');self.a=np.array(a,dt);self.b=np.array(b,dt);self.out=np.empty_like(self.a)
   return
  cand=None
  if rounds==8 and n==profile.get('wide_n') and not no_memory_growth:
   for row in profile.get('wide',[]):
    if row['bits']==bits:cand=row.get('resident' if resident else 'end_to_end');break
  if cand and cand['w']>=need and cand['k']>0:
   w,k=cand['w'],cand['k'];self.plan=Plan(bits,rounds,n,w,k,'packed_big');self.a=wide.pack(a,w,k);self.b=wide.pack(b,w,k);self.keep=sum(((1<<(w-1))-1)<<(w*j) for j in range(k))
  else:self.plan=Plan(bits,rounds,n,need,1,'bigint');self.a=a;self.b=b
 def compute(self):
  q=self.plan
  if q.mode=='constant':self.result=self.constant
  elif q.mode=='packed64':L.chain(p(self.a),p(self.b),p(self.out),len(self.out),q.width,q.rounds)
  elif q.mode=='native64':L.native_chain(p(self.a),p(self.b),p(self.out),q.count,q.rounds,self.out.itemsize)
  elif q.mode=='packed_big':self.result=wide.kernel_mask(self.a,self.b,self.keep)
  else:self.result=native(self.a,self.b,q.rounds)
  self.ready=True;return self
 def materialize(self):
  if not self.ready:raise RuntimeError('compute first')
  q=self.plan
  if q.mode=='constant':return [self.result]*q.count
  if q.mode=='packed64':return unpack(self.out,q.width,q.count).tolist()
  if q.mode=='native64':return self.out.tolist()
  if q.mode=='packed_big':return wide.unpack(self.result,q.width,q.lanes,q.count)
  return self.result.copy()
 def run(self):return self.compute().materialize()

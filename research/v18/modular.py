"""Exact modular chains; unsigned inputs, modulus >=2. Not constant-time."""
from bench import measure, P
import random,json,statistics
class Modulus:
 def __init__(self,m):
  if type(m) is not int or m<2:raise ValueError('modulus >=2 required')
  self.m=m;self.k=m.bit_length();self.mu=(1<<(2*self.k))//m
  self.R=1<<self.k;self.mask=self.R-1;self.nprime=(-pow(m,-1,self.R))&self.mask if m&1 else None
 def barrett(self,t):
  if not 0<=t<self.m*self.m:raise ValueError('outside precondition')
  return self._barrett(t)
 def _barrett(self,t):
  r=t-((t*self.mu)>>(2*self.k))*self.m
  return r-self.m if r>=self.m else r
 def _red(self,t):
  u=(t+((t*self.nprime)&self.mask)*self.m)>>self.k
  return u-self.m if u>=self.m else u
 def chain(self,a,b,steps,mode):
  if type(steps) is not int or steps<0:raise ValueError('invalid steps')
  if len(a)!=len(b) or any(type(x) is not int or not 0<=x<self.m for x in (*a,*b)):raise ValueError('invalid residues')
  if mode=='montgomery' and self.nprime is None:raise ValueError('odd modulus required')
  if mode=='mask' and self.m&(self.m-1):raise ValueError('power of two required')
  return self._chain(a,b,steps,mode)
 def _chain(self,a,b,steps,mode):
  m=self.m
  if mode=='native':return [loop(x,y,steps,lambda t:t%m) for x,y in zip(a,b)]
  if mode=='barrett':return [loop(x,y,steps,self._barrett) for x,y in zip(a,b)]
  if mode=='mask':return [loop(x,y,steps,lambda t:t&(m-1)) for x,y in zip(a,b)]
  if mode=='montgomery':return [self._red(loop(x*self.R%m,y*self.R%m,steps,self._red)) for x,y in zip(a,b)]
  raise ValueError('invalid mode')
def loop(x,y,n,red):
 for _ in range(n):x=red(x*y)
 return x
def reference(a,b,r,m):return [x*pow(y,r,m)%m for x,y in zip(a,b)]
def main():
 rng=random.Random(6543);checks=0
 for bits in list(range(2,257))+[257,511,512,513,1024,2048,4096,8192,16384]:
  for m in [(1<<(bits-1))|rng.getrandbits(bits-1)|1,1<<(bits-1),max(2,(1<<(bits-1))|rng.getrandbits(bits-1))]:
   q=Modulus(m);a=[0,1,m-1]+[rng.randrange(m) for _ in range(5)];b=[m-1,0,m-1]+[rng.randrange(m) for _ in range(5)]
   for r in [0,1,8]:
    expected=reference(a,b,r,m);modes=['native','barrett']+(['montgomery'] if m&1 else [])+(['mask'] if not m&(m-1) else [])
    for mode in modes:assert q.chain(a,b,r,mode)==expected;(checks:=checks+len(a))
 rows=[]
 for bits in [8,16,32,64,128,256,512,1024,2048,4096,8192]:
  for kind in ['odd','pow2']:
   m=(1<<bits)-159 if kind=='odd' else 1<<bits;q=Modulus(m);modes=['native','barrett']+(['montgomery'] if kind=='odd' else ['mask']);count=max(8,min(128,8192//bits));rounds=16
   times=[]
   for seed in [11,29,97]:
    r=random.Random(seed);a=[r.randrange(m) for _ in range(count)];b=[r.randrange(m) for _ in range(count)];expected=reference(a,b,rounds,m)
    for mode in modes:assert q.chain(a,b,rounds,mode)==expected;checks+=count
    # all methods use same loop; conversion included for Montgomery; modulus setup excluded
    times.append(measure({k:lambda k=k:q._chain(a,b,rounds,k) for k in modes},7,.0005))
   best=min(modes,key=lambda k:statistics.median(t[k] for t in times[:2]));chosen=best if all(t[best]<=.95*t['native'] for t in times) else 'native';rows.append(dict(bits=bits,kind=kind,count=count,rounds=rounds,times_ns=times,selected=chosen,speed=statistics.median(t['native']/t[chosen] for t in times)))
   print(bits,kind,chosen,round(rows[-1]['speed'],2),flush=True)
 (P/'modular.json').write_text(json.dumps(dict(checks=checks,rows=rows),indent=2));print('MOD CHECKS',checks)
if __name__=='__main__':main()

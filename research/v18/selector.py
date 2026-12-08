"""Exact unsigned product selector. Calibration keyed by hardware, binary and exact limb shape."""
from bench import *
import hashlib, sys

def fingerprint():
 return {'cpu':next(x.split(':',1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),'platform':platform.platform(),'gmp':subprocess.check_output(['dpkg-query','-W','-f=${Version}','libgmp10'],text=True),'binary':hashlib.sha256((P/'libarithmetic.so').read_bytes()).hexdigest(),'python':sys.version,'numpy':np.__version__}
def valid(x):
 if type(x) is not int or x<0:raise ValueError('nonnegative Python int required')
 return x
class ProductPlan:
 def __init__(self,x,y,profile=None,max_buffer_bytes=256*1024*1024):
  self.x=tuple(valid(v) for v in x);self.y=tuple(valid(v) for v in y)
  if len(self.x)!=len(self.y):raise ValueError('length mismatch')
  self.count=len(self.x);self.na=max(1,(max(self.x,default=0).bit_length()+63)//64);self.nb=max(1,(max(self.y,default=0).bit_length()+63)//64)
  self.bytes=16*self.count*(self.na+self.nb)
  if self.bytes>max_buffer_bytes:raise MemoryError('buffer budget exceeded')
  self.mode='gmp_mpn';self.ready=False
  if not self.count or not any(self.x) or not any(self.y):self.mode='zero';return
  if profile and profile.get('hardware')==fingerprint():
   k=f'{self.na}:{self.nb}:{self.count}';m=profile.get('choices',{}).get(k)
   if m in MODES:self.mode=m
  self.a=limbs(self.x,self.na);self.b=limbs(self.y,self.nb);self.out=np.empty((self.count,self.na+self.nb),np.uint64)
 def compute(self):
  if self.mode!='zero':runmul(self.a,self.b,self.out,self.mode)
  self.ready=True;return self
 def materialize(self):
  if not self.ready:raise RuntimeError('compute first')
  return [0]*self.count if self.mode=='zero' else ints(self.out)
 def run(self):return self.compute().materialize()

def dense(bits,count,seed):
 r=random.Random(seed);return [r.getrandbits(bits-1)|(1<<(bits-1)) for _ in range(count)]
def calibration():
 rows=[];choices={};checks=0
 for n,m in [(1,1),(2,2),(4,4),(8,8),(16,16),(32,32),(64,64),(128,128),(256,256),(512,512),(1024,1024),(2048,2048),(4096,4096),(8192,8192),(16384,16384),(8,1),(64,2),(512,8),(4096,16),(16384,64)]:
  count=max(16,min(512,4096//max(n,m))); modes=['gmp_mpn','gmp_mpz','toom3_4096']+(['school','karatsuba_4096'] if max(n,m)<=512 else [])
  results=[]
  for seed in [1123,6421,9831]:
   x=dense(n*64,count,seed);y=dense(m*64,count,seed+1);a=limbs(x,n);b=limbs(y,m);o=np.empty((count,n+m),np.uint64);ref=[u*v for u,v in zip(x,y)]
   for k in modes:runmul(a,b,o,k);assert ints(o)==ref;checks+=count
   t=measure({k:lambda k=k:runmul(a,b,o,k) for k in modes},7,.0007);results.append({k:v/count for k,v in t.items()})
  cand=min(modes,key=lambda k:statistics.median([r[k] for r in results[:2]]));chosen=cand if all(r[cand]<=.95*r['gmp_mpn'] for r in results) else 'gmp_mpn'
  choices[f'{n}:{m}:{count}']=chosen;rows.append({'n':n,'m':m,'count':count,'ns':results,'candidate':cand,'selected':chosen});print(n,m,chosen,round(statistics.median(r['gmp_mpn']/r[chosen] for r in results),2),flush=True)
 profile={'hardware':fingerprint(),'choices':choices};(P/'profile.json').write_text(json.dumps(profile,indent=2))
 tests=0
 for row in rows:
  n,m,count=(row[k] for k in ['n','m','count']);x=dense(n*64,count,912);y=dense(m*64,count,913);q=ProductPlan(x,y,profile);assert q.mode==row['selected'];assert q.run()==[u*v for u,v in zip(x,y)];tests+=count
 # Check unusual widths, leading zeros, empty and invalid inputs.
 for bits in list(range(0,257))+[513,1025,16385,262145,1048577]:
  x,y=data(max(bits,1),max(bits//2,1),5,bits+31);q=ProductPlan(x,y,profile);assert q.run()==[u*v for u,v in zip(x,y)];tests+=len(x)
 assert ProductPlan([],[]).run()==[];assert ProductPlan([0,0],[7,5]).run()==[0,0];tests+=2
 invalid=0
 for x,y,limit in [([1],[],100),([-1],[2],100),([True],[1],100),([1.0],[1],100),([2**100],[1],1)]:
  try:ProductPlan(x,y,profile,limit)
  except (ValueError,MemoryError):invalid+=1
  else:raise AssertionError('invalid accepted')
 (P/'calibration.json').write_text(json.dumps({'rows':rows,'checks':checks,'selector_checks':tests,'invalid':invalid},indent=2));print('CALIBRATION',checks,tests,invalid,flush=True)
if __name__=='__main__':calibration()

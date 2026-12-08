'''Arbitrary precision packed constant multiply/add/right shift chain. No fixed bit ceiling.
Compare against Python arbitrary-precision per-value arithmetic, NOT GMP or GPU.
'''
import random,time,statistics as S,json,sys
from pathlib import Path
N=257; R=8

def bound(b,r):
 h=(1<<b)-1;peak=h
 for _ in range(r):
  z=3*h+((1<<b)-1);peak=max(peak,z);h=z//2
 return peak.bit_length()
def native(a,b):
 out=[]
 for x,y in zip(a,b):
  for _ in range(R):x=(3*x+y)>>1
  out.append(x)
 return out
def pack(a,w,k):
 # fixed width per lane, padded last group; arbitrary precision word
 return [sum(x<<(w*j) for j,x in enumerate(a[i:i+k])) for i in range(0,len(a),k)]
def unpack(a,w,k,n):
 m=(1<<w)-1
 return [(x>>(j*w))&m for x in a for j in range(k)][:n]
def kernel(a,b,w,k):
 keep=sum(((1<<(w-1))-1)<<(w*j) for j in range(k));return kernel_mask(a,b,keep)
def kernel_mask(a,b,keep):
 out=[]
 for x,y in zip(a,b):
  for _ in range(R):x=((3*x+y)>>1)&keep
  out.append(x)
 return out
def candidates(need):
 # Every feasible width through 256, then coarse and limb-boundary neighbors, no fixed maximum.
 if need<=256:ws=set(range(need,257))
 else:ws={need}
 for a in (30,32,64,128,256,512,1024):
  c=((need+a-1)//a)*a
  ws.update(x for x in (c-1,c,c+1,c+a,c+2*a) if x>=need and x<=2*need+1024)
 ws.update((need,need+1,need+2,need+3,need+4,need+8,need+16,need+32,need+64,need*2))
 return sorted(ws)
def trial(bits,w,k,seed,reps):
 rng=random.Random(seed);a=[rng.getrandbits(bits) for _ in range(N)];b=[rng.getrandbits(bits) for _ in range(N)];ref=native(a,b)
 pa,pb=pack(a,w,k),pack(b,w,k);keep=sum(((1<<(w-1))-1)<<(w*j) for j in range(k))
 f=lambda:kernel_mask(pa,pb,keep);base=lambda:native(a,b);e2e=lambda:unpack(kernel_mask(pack(a,w,k),pack(b,w,k),keep),w,k,N)
 assert unpack(f(),w,k,N)==ref and e2e()==ref
 t=[];bt=[];et=[]
 for i in range(reps):
  for fn,arr in ((f,t),(base,bt),(e2e,et)) if i%2==0 else ((base,bt),(e2e,et),(f,t)):
   start=time.perf_counter_ns();fn();arr.append(time.perf_counter_ns()-start)
 return dict(w=w,k=k,ns=S.median(t),base=S.median(bt),e2e=S.median(et),wins=sum(x<y for x,y in zip(t,bt)),e2e_wins=sum(x<y for x,y in zip(et,bt)))
def main():
 rows=[];checks=0
 for bits in (60,65,97,128,192,256,512,1024,2048,4096,8192,16384):
  need=bound(bits,R);ws=candidates(need);configs=[(w,k) for w in ws for k in (1,2,4,8,16)]
  random.Random(bits).shuffle(configs);data=[trial(bits,w,k,42+bits,3) for w,k in configs];checks+=len(data)*2*N
  top=sorted(data,key=lambda d:d['ns']/d['base'])[:3]+sorted(data,key=lambda d:d['e2e']/d['base'])[:2]
  uniq={(d['w'],d['k']) for d in top};second=[trial(bits,w,k,2026+bits,15) for w,k in sorted(uniq)];checks+=len(second)*2*N
  best=min(second,key=lambda d:d['ns']/d['base']);e=min(second,key=lambda d:d['e2e']/d['base']);rows.append(dict(bits=bits,need=need,configs=len(configs),screen=data,retest=second,resident=best if best['ns']<=.95*best['base'] and best['wins']>=12 else None,end_to_end=e if e['e2e']<=.95*e['base'] and e['e2e_wins']>=12 else None))
  print(bits,need,len(configs),'best',round(best['base']/best['ns'],3),'e2e',round(e['base']/e['e2e'],3),flush=True)
 Path('wide.json').write_text(json.dumps(dict(n=N,comparisons=checks,rows=rows),indent=2));print('total',sum(x['configs'] for x in rows),checks)
if __name__=='__main__':main()

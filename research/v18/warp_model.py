"""CPU model of the CUDA prefix algorithm; not a GPU benchmark."""
from pathlib import Path
import random,json
MASK=(1<<32)-1

def add(a,b):
 n=len(a);w=1<<(n-1).bit_length();s=[(x+y)&MASK for x,y in zip(a,b)]+[0]*(w-n);g=[int(s[i]<a[i]) if i<n else 0 for i in range(w)];p=[int(x==MASK) for x in s];d=1
 while d<w:
  g,p=[g[i]|(p[i]&g[i-d]) if i>=d else g[i] for i in range(w)],[p[i]&p[i-d] if i>=d else p[i] for i in range(w)];d*=2
 return sum(((s[i]+(g[i-1] if i else 0))&MASK)<<(32*i) for i in range(n))+(g[n-1]<<(32*n))
def num(a):return sum(x<<(32*i) for i,x in enumerate(a))
def main():
 r=random.Random(76);checks=0
 for n in range(1,33):
  cases=[([MASK]*n,[1]+[0]*(n-1)),([MASK]*n,[MASK]*n),([0]*n,[0]*n)]
  for pos in range(n):
   a=[MASK]*n;b=[0]*n;b[pos]=1;cases.append((a,b))
  cases += [([r.getrandbits(32) for _ in range(n)],[r.getrandbits(32) for _ in range(n)]) for _ in range(300)]
  for a,b in cases:assert add(a,b)==num(a)+num(b);checks+=1
 Path(__file__).with_name('warp_model.json').write_text(json.dumps({'checks':checks,'widths':32,'gpu_executed':False}));print('WARP MODEL',checks)
if __name__=='__main__':main()

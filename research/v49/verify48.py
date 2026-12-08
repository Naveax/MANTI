import random,subprocess
from fractions import Fraction as F
rng=random.Random(4811); checks=frames=0
for factor in range(1,9):
 n=17; r=F(7,3); k=F(5,11); p=[[F(rng.randrange(-20,21),rng.randrange(1,9)) for _ in range(3)] for i in range(n)]
 def line(v):return ' '.join(map(str,v))
 data=[line([n,16,factor,r,k]),line(x for a in p for x in a)]; refs=[]
 for t in range(16):
  ids=rng.sample(range(n),[0,1,5,n][t%4]); data.append(str(len(ids)))
  for i in ids:
   a=[F(rng.randrange(-30,31),rng.randrange(1,17)) for _ in range(3)]
   if t==3 and i==ids[0]: a[0]=F(1<<130)
   if t==7 and i==ids[0]: a=[F(-7,3),F(0),F(0)]
   p[i]=a;data.append(line([i,*a]))
  f=[[F(0)]*3 for _ in range(n)]
  for i in range(n):
   for j in range(i+1,n):
    d=[a-b for a,b in zip(p[i],p[j])];s=sum(x*x for x in d)
    if s<r*r:
     for a in range(3):
      v=k*(r*r-s)*d[a];f[i][a]+=v;f[j][a]-=v
  refs.append([x for a in f for x in a])
 out=subprocess.run(['./oracle48'],input='\n'.join(data)+'\n',text=True,capture_output=True,check=True).stdout.splitlines()
 assert len(out)==len(refs)
 for a,b in zip(out,refs):assert list(map(F,a.split()))==b;checks+=len(b);frames+=1
print(f'Python Fraction frames={frames} comparisons={checks}')

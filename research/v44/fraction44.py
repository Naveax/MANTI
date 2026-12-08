import sys
sys.set_int_max_str_digits(0)
from fractions import Fraction as F
import random,subprocess
r=random.Random(4409)
def mat(a,m):return [sum((m[4*i+j]*a[j] for j in range(3)),m[4*i+3]) for i in range(3)]
lines=[];refs=[]
for bits in list(range(0,129))+[255,256,511,512,1024,4096]:
 for _ in range(4):
  a=[F(r.getrandbits(bits)*r.choice([-1,1]),r.getrandbits(bits) or 1) for _ in range(3)]
  m=[[F(r.randint(-9,9),r.randint(1,9)) for _ in range(12)] for _ in range(2)]
  q=[F(r.randint(1,9)*r.choice([-1,1]),r.randint(1,9)) for _ in range(3)]
  z=mat(mat(a,m[0]),m[1]); y=[z[i]/q[i]*a[i]-q[i] for i in range(3)]
  refs.append(z+y);lines.append(' '.join(map(str,a+m[0]+m[1]+q)))
p=subprocess.run(['./fraction44'],input='\n'.join(lines)+'\n',text=True,capture_output=True,check=True)
rows=p.stdout.splitlines();assert len(rows)==len(refs)
for row,ref in zip(rows,refs):assert list(map(F,row.split()))==ref
print(f'cases={len(rows)} comparisons={len(rows)*6} width_categories=135')

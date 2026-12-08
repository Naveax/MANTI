from fractions import Fraction as F
from pathlib import Path
lines=Path('test45.log').read_text().splitlines(); assert len(lines)==257
n=0
for line in lines[1:]:
 x,v,k,c,d,h,a,b=map(F,line.split()); w=v-h*(k*x+c*x*x*x+d*v); assert (a,b)==(x+h*w,w); n+=2
print('Python Fraction comparisons:',n)

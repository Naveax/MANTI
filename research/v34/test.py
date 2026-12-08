import random, subprocess, fractions, json, sys
sys.set_int_max_str_digits(0)
r=random.Random(34001); rows=[]; expected=[]; widths=list(range(257))+[257,511,512,1024,2048,4096,8192,16384,65536]
def add(op,a,b,c,d):
 rows.append(f'{op} {a} {b} {c} {d}\n')
 try:
  x,y=fractions.Fraction(a,b),fractions.Fraction(c,d)
  z={'+':lambda:x+y,'-':lambda:x-y,'*':lambda:x*y,'/':lambda:x/y}[op]()
  expected.append(f'{z.numerator} {z.denominator} {int(abs(z.numerator)<=2**63-1 and z.denominator<=2**63-1)}')
 except ZeroDivisionError:expected.append('ERR')
for w in widths:
 for i in range(12 if w>4096 else 36):
  def gen(k):return r.getrandbits(k)*r.choice([-1,1])
  a,c=gen(w),gen(r.choice([w,max(1,w//2),min(w,63)]));b,d=gen(w) or 1,gen(min(w,128)) or 1
  if i%4==0:b=d=1
  if i%7==0:c=a;d=b
  add(r.choice('+-*/'),a,b,c,d)
for a in [0,1,-1,2**63-1,-2**63+1,-2**63,2**63,2**64-1]:
 for b in [1,-1,2,2**63-1,2**63,0]:
  for c in [0,1,-1,2**63-1,-2**63]:
   for op in '+-*/':add(op,a,b,c,2**63-1)
p=subprocess.run(['./runner'],input=''.join(rows),text=True,capture_output=True,check=True);got=p.stdout.splitlines();assert len(got)==len(expected),(len(got),len(expected),p.stderr)
for i,(a,b) in enumerate(zip(got,expected)):assert a==b,(i,rows[i][:100],a[:100],b[:100])
res={'width_categories':len(widths),'cases':len(rows),'valid':sum(x!='ERR' for x in expected),'rejected':expected.count('ERR'),'small_results':sum(x.endswith(' 1') for x in expected),'mismatches':0};print(res);json.dump(res,open('fraction_results.json','w'),indent=2)

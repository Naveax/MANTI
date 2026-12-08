import random,subprocess,json,sys
from fractions import Fraction
sys.set_int_max_str_digits(0)
r=random.Random(3301); comparisons=cases=0
widths=list(range(257))+[257,511,512,1023,1024,4096,16384,65536]
nodes=[('I',0,0,0),('I',0,0,0),('+',0,1,0),('-',0,1,0),('*',0,1,0),('H',4,0,13),('-',2,2,0),('+',5,6,0),('*',3,6,0),('+',8,7,0)]
for w in widths:
 def sample():return [(r.getrandbits(w)*r.choice([-1,1]),r.randrange(33)),(-r.getrandbits(w),r.randrange(33))]
 init=sample(); changes=[[(0,*sample()[0])],[(1,*sample()[1])],[],[(0,0,0),(1,0,0)]]
 def ref(inputs):
  v=[Fraction(a,1<<s) for a,s in inputs]
  for op,a,b,h in nodes[2:]:v.append(v[a]+v[b] if op=='+' else v[a]-v[b] if op=='-' else v[a]*v[b] if op=='*' else v[a]/(1<<h))
  return v
 state=init[:]; expected=ref(state)
 for edits in changes:
  for i,a,s in edits:state[i]=(a,s)
  expected+=ref(state)
 for t,f in [(101,0),(0,0),(17,1),(101,1)]:
  inp=[f'{len(nodes)} {len(changes)} {t} {f}',*(' '.join(map(str,n)) for n in nodes),*(f'{a} {s}' for a,s in init)]
  for edits in changes:inp += [str(len(edits)),*(f'{i} {a} {s}' for i,a,s in edits)]
  out=subprocess.check_output(['./runner'],input='\n'.join(inp)+'\n',text=True).splitlines();assert len(out)==len(expected)
  for line,e in zip(out,expected):
   a,s=map(int,line.split());assert Fraction(a,1<<s)==e and (s==0 or a%2==1)
  comparisons+=len(out);cases+=1
print(json.dumps(dict(cases=cases,comparisons=comparisons,widths=len(widths),max_width=max(widths))))

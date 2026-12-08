from compiler import Program,OPS
from pathlib import Path
exec(Path('bench.py').read_text().split('rng=random.Random')[0])
rng=random.Random(778);checks=0;res=[]
for bits in (128,256,512,1024):
 mask=(1<<bits)-1
 for case in range(41):
  p=Program(bits,3);z=p.const(0);one=p.const(1);a=p.op('add',0,1);b=p.op('add',1,0);k=p.op('xor',a,b);v=p.op('mul',2,one);o=p.op('add',v,k)
  for _ in range(8):
   q=p.op('mul',a,b);r=p.op('add',q,z);o=p.op('xor',o,r)
  if case:
   for _ in range(20):o=p.op(rng.choice(list(OPS)),o,rng.randrange(len(p.nodes)))
  p.output(o,a);u=p.compile(False);v=p.compile(True);n=16384 if case==0 else 64
  xs=[[rng.getrandbits(bits) for _ in range(n)] for _ in range(3)];arr=np.stack([pack(x,bits) for x in xs]);expected=[]
  for row in zip(*xs):
   vals=[]
   for op,*args in p.nodes:
    if op=='input':r=row[args[0]]
    elif op=='const':r=args[0]
    else:
     x,y=(vals[i] for i in args);r={'add':x+y,'sub':x-y,'mul':x*y,'xor':x^y,'and':x&y,'or':x|y}[op]&mask
    vals.append(r)
   expected.append([vals[i] for i in p.outputs])
  exp=np.stack([pack(x,bits) for x in zip(*expected)])
  for c in (u,v):assert np.array_equal(c.run(arr),exp);checks+=n*len(p.outputs)
  if case==0:
   ts=[[],[]]
   for j in range(9):
    for i in ([0,1] if j%2 else [1,0]):
     t=time.perf_counter_ns();out=(u,v)[i].run(arr);ts[i].append((time.perf_counter_ns()-t)/1e6)
   res.append(dict(bits=bits,before_ops=u.count,after_ops=v.count,before_ms=statistics.median(ts[0]),after_ms=statistics.median(ts[1]),samples_ms=ts))
 print(bits,res[-1],flush=True)
Path('compiler_results.json').write_text(json.dumps(dict(checks=checks,results=res),indent=2));print('checks',checks)

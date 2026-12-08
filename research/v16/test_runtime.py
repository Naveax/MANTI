from runtime import *
import random,json
rng=random.Random(20261210); gen=np.random.default_rng(20261210); s=Selector();counts={'native':0,'packed':0,'bigint':0,'constant':0,'rejections':0,'materialized_values':0}
for (bits,rounds),row in s.profile.items():
 n=s.n;limit=(1<<bits)-1; inputs=[gen.integers(0,limit+1,n,dtype=dtype(bits)) for _ in range(3)]
 for resident in (False,True):
  plan=s.choose(bits,rounds,n,resident);p=Prepared(plan,*inputs);res=p.run();ref=inputs[0].astype(dtype(safe_pipeline_bits(bits,rounds)))
  for _ in range(rounds):ref=(ref^inputs[2])+inputs[1]
  assert np.array_equal(res,ref);counts[plan.mode]+=1;counts['materialized_values']+=n
  # Output copy cannot modify resident state.
  res[0]^=1;assert np.array_equal(p.materialize(),ref);counts['materialized_values']+=n
for bits in [0,1,3,7,11,17,31,32,48,61,62,63,64,65,127,128,129,255,256,1024,2048,4096,8192,16384,32768,65536,131072]:
 for rounds in [0,1,8,17]:
  n=9;vals=[[rng.getrandbits(bits) for i in range(n)] for j in range(3)];plan=s.choose(bits,rounds,n,True)
  if plan.mode=='native':vals=[np.array(v,dtype=dtype(bits)) for v in vals]
  out=Prepared(plan,*vals).run();out=out.materialize() if isinstance(out,ConstantResult) else out
  assert list(map(int,out))==[execute(int(a),int(b),int(c),rounds) for a,b,c in zip(*vals)];counts[plan.mode]+=1;counts['materialized_values']+=n
r=constant_pipeline(123,456,789,8,1_000_000);assert r.count==1000000 and r.value==execute(123,456,789,8);counts['constant']+=1
for fn in [lambda:s.choose(-1,1,1),lambda:Prepared(s.choose(3,1,1),[8],[0],[0]),lambda:Prepared(s.choose(3,1,1),[-1],[0],[0]),lambda:Prepared(s.choose(3,1,1),[1.5],[0],[0]),lambda:Prepared(s.choose(3,1,1),[],[0],[0]),lambda:Prepared(Plan(7,8,1,'packed',4),[1],[0],[0]),lambda:Prepared(Plan(7,8,1,'native',12),[1],[0],[0]),lambda:Prepared(s.choose(0,1,1),[1],[0],[0]),lambda:Prepared(s.choose(2,1,1),[1],[0],[0]).materialize()]:
 try:fn()
 except (ValueError,RuntimeError):counts['rejections']+=1
 else:raise AssertionError('must reject')
print(counts);Path('runtime_results.json').write_text(json.dumps(counts,indent=2))

from pathlib import Path
# load helpers only, not initial benchmark
exec(Path('bench.py').read_text().split('rng=random.Random')[0])
rng=random.Random(981);res=[];checks=0
for bits in (128,256,512,1024):
 for dist in ('full','mixed','small','power2','edges'):
  n=2048; mask=(1<<bits)-1
  aa=[rng.getrandbits(bits) for _ in range(n)];bb=[rng.getrandbits(bits if dist=='full' else rng.randrange(1,bits+1) if dist=='mixed' else 32) for _ in aa]
  if dist=='power2':bb=[1<<rng.randrange(bits) for _ in aa]
  if dist=='edges':aa=[rng.choice([0,1,mask,mask-1,1<<(bits-1)]) for _ in aa];bb=[rng.choice([0,1,2,mask,mask-1,1<<(bits-1)]) for _ in aa]
  a,b=pack(aa,bits),pack(bb,bits);s=np.zeros(n,np.uint32);out=np.empty_like(a)
  for op in (8,9):
   expected=pack(oracle(aa,bb,[0]*n,bits,op),bits);samples={i:[] for i in (1,2,3)}
   for i in samples:execute(bits,i,op,a,b,s,out);assert np.array_equal(out,expected),(bits,dist,op,i);checks+=n
   for rep in range(7):
    order=list(samples);rng.shuffle(order)
    for i in order:
     t=time.perf_counter_ns();execute(bits,i,op,a,b,s,out);samples[i].append((time.perf_counter_ns()-t)/n)
   med={str(i):statistics.median(v) for i,v in samples.items()};res.append(dict(bits=bits,dist=dist,op=names[op],ns=med,samples=samples))
 print(bits, 'pass',flush=True)
Path('division_results.json').write_text(json.dumps(dict(checks=checks,results=res),indent=2));print('checks',checks)

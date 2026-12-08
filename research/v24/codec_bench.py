import numpy as np,time,json
from pathlib import Path
from bitcodec import encode,decode,HDR
r=np.random.default_rng(882);rows=[];checks=0;vals=0
# Bit-exact round trips include arbitrary IEEE encodings, NaN payloads and signed zeros.
for typ in (np.float32,np.float64):
 d=np.dtype(typ).itemsize;ud=np.dtype('uint'+str(8*d));n=65539
 raw=r.bytes(n*d);samples={'random_bits':np.frombuffer(raw,dtype=typ).copy(),'constant':np.full(n,-0.,dtype=typ),'grid':(1000+r.integers(0,128,n)/64).astype(typ),'mixed':np.repeat(r.normal(size=(n+255)//256).astype(typ),256)[:n].copy(),'normal':r.normal(size=n).astype(typ)}
 samples['mixed'][::31]=r.normal(size=len(samples['mixed'][::31])).astype(typ)
 for name,a in samples.items():
  candidates=[]
  for b in (16,32,64,96,128,192,256,384,512,768,1024,2048,4096):
   t=time.perf_counter_ns();z=encode(a,b);enc=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();o=decode(z);dec=(time.perf_counter_ns()-t)/1e6
   assert o.tobytes()==a.tobytes();checks+=1;vals+=len(a);candidates.append(dict(block=b,bytes=len(z),encode_ms=enc,decode_ms=dec))
  best=min(candidates,key=lambda c:(c['bytes'],c['decode_ms']));rows.append(dict(dtype=str(np.dtype(typ)),case=name,raw_bytes=a.nbytes,selected=best,candidates=candidates));print(str(np.dtype(typ)),name,best,round(a.nbytes/best['bytes'],3))
 for n in (0,1,2,7,8,9,63,64,65,257):
  a=np.frombuffer(r.bytes(n*d),dtype=typ).copy()
  for b in (1,3,7,8,9,64,257):
   z=encode(a,b);assert decode(z).tobytes()==a.tobytes();checks+=1;vals+=n
bad=0
z=encode(np.zeros(1000,dtype=np.float32),128)
for x in (b'',z[:-1],z+b'x',b'XXXX'+z[4:],z[:4]+b'\x01'+z[5:]):
 try:decode(x)
 except ValueError:bad+=1
 else:raise AssertionError('bad input accepted')
Path('codec_results.json').write_text(json.dumps(dict(roundtrips=checks,values=vals,invalid_rejected=bad,rows=rows),indent=2));print('PASS',checks,vals,bad)

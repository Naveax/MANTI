from exact import *
import random,json,operator
from pathlib import Path
rng=random.Random(20261207);counts={}; widths=list(range(0,129))+[191,256,511,512,1024,2048,4096,8192,16384,32768,65536,131072]
for b in widths:
    m=(1<<b)-1; lo=rng.getrandbits(min(b,128)); domain=Range(lo,lo+m);v=[lo,lo+m]+[lo+rng.getrandbits(b) for _ in range(8 if b<1024 else 2)]
    p=pack(v,domain);assert unpack(p,len(v),domain)==v;assert len(p)==(b*len(v)+7)//8
    counts['codec_values']=counts.get('codec_values',0)+len(v)
    for r in (0,1,2,7,8,31):
        for _ in range(8):
            a,z,c=(rng.getrandbits(b) for _ in range(3));assert execute(a,z,c,r).bit_length()<=safe_pipeline_bits(b,r)
            counts['pipeline_bounds']=counts.get('pipeline_bounds',0)+1
ops={'add':operator.add,'sub':operator.sub,'mul':operator.mul,'div':operator.floordiv,'mod':operator.mod,'xor':operator.xor,'or':operator.or_,'and':operator.and_}
for _ in range(1500):
    x=sorted([rng.getrandbits(rng.randrange(1,257)) for _ in range(2)]);y=sorted([rng.getrandbits(rng.randrange(1,257)) for _ in range(2)]);a,b=Range(*x),Range(*y)
    for op,fn in ops.items():
        try:r=a.apply(op,b)
        except ValueError:
            assert (op=='sub' and a.lo<b.hi) or (op in ('div','mod') and b.lo==0);counts['expected_rejection']=counts.get('expected_rejection',0)+1;continue
        for i in [a.lo,a.hi,rng.randint(*x)]:
            for j in [b.lo,b.hi,rng.randint(*y)]:
                assert r.lo<=fn(i,j)<=r.hi;counts['range_values']=counts.get('range_values',0)+1
for fn in [lambda:pack([3],Range(0,2)),lambda:unpack(b'\xff',1,Range(0,2)),lambda:unpack(b'\x80',1,Range(0,1)),lambda:unpack(b'',1,Range(0,1)),lambda:Range(-1,0),lambda:execute(1,2,3,-1)]:
    try:fn()
    except ValueError:counts['invalid_codec']=counts.get('invalid_codec',0)+1
    else:raise AssertionError('missing rejection')
print(counts);Path('verify.json').write_text(json.dumps({'widths':widths,'checks':counts},indent=2))

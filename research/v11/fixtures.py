import numpy as np,json,time,platform,random
from engine import Program,Compiled,State
import numba
rng=np.random.default_rng(20261207)
def bits(a):return a.view('uint'+str(a.dtype.itemsize*8))
def check(a,b):assert np.array_equal(bits(a),bits(b)), (a.dtype,np.count_nonzero(bits(a)!=bits(b)))
def data(dt,shape):
 d=np.dtype(dt)
 if d.kind in 'iu':return np.frombuffer(rng.bytes(int(np.prod(shape))*d.itemsize),d).copy().reshape(shape)
 a=rng.uniform(-8,8,shape).astype(d); k=min(a.size,4);a.flat[:k]=[0.,-0.,np.nextafter(d.type(0),d.type(1)), -np.nextafter(d.type(0),d.type(1))][:k];return a

def program(dt):
 p=Program(dt,4);z=p.const(0);one=p.const(1);two=p.const(2);three=p.const(3);six=p.op('mul',two,three);branches=[]
 for j in range(8):
  a=p.op('mul',0,1);b=p.op('add',a,2);c=p.op('sub',b,3);d=p.op('mul',c,six);d=p.op('add',d,z);branches.append(p.op('mul',d,one))
 out=branches[0]
 for j in range(1,len(branches)):out=p.op('add',out,branches[j])
 p.op('add',p.op('mul',0,3),2);return p.output(out,branches[-1],p.op('neg',branches[2]))
def stats(v):return {'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95)),'samples_ms':v}

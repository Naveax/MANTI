from bench import *

def main():
 rows=[];checks=0;invalid=0
 for dt in (np.float32,np.float64):
  ut=np.uint32 if dt==np.float32 else np.uint64
  for n in (1027,65539,1048579):
   times=[];full=[]
   for seed in (41,129,701):
    r=np.random.default_rng(seed);arr=[r.uniform(-100,100,n).astype(dt) for i in range(4)];p=FloatPlan(*arr);assert p.safe
    ref=((arr[0]*arr[1])+arr[2])*arr[3];assert np.array_equal(p.compute(False).view(ut),ref.view(ut));assert np.array_equal(p.compute(True).view(ut),ref.view(ut));checks+=2*n
    times.append(median({'staged':lambda:p.compute(False),'fused':lambda:p.compute(True)},9))
   rows.append(dict(dtype=str(np.dtype(dt)),n=n,ns=times,speed=statistics.median(t['staged']/t['fused'] for t in times)));print(rows[-1]['dtype'],n,rows[-1]['speed'],flush=True)
  # Exhaustive 4-input combinations of signed zeros, subnormal, minimum normal and finite small values.
  tiny=np.nextafter(dt(0),dt(1),dtype=dt);vals=np.array([0.,-0.,tiny,-tiny,np.finfo(dt).tiny,-np.finfo(dt).tiny,1.,-1.,3.],dtype=dt)
  arr=[v.flatten() for v in np.meshgrid(vals,vals,vals,vals,indexing='ij')];p=FloatPlan(*arr);assert p.safe;ref=((arr[0]*arr[1])+arr[2])*arr[3];assert np.array_equal(p.compute(True).view(ut),ref.view(ut));checks+=len(ref)
  # Nonfinite or unsafe magnitudes: compare strict fallback against same staged C reference, not NumPy NaN payload.
  vals=np.array([np.nan,np.inf,-np.inf,np.finfo(dt).max,-np.finfo(dt).max,0.,-0.,2.],dtype=dt);arr=[v.flatten() for v in np.meshgrid(vals,vals,vals,vals,indexing='ij')];p=FloatPlan(*arr);assert not p.safe;ref=p.compute(False).copy();assert np.array_equal(p.compute(True).view(ut),ref.view(ut));checks+=len(ref)
 # Boundary cases for integer packing and accumulator overflow.
 edge=0
 for k in (1,15,16,17,63,64,65,4097):
  for b in (1,7,8,15,16,31,32,65,129):
   a=np.full((2,k),(1<<b)-1,dtype=object);c=np.full((k,2),(1<<b)-1,dtype=object);ref1=ref_int(a,c)
   for mode in candidates(a,c):assert eq(Plan(a,c,mode).compute(),ref1);edge+=4
 for a,b in [(np.zeros((2,2),dtype=np.uint32),np.ones((2,2),dtype=np.uint32)),(np.array([[2**100,3]],dtype=object),np.array([[1],[1]],dtype=object)),(np.array([[1,2]],dtype=np.uint8),np.array([[2**100],[1]],dtype=object))]:
  for mode in candidates(a,b):assert eq(Plan(a,b,mode).compute(),ref_int(a,b));edge+=a.shape[0]*b.shape[1]
 for a,b in [([[-1]],[[1]]),([[1.5]],[[1]]),([[1,2]],[[1]]),([[True]],[[1]]),([[]],[[]])]:
  try:Plan(a,b)
  except ValueError:invalid+=1
  else:raise AssertionError('invalid accepted')
 (P/'float.json').write_text(json.dumps(dict(rows=rows,checks=checks,integer_edges=edge,invalid=invalid),indent=2));print('FLOAT',checks,'INTEGER_EDGES',edge,'INVALID',invalid,flush=True)
def ref_int(a,b):return (a.astype(object)@b.astype(object)).tolist()
if __name__=='__main__':main()

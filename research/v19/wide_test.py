from bench import *
W=C.CDLL(str(P/'libwide.so')); W.wide_matrix.argtypes=[V,V,V,Z,Z,Z];W.wide_matrix.restype=None
class WidePlan:
 def __init__(self,a,b):
  a,b=shape(a,b);m,n,k,ma,mb,need=info(a,b)
  if max(ma,mb).bit_length()>32 or need>128:raise ValueError('wide kernel requires <=32-bit operands and <=128-bit sum')
  self.a=np.array(a,dtype=np.uint32,order='C',copy=True);self.b=np.array(b.T,dtype=np.uint32,order='C',copy=True);self.out=np.empty((m,n,2),np.uint64);self.m=m;self.n=n;self.k=k
 def compute(self):
  W.wide_matrix(ptr(self.a),ptr(self.b),ptr(self.out),self.m,self.n,self.k);return self.out
 def materialize(self):return [[int(x[0])+(int(x[1])<<64) for x in row] for row in self.out]
def main():
 rows=[];checks=0
 for bits in (30,31,32):
  for m,n,k in ((16,16,33),(64,64,257),(32,32,1024)):
   a,b=data(bits,m,n,k,911);p=WidePlan(a,b);r=ref(a,b);p.compute();assert p.materialize()==r;checks+=m*n
   aa=[list(map(int,r)) for r in a];bb=[list(map(int,r)) for r in b.T]
   def baseline():return [[sum(x*y for x,y in zip(u,v)) for v in bb] for u in aa]
   # Python list materialization included for both. Not a comparison with GMP.
   def run():p.compute();return p.materialize()
   t=median({'baseline':baseline,'wide':run},7);rows.append(dict(bits=bits,m=m,n=n,k=k,need=info(a,b)[-1],ns=t,speed=t['baseline']/t['wide']));print(bits,m,n,k,rows[-1]['speed'],flush=True)
 (P/'wide.json').write_text(json.dumps(dict(rows=rows,checks=checks),indent=2))
if __name__=='__main__':main()

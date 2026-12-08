import ctypes as C,json,struct
import numpy as np
from engine27 import Engine,L,Z
from bench27 import scene,changed,same,reference
from bitcodec import HDR,BLK
checks=0;scenarios=0;rejected=0;forced=0;actual=set()
# Exercise actual encoded widths, including widths the production encoder would store raw.
for d,u in ((np.float32,np.uint32),(np.float64,np.uint64)):
 width=np.dtype(u).itemsize*8;n=67
 for b in range(width+1):
  for s in ([0] if b==0 else sorted({0,(width-b)//2,width-b})):
   # Sparse endpoints exercise unaligned extraction without generating invalid FP exponents.
   top=(1<<(b-1)) if b else 0;low=1 if b else 0
   v=np.array([([0,top,low,top|low][i%4]<<s) for i in range(n)],dtype=u)
   x=np.stack((v.view(d),np.roll(v,1).view(d),np.roll(v,2).view(d)),axis=1)
   if not np.isfinite(x).all() or np.max(np.abs(x))>1e10:continue
   blobs=[]
   for col in x.T:
    bits=col.copy().view(u).astype(np.uint64);z=bits>>np.uint64(s);base=0
    payload=np.packbits(((z[:,None]>>np.arange(b,dtype=np.uint64))&1).astype(np.uint8).reshape(-1),bitorder='little').tobytes() if b else b''
    blobs.append(HDR.pack(b'UC24',np.dtype(d).itemsize,n,n)+BLK.pack(b,s,base)+payload)
   w=np.array([[.25,.5,-.25,1]],dtype=d);j=np.array([[0,1,0,1]],dtype=np.uint32);g=np.zeros(n,dtype=np.uint32);ids=np.arange(n,dtype=np.uint32);off=np.array([0,n],dtype=np.uintp)
   p=L.inc_create(*[v for blob in blobs for v in (blob,len(blob))],np.dtype(d).itemsize,n,1,2,*[v.ctypes.data for v in (w,j,ids,off)]);assert p
   y=np.empty_like(x);rng=np.random.default_rng(1000+b+s)
   try:
    for mask in (0,15,5,10):
     m=rng.uniform(-2,2,(2,3,4)).astype(d);a=Z();c=Z();assert L.inc_update(p,m.ctypes.data,y.ctypes.data,.35,17,mask,C.byref(a),C.byref(c));same(y,reference(x,w,j,g,m));checks+=n*3;scenarios+=1
   finally:L.inc_close(p)
   forced+=1;actual.add((width,b))
# Stateful update, variable group sizes, signed zero/subnormal, and switching on one persistent engine.
for d in (np.float32,np.float64):
 for n in (1,3,7,8,9,31,257,1025):
  for block in (1,3,17,64,255,1024):
   x,w,j,g,m,r=scene(777+n,d,n,11,7,'grid');x[::3,0]=d(-0.0);x[::5,1]=np.nextafter(d(0),d(1));w[0]=0;j[0]=0
   a=Engine(x,w,j,g,7,block)
   for k,count in enumerate((0,1,7,0,3,0,7,1)):
    m=changed(m,r,count);q,c=a.update(m,.4,17,(15,0,5,10)[k%4]);same(a.result(),reference(x,w,j,g,m));checks+=n*3;scenarios+=1
    if count==0 and k>0:assert q==c==0
   prior=a.result()
   for bad in (np.full_like(m,np.nan),np.full_like(m,np.inf),np.full_like(m,1e20),m[:1]):
    try:a.update(bad,mask=15);raise AssertionError('accepted invalid')
    except ValueError:rejected+=1
    same(a.result(),prior);checks+=n*3
   for mask in (-1,16,True,1.5):
    try:a.update(m,mask=mask);raise AssertionError('accepted invalid')
    except ValueError:rejected+=1
    same(a.result(),prior);checks+=n*3
   a.close()
assert actual=={(w,b) for w in (32,64) for b in range(w+1)},sorted({(w,b) for w in (32,64) for b in range(w+1)}-actual)
print('checks',checks,'scenarios',scenarios,'forced format cases',forced,'distinct widths',len(actual),'rejected',rejected)
open('test_results.json','w').write(json.dumps(dict(checks=checks,scenarios=scenarios,forced_format_cases=forced,widths=sorted(actual),rejected=rejected),indent=2))

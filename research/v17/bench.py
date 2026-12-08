import ctypes as C, numpy as np, time, statistics as S, json, random, pathlib
L=C.CDLL(str(pathlib.Path(__file__).resolve().parent/'libpacked.so')); V=C.c_void_p; Z=C.c_size_t; U=C.c_uint
for name,types in {'chain':[V,V,V,Z,U,U],'native_chain':[V,V,V,Z,U,U],'pack':[V,V,Z,U],'unpack':[V,V,Z,U],'multiply':[V,V,V,Z,U,U],'divide':[V,V,V,V,Z,U,U],'native_mul':[V,V,V,Z],'native_div':[V,V,V,V,Z]}.items():
 f=getattr(L,name);f.argtypes=types;f.restype=None
p=lambda a:a.ctypes.data
N=32771

def pack(a,w):
 q=np.empty((len(a)+64//w-1)//(64//w),np.uint64);L.pack(p(a),p(q),len(a),w);return q

def unpack(a,w,n):
 q=np.empty(n,np.uint64);L.unpack(p(a),p(q),n,w);return q

def bound(b,r):
 h=(1<<b)-1;peak=h
 for _ in range(r):
  z=3*h+((1<<b)-1);peak=max(peak,z);h=z//2
 return peak.bit_length()

def med(f,reps=7):
 f();t=[]
 for _ in range(reps):
  start=time.perf_counter_ns();f();t.append(time.perf_counter_ns()-start)
 return S.median(t)

def case(bits,r,seed,widths,reps):
 rng=np.random.default_rng(seed); a=rng.integers(0,1<<bits,N,dtype=np.uint64);b=rng.integers(0,1<<bits,N,dtype=np.uint64); need=bound(bits,r)
 typ=np.dtype('u'+str(next(k for k in (1,2,4,8) if 8*k>=need)));na=a.astype(typ);nb=b.astype(typ);no=np.empty_like(na)
 ref=np.array([int(x) for x in a],dtype=np.uint64)
 for _ in range(r):ref=(ref*3+b)>>1
 base=lambda:L.native_chain(p(na),p(nb),p(no),N,r,typ.itemsize)
 base();assert np.array_equal(no,ref)
 candidates=[];checks=N
 for w in widths:
  pa,pb=pack(a,w),pack(b,w);po=np.empty_like(pa)
  f=lambda:L.chain(p(pa),p(pb),p(po),len(po),w,r)
  f();assert np.array_equal(unpack(po,w,N),ref);checks+=N
  # interleave matched native and packed measurements, alternating order
  t=[];bt=[]
  for i in range(reps):
   for fn,arr in ((base,bt),(f,t)) if i%2==0 else ((f,t),(base,bt)):
    st=time.perf_counter_ns();fn();arr.append(time.perf_counter_ns()-st)
  candidates.append(dict(w=w,packed_ns=S.median(t),native_ns=S.median(bt),wins=sum(x<y for x,y in zip(t,bt)),bytes=pa.nbytes*3,native_bytes=na.nbytes*3))
 return candidates,checks

def main():
 total=0;rows=[];validated=[]
 for r in (1,8):
  for b in range(1,64):
   need=bound(b,r)
   if need>64:continue
   ws=list(range(need,65));random.Random(b*100+r).shuffle(ws)
   data,c=case(b,r,117+b,ws,5);total+=c
   # choose canonical minimum width for each distinct packing factor
   groups={}
   for d in sorted(data,key=lambda d:d['w']):groups.setdefault(64//d['w'],d)
   top=sorted(groups.values(),key=lambda d:d['packed_ns']/d['native_ns'])[:3]
   d2,c=case(b,r,907+b,[d['w'] for d in top],15);total+=c
   best=min(d2,key=lambda d:d['packed_ns']/d['native_ns']);accepted=best['packed_ns']<=best['native_ns']*.95 and best['wins']>=12
   rows.append(dict(b=b,r=r,need=need,screen=data,retest=d2,selected=best if accepted else None));
   if accepted:validated.append((b,r,best['w'],best['native_ns']/best['packed_ns']))
 # variable multiplication and division with fully independent values
 ops=[];rng=np.random.default_rng(17)
 for b in range(1,32):
  a=rng.integers(0,1<<b,N,dtype=np.uint64);v=rng.integers(1,1<<b,N,dtype=np.uint64)
  for op,w in [('mul',2*b),('div',b+2)]:
   pa,pb=pack(a,w),pack(v,w);po=np.empty_like(pa);pr=np.empty_like(pa);out=np.empty_like(a);rem=np.empty_like(a)
   if op=='mul':
    f=lambda:L.multiply(p(pa),p(pb),p(po),len(po),w,b);base=lambda:L.native_mul(p(a),p(v),p(out),N)
    f();base();assert np.array_equal(unpack(po,w,N),a*v) and np.array_equal(out,a*v);total+=2*N
   else:
    # set inactive divisor lanes to 1, so inactive quotient/remainder stay zero
    for j in range(N%(64//w),64//w):
     if N%(64//w):pb[-1]|=np.uint64(1<<(j*w))
    f=lambda:L.divide(p(pa),p(pb),p(po),p(pr),len(po),w,b);base=lambda:L.native_div(p(a),p(v),p(out),p(rem),N)
    f();base();assert np.array_equal(unpack(po,w,N),a//v) and np.array_equal(unpack(pr,w,N),a%v) and np.array_equal(out,a//v) and np.array_equal(rem,a%v);total+=4*N
   ops.append(dict(op=op,b=b,w=w,packed_ns=med(f),native_ns=med(base)))
 j=dict(n=N,comparisons=total,screen_candidates=sum(len(x['screen']) for x in rows),scenarios=len(rows),accepted=validated,rows=rows,ops=ops)
 pathlib.Path('bench.json').write_text(json.dumps(j,indent=2));print('cases',len(rows),'candidates',j['screen_candidates'],'comparisons',total,'accepted',len(validated),'best',sorted(validated,key=lambda t:t[-1],reverse=True)[:12]); print('ops best',[(op,max((d for d in ops if d['op']==op),key=lambda d:d['native_ns']/d['packed_ns'])) for op in ('mul','div')])
if __name__=='__main__':main()

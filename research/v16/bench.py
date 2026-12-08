import ctypes as C, numpy as np, random, time, statistics, json, platform
from pathlib import Path
from exact import safe_pipeline_bits
P=Path(__file__).resolve().parent;lib=C.CDLL(str(P/'libruntime.so'));V=C.c_void_p;Z=C.c_size_t;U=C.c_uint
for name,args in [('native_fixed',[V,V,V,V,Z,U,U,U]),('lane_fixed',[V,V,V,V,Z,U]),('lane_pack',[V,V,Z,U,U]),('lane_unpack',[V,V,Z,U,U]),('lane_e2e',[V,V,V,V,V,V,V,V,Z,U,U,U,U])]:
 f=getattr(lib,name);f.argtypes=args;f.restype=None
p=lambda x:x.ctypes.data
def dt(b):return np.dtype('u'+str(next(k for k in (1,2,4,8) if 8*k>=b)))
def create(b,r,n,seed):
 rng=np.random.default_rng(seed);it,ot=dt(b),dt(safe_pipeline_bits(b,r));m=(1<<b)-1
 a,z,c=[rng.integers(0,m+1,n,dtype=it) for _ in range(3)];a[0]=z[0]=m;c[0]=0;a[-1]=z[-1]=c[-1]=0
 ref=a.astype(ot)
 for _ in range(r):ref=(ref^c.astype(ot))+z.astype(ot)
 out=np.empty(n,ot);is_,os=it.itemsize,ot.itemsize
 def native():lib.native_fixed(p(a),p(z),p(c),p(out),n,r,is_,os)
 native();assert np.array_equal(out,ref)
 def candidate(w):
  k=64//w;size=(n+k-1)//k;pa,pb,pc,po=[np.empty(size,np.uint64) for _ in range(4)]
  def enc():
   for arr,buf in zip((a,z,c),(pa,pb,pc)):lib.lane_pack(p(arr),p(buf),n,w,is_)
  def resident():lib.lane_fixed(p(pa),p(pb),p(pc),p(po),size,r)
  def dec():lib.lane_unpack(p(po),p(out),n,w,os)
  def e2e():lib.lane_e2e(p(a),p(z),p(c),p(out),p(pa),p(pb),p(pc),p(po),n,r,w,is_,os)
  enc();resident();dec();assert np.array_equal(out,ref);e2e();assert np.array_equal(out,ref)
  return {'width':w,'lanes':k,'bytes':size*8*4},resident,e2e
 return native,candidate,n*(3*is_+os)
def measure(jobs,reps,seed):
 order=random.Random(seed);samples={k:[] for k in jobs}
 for _ in range(reps):
  keys=list(jobs);order.shuffle(keys)
  for k in keys:
   t=time.perf_counter_ns();jobs[k]();samples[k].append((time.perf_counter_ns()-t)/1e6)
 return {k:statistics.median(v) for k,v in samples.items()},samples
if __name__=="__main__":
 rows=[];checks=0;n=65539
 for r in (1,8):
  for b in range(1,65):
   need=safe_pipeline_bits(b,r)
   if need>64:continue
   native,cand,nb=create(b,r,n,20261207+b*17+r);checks+=n
   jobs={'native':native};meta=[]
   for w in range(need,65):
    m,res,e2e=cand(w);meta.append(m);jobs[f'r{w}']=res;jobs[f'e{w}']=e2e;checks+=2*n
   med,samples=measure(jobs,5,b*123+r)
   for m in meta:
    w=m['width'];m.update(resident_ms=med[f'r{w}'],e2e_ms=med[f'e{w}'])
   # Holdout: top 3 for each objective + minimum-width and native. All candidates correct;
   # independent seed and 11 timing repetitions. A 5% margin avoids tiny measured gains.
   candidates=sorted(set([need]+[m['width'] for key in ('resident_ms','e2e_ms') for m in sorted(meta,key=lambda x:x[key])[:3]]))
   hn,hc,hbytes=create(b,r,n,20261208+b*37+r);checks+=n;hj={'native':hn};hm=[]
   for w in candidates:
    m,res,e2e=hc(w);hm.append(m);hj[f'r{w}']=res;hj[f'e{w}']=e2e;checks+=2*n
   hold,hs=measure(hj,11,b*321+r)
   def select(key):
    w=min(candidates,key=lambda w:hold[f'{key}{w}']);v=hold[f'{key}{w}'];base=hold['native']
    return {'width':w if v<base*.95 else 'native','ms':v if v<base*.95 else base,'best_packed_width':w,'best_packed_ms':v,'native_ms':base,'speedup':base/(v if v<base*.95 else base)}
   row={'input_bits':b,'rounds':r,'min_safe_bits':need,'native_bytes':nb,'native_ms':med['native'],'candidates':meta,'holdout':{'candidates':candidates,'timings_ms':hold,'samples':hs,'resident':select('r'),'end_to_end':select('e')}};rows.append(row)
   if b in (1,2,4,5,6,7,8,9,10,12,15,16,24,31,32,48,60,63):print(r,b,need,row['holdout']['resident'],row['holdout']['end_to_end'],flush=True)
   if b%8==0:(P/'bench_partial.json').write_text(json.dumps({'rows':rows,'comparisons':checks}))
 (P/'bench.json').write_text(json.dumps({'n':n,'rows':rows,'comparisons':checks,'platform':platform.platform()},indent=2));print('done',len(rows),sum(len(r['candidates']) for r in rows),checks,flush=True)

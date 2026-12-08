"""Exact uint32 block storage. Little-endian format; single version, no authentication."""
import ctypes as C, struct, numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent;lib=C.CDLL(str(P/'libdynamic.so'));V=C.c_void_p;Z=C.c_size_t
lib.encode.argtypes=[V,Z,Z,V,Z,C.c_int];lib.encode.restype=Z
lib.decode.argtypes=[V,Z,Z,Z,V];lib.decode.restype=C.c_int
HEADER=struct.Struct('<4sQI');MAGIC=b'U14\x01'
def pack(a,block=128,base=True):
 if not isinstance(a,np.ndarray) or a.dtype!=np.uint32 or a.ndim!=1:raise TypeError('expected 1-D native uint32')
 if not isinstance(block,int) or not 0<block<=2**32-1:raise ValueError('invalid block')
 a=np.ascontiguousarray(a);n=a.size;raw=a.astype('<u4',copy=False).tobytes();out=np.empty(n*4+5*((n+block-1)//block),np.uint8)
 l=lib.encode(a.ctypes.data,n,block,out.ctypes.data,out.size,int(bool(base)))
 if l>=len(raw):return HEADER.pack(MAGIC,n,0)+raw
 return HEADER.pack(MAGIC,n,block)+out[:l].tobytes()
def unpack(data,max_values=16_777_216):
 if not isinstance(data,bytes) or len(data)<HEADER.size:raise ValueError('invalid input')
 magic,n,block=HEADER.unpack_from(data)
 if magic!=MAGIC or n>max_values:raise ValueError('invalid header or size limit')
 p=memoryview(data)[HEADER.size:]
 if block==0:
  if len(p)!=n*4:raise ValueError('invalid raw length')
  return np.frombuffer(p,dtype='<u4').astype(np.uint32,copy=True)
 if len(p)<5*((n+block-1)//block):raise ValueError('truncated blocks')
 q=np.frombuffer(p,np.uint8);o=np.empty(n,np.uint32)
 if not lib.decode(q.ctypes.data,len(q),n,block,o.ctypes.data):raise ValueError('invalid block data')
 return o
def tune(sample, objective='size', transfer_bytes_per_ms=1_000_000., reuse=1):
 """Calibrate on representative data once; returns a plan, not a universal optimum.
 For time objective, model transfer cost and measured native codec costs (not GPU measurements).
 """
 import time,statistics,math
 if objective not in ('size','time') or not math.isfinite(transfer_bytes_per_ms) or transfer_bytes_per_ms<=0 or not isinstance(reuse,int) or reuse<1:raise ValueError('invalid objective')
 if not isinstance(sample,np.ndarray) or sample.dtype!=np.uint32 or sample.ndim!=1 or sample.size==0:raise ValueError('nonempty uint32 sample required')
 a=np.ascontiguousarray(sample);n=a.size;o=np.empty_like(a);rows={}
 def median(fn):
  fn();t=[]
  for _ in range(5):
   start=time.perf_counter_ns();fn();t.append((time.perf_counter_ns()-start)/1e6)
  return statistics.median(t)
 raw_ms=median(lambda:np.copyto(o,a));raw={'block':0,'base':False,'bytes':n*4+16,'encode_ms':raw_ms,'decode_ms':raw_ms}
 def score(r):return (r['bytes'],r['decode_ms']) if objective=='size' else (r['encode_ms']/reuse+r['decode_ms']+r['bytes']/transfer_bytes_per_ms,r['bytes'])
 def try_candidate(b,base):
  if (b,base) in rows:return
  q=np.empty(n*4+5*((n+b-1)//b),np.uint8)
  def enc():return lib.encode(a.ctypes.data,n,b,q.ctypes.data,q.size,int(base))
  l=enc()
  if l>=n*4:return
  def dec():return lib.decode(q.ctypes.data,l,n,b,o.ctypes.data)
  if not dec() or not np.array_equal(a,o):raise RuntimeError('codec verification failed')
  rows[b,base]={'block':b,'base':base,'bytes':l+16,'encode_ms':median(enc),'decode_ms':median(dec)}
 for b in [16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048,4096,8192]:
  for base in [False,True]:try_candidate(b,base)
 for r in sorted(rows.values(),key=score)[:3]:
  b=r['block']
  for v in [max(1,b-b//8),b+b//8]:try_candidate(v,r['base'])
 return min([raw]+list(rows.values()),key=score)
def pack_plan(a,plan):
 if plan['block']:return pack(a,plan['block'],plan['base'])
 if not isinstance(a,np.ndarray) or a.dtype!=np.uint32 or a.ndim!=1:raise TypeError('expected 1-D native uint32')
 return HEADER.pack(MAGIC,a.size,0)+a.astype('<u4',copy=False).tobytes()

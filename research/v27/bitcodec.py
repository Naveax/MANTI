"""Lossless float bit-pattern blocks. Raw fallback; no floating arithmetic.
Untrusted payloads checked for lengths, widths and canonical padding. Not a GPU codec.
"""
import struct, sys
if sys.byteorder != "little": raise RuntimeError("UC24 prototype requires little endian")
import numpy as np
HDR=struct.Struct('<4sBQI'); BLK=struct.Struct('<BBQ')
def encode(a,block=256):
 a=np.asarray(a)
 if a.ndim!=1 or a.dtype not in (np.dtype('float32'),np.dtype('float64')) or not isinstance(block,int) or not 1<=block<=65535:raise ValueError('format')
 a=np.ascontiguousarray(a);d=a.dtype.itemsize;u=a.view('uint'+str(8*d));out=bytearray(HDR.pack(b'UC24',d,len(a),block))
 for i in range(0,len(u),block):
  v=u[i:i+block].astype(np.uint64);base=int(v[0]);delta=v^np.uint64(base);mask=int(np.bitwise_or.reduce(delta));s=(mask&-mask).bit_length()-1 if mask else 0;b=(mask>>s).bit_length()
  if BLK.size+(len(v)*b+7)//8>=1+len(v)*d:
   out.append(255);out.extend(u[i:i+block].tobytes());continue
  out.extend(BLK.pack(b,s,base))
  if b:
   z=delta>>np.uint64(s);bits=((z[:,None]>>np.arange(b,dtype=np.uint64))&1).astype(np.uint8);out.extend(np.packbits(bits.reshape(-1),bitorder='little').tobytes())
 raw=HDR.pack(b'UC24',d,len(a),0)+a.tobytes()
 return bytes(out) if len(out)<len(raw) else raw

def decode(blob,max_values=100_000_000):
 if len(blob)<HDR.size:raise ValueError('header')
 magic,d,n,block=HDR.unpack_from(blob)
 if magic!=b'UC24' or d not in (4,8) or n>max_values or block>65535:raise ValueError('header')
 dt=np.dtype('uint'+str(8*d));f=np.dtype('float'+str(8*d));p=HDR.size
 if block==0:
  if len(blob)-p!=n*d:raise ValueError('raw length')
  return np.frombuffer(blob,dtype=dt,offset=p).copy().view(f)
 # Every nonempty block has at least one byte. Bound allocation by payload and caller limit.
 if (n+block-1)//block>len(blob)-p:raise ValueError('short payload')
 out=np.empty(n,dtype=dt)
 for i in range(0,n,block):
  k=min(block,n-i)
  if p>=len(blob):raise ValueError('truncated')
  if blob[p]==255:
   p+=1;end=p+k*d
   if end>len(blob):raise ValueError('truncated raw')
   out[i:i+k]=np.frombuffer(blob[p:end],dtype=dt);p=end;continue
  if p+BLK.size>len(blob):raise ValueError('block')
  b,s,base=BLK.unpack_from(blob,p);p+=BLK.size
  if b+s>d*8 or (not b and s) or base>=1<<(d*8):raise ValueError('bit range')
  if not b:out[i:i+k]=base;continue
  end=p+(k*b+7)//8
  if end>len(blob):raise ValueError('truncated bits')
  bits=np.unpackbits(np.frombuffer(blob[p:end],dtype=np.uint8),bitorder='little');p=end
  if np.any(bits[k*b:]):raise ValueError('padding')
  z=np.bitwise_or.reduce(bits[:k*b].reshape(k,b).astype(np.uint64)<<np.arange(b,dtype=np.uint64),axis=1)
  out[i:i+k]=(z<<np.uint64(s))^np.uint64(base)
 if p!=len(blob):raise ValueError('trailing bytes')
 return out.view(f)

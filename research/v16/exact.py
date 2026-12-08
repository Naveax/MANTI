"""Nonnegative integer expression ranges and exact dynamic-width storage.
No fixed bit ceiling except Python/host memory. Zero-bit means a known constant.
Intervals are conservative, never narrow on the basis of samples alone.
"""
from dataclasses import dataclass
@dataclass(frozen=True)
class Range:
    lo:int
    hi:int
    def __post_init__(self):
        if type(self.lo) is not int or type(self.hi) is not int or not 0<=self.lo<=self.hi:raise ValueError('nonnegative interval required')
    @property
    def bits(self):return self.hi.bit_length()
    @property
    def storage_bits(self):return (self.hi-self.lo).bit_length()
    def apply(self,op,b):
        if op=='add':return Range(self.lo+b.lo,self.hi+b.hi)
        if op=='sub':
            if self.lo<b.hi:raise ValueError('unsigned subtraction may underflow')
            return Range(self.lo-b.hi,self.hi-b.lo)
        if op=='mul':return Range(self.lo*b.lo,self.hi*b.hi)
        if op in ('div','mod'):
            if b.lo==0:raise ValueError('zero divisor possible')
            return Range(self.lo//b.hi,self.hi//b.lo) if op=='div' else Range(0,min(self.hi,b.hi-1))
        if op=='xor' or op=='or':return Range(0,(1<<max(self.bits,b.bits))-1)
        if op=='and':return Range(0,min(self.hi,b.hi))
        raise ValueError('unsupported operation')
def pack(values,domain):
    """Return only payload; domain + count are external metadata."""
    w=domain.storage_bits; acc=0; used=0; out=bytearray()
    for v in values:
        if type(v) is not int or not domain.lo<=v<=domain.hi:raise ValueError('value outside proven domain')
        acc|=(v-domain.lo)<<used;used+=w
        while used>=8:
            out.append(acc&255);acc>>=8;used-=8
    if used:out.append(acc)
    return bytes(out)
def unpack(payload,n,domain):
    if type(n) is not int or n<0:raise ValueError('invalid count')
    w=domain.storage_bits
    if len(payload)!=(w*n+7)//8:raise ValueError('bad length')
    if w==0:return [domain.lo]*n
    mask=(1<<w)-1; acc=used=p=0;out=[]
    for _ in range(n):
        while used<w:acc|=payload[p]<<used;p+=1;used+=8
        v=(acc&mask)+domain.lo;acc>>=w;used-=w
        if v>domain.hi:raise ValueError('invalid code')
        out.append(v)
    if acc:raise ValueError('noncanonical padding')
    return out
def safe_pipeline_bits(b,r):
    # (v XOR c)+b, where inputs <=2^b-1. XOR only changes low b bits.
    # At most one additional 2^b block per iteration. max < (r+1)*2^b.
    if b<0 or r<0:raise ValueError('negative width or rounds')
    return 0 if b==0 else ((r+1)*(1<<b)-1).bit_length()
def execute(a,b,c,r):
    if type(r) is not int or r<0 or any(type(v) is not int or v<0 for v in (a,b,c)):raise ValueError('nonnegative integer inputs required')
    for _ in range(r):a=(a^c)+b
    return a

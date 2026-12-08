"""Emit a shared CPU/CUDA source from a certified, composed integer geometry plan."""
from pathlib import Path

def emit(plan):
 if plan.mode not in ('compose_int','compose_soa') or plan.q is None or len(plan.im)!=1:raise ValueError('certified composed integer plan required')
 bits=plan.q.dtype.itemsize*8;acc=plan.acc;fp=plan.fp;soa=plan.soa
 def literal(v):return f'A({int(v)}LL)'
 def row(r):
  terms=[]
  for x,k in zip(('x','y','z'),r[:3]):
   k=int(k)
   if k==1:terms.append(x)
   elif k==-1:terms.append('-'+x)
   elif k:terms.append(f'({x}*{literal(k)})')
  if r[3]:terms.append(literal(r[3]))
  return '+'.join(terms) or 'A(0)'
 lines='\n'.join(f'  out[3*i+{j}]=F({row(r)})*F({(2.**plan.e).hex()});' for j,r in enumerate(plan.im[0]))
 pos=['i','n+i','2*n+i'] if soa else ['3*i','3*i+1','3*i+2']
 return f'''#include <cstdint>
#include <cstddef>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define UACG_HD __host__ __device__
#else
#define UACG_HD
#endif
using I=int{bits}_t;
using A=int{acc}_t;
using F={'float' if fp==32 else 'double'};
UACG_HD inline void point(const I* in,F* out,size_t n,size_t i) {{
  A x=in[{pos[0]}],y=in[{pos[1]}],z=in[{pos[2]}];
{lines}
}}
extern "C" void uacg_run(const I* in,F* out,size_t n){{for(size_t i=0;i<n;i++)point(in,out,n,i);}}
#ifdef __CUDACC__
extern "C" __global__ void uacg_geometry(const I* in,F* out,size_t n){{
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)point(in,out,n,i);
}}
#endif
'''

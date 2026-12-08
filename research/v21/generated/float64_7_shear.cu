#include <cstdint>
#include <cstddef>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define UACG_HD __host__ __device__
#else
#define UACG_HD
#endif
using I=int8_t;
using A=int32_t;
using F=double;
UACG_HD inline void point(const I* in,F* out,size_t n,size_t i) {
  A x=in[i],y=in[n+i],z=in[2*n+i];
  out[3*i+0]=F((x*A(22LL))+(y*A(14LL))+(z*A(-13LL))+A(-79LL))*F(0x1.0000000000000p-8);
  out[3*i+1]=F((x*A(39LL))+(y*A(25LL))+(z*A(-23LL))+A(-141LL))*F(0x1.0000000000000p-8);
  out[3*i+2]=F((x*A(-52LL))+(y*A(-33LL))+(z*A(31LL))+A(196LL))*F(0x1.0000000000000p-8);
}
extern "C" void uacg_run(const I* in,F* out,size_t n){for(size_t i=0;i<n;i++)point(in,out,n,i);}
#ifdef __CUDACC__
extern "C" __global__ void uacg_geometry(const I* in,F* out,size_t n){
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)point(in,out,n,i);
}
#endif

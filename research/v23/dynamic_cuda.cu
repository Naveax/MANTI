// GPU candidate only: no nvcc or GPU in the test environment. Host orchestration is not included.
// Launch in one stream: mark_joints, mark_groups, dirty_groups (or dense), then copy current matrices to old.
// First frame must use dense. CSR offsets/ids are constructed once; output stays resident.
#include <cuda_runtime.h>
#include <stdint.h>
template<class F> __device__ F add(F,F);
template<> __device__ float add(float a,float b){return __fadd_rn(a,b);}
template<> __device__ double add(double a,double b){return __dadd_rn(a,b);}
template<class F> __device__ F mul(F,F);
template<> __device__ float mul(float a,float b){return __fmul_rn(a,b);}
template<> __device__ double mul(double a,double b){return __dmul_rn(a,b);}
template<class F> __device__ bool same(F,F);
template<> __device__ bool same(float a,float b){return __float_as_uint(a)==__float_as_uint(b);}
template<> __device__ bool same(double a,double b){return __double_as_longlong(a)==__double_as_longlong(b);}
template<class F> __device__ void point(const F* x,F* y,const F* m,const F* w,const uint32_t* j){
 F r[3];for(int k=0;k<4;++k){const F* a=m+12ull*j[k];for(int d=0;d<3;++d){const F* b=a+4*d;F t=mul(add(add(add(mul(x[0],b[0]),mul(x[1],b[1])),mul(x[2],b[2])),b[3]),w[k]);r[d]=k?add(r[d],t):t;}}for(int d=0;d<3;++d)y[d]=r[d];
}
template<class F> __global__ void mark_joints(const F* cur,const F* old,uint8_t* changed,size_t J){size_t j=blockIdx.x*size_t(blockDim.x)+threadIdx.x;if(j<J){bool c=false;for(int k=0;k<12;++k)c|=!same(cur[12*j+k],old[12*j+k]);changed[j]=c;}}
__global__ void mark_groups(const uint8_t* changed,const uint32_t* joints,uint8_t* dirty,size_t G){size_t g=blockIdx.x*size_t(blockDim.x)+threadIdx.x;if(g<G)dirty[g]=changed[joints[4*g]]|changed[joints[4*g+1]]|changed[joints[4*g+2]]|changed[joints[4*g+3]];}
template<class F> __global__ void dense(const F* x,F* y,const F* m,const F* w,const uint32_t* j,const uint32_t* groups,size_t n){size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;if(i<n){size_t g=groups[i];point(x+3*i,y+3*i,m,w+4*g,j+4*g);}}
template<class F> __global__ void dirty_groups(const F* x,F* y,const F* m,const F* w,const uint32_t* j,const uint8_t* dirty,const uint64_t* off,const uint32_t* ids,size_t G){size_t g=blockIdx.x;if(g>=G||!dirty[g])return;for(size_t p=off[g]+threadIdx.x;p<off[g+1];p+=blockDim.x){size_t i=ids[p];point(x+3*i,y+3*i,m,w+4*g,j+4*g);}}
// Explicit instances for compilation with nvcc -O3 --fmad=false --ftz=false -c dynamic_cuda.cu.
#define INST(F) template __global__ void mark_joints<F>(const F*,const F*,uint8_t*,size_t); template __global__ void dense<F>(const F*,F*,const F*,const F*,const uint32_t*,const uint32_t*,size_t); template __global__ void dirty_groups<F>(const F*,F*,const F*,const F*,const uint32_t*,const uint8_t*,const uint64_t*,const uint32_t*,size_t);
INST(float)
INST(double)

// Research-only GPU candidates. Host must validate certificate, sizes and indices.
// Compile with nvcc --fmad=false --ftz=false -arch=sm_86 -c cuda_candidate.cu
#include <stdint.h>
#include <cuda_runtime.h>
#include <stddef.h>
template<class T> __device__ inline void affine(T x,T y,T z,const T* m,T& a,T& b,T& c){a=((x*m[0]+y*m[1])+z*m[2])+m[3];b=((x*m[4]+y*m[5])+z*m[6])+m[7];c=((x*m[8]+y*m[9])+z*m[10])+m[11];}
template<class I,class A,class F> __device__ void grid_body(const I* x,F* y,size_t n,const A* m,F scale){for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x){A a,b,c;affine(A(x[3*i]),A(x[3*i+1]),A(x[3*i+2]),m,a,b,c);y[3*i]=F(a)*scale;y[3*i+1]=F(b)*scale;y[3*i+2]=F(c)*scale;}}
template<class F> __device__ void blend_body(const F* x,F* y,size_t n,const F* m,const uint32_t* group){for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x){F a,b,c;affine(x[3*i],x[3*i+1],x[3*i+2],m+size_t(12)*group[i],a,b,c);y[3*i]=a;y[3*i+1]=b;y[3*i+2]=c;}}
extern "C" __global__ void grid_i8_i32_f32(const int8_t*x,float*y,size_t n,const int32_t*m,float s){grid_body(x,y,n,m,s);}
extern "C" __global__ void grid_i16_i32_f32(const int16_t*x,float*y,size_t n,const int32_t*m,float s){grid_body(x,y,n,m,s);}
extern "C" __global__ void grid_i16_i64_f64(const int16_t*x,double*y,size_t n,const int64_t*m,double s){grid_body(x,y,n,m,s);}
extern "C" __global__ void blend_f32(const float*x,float*y,size_t n,const float*m,const uint32_t*g){blend_body(x,y,n,m,g);}
extern "C" __global__ void blend_f64(const double*x,double*y,size_t n,const double*m,const uint32_t*g){blend_body(x,y,n,m,g);}

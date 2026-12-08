#include <cstdint>
#include <cstddef>
#include <immintrin.h>
#include <algorithm>
#include <limits>
// Trusted contiguous buffers; caller verifies bounds, shapes and CPU flags.
extern "C" int capabilities(){return (__builtin_cpu_supports("avx2")?1:0)|(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vnni")?2:0);}
template<class T> uint64_t native_dot(const T*a,const T*b,size_t k){uint64_t s=0;for(size_t i=0;i<k;i++)s+=uint64_t(a[i])*b[i];return s;}
__attribute__((target("avx2"))) uint64_t avx_dot(const uint16_t*a,const uint16_t*b,size_t k,unsigned chunk){
 size_t i=0;uint64_t s=0;alignas(32) uint32_t v[8];
 while(k-i>=16){__m256i sum=_mm256_setzero_si256();size_t n=std::min<size_t>((k-i)/16,chunk);for(size_t j=0;j<n;j++,i+=16){auto x=_mm256_loadu_si256((const __m256i*)(a+i));auto y=_mm256_loadu_si256((const __m256i*)(b+i));sum=_mm256_add_epi32(sum,_mm256_madd_epi16(x,y));} _mm256_store_si256((__m256i*)v,sum);for(auto x:v)s+=x;}
 for(;i<k;i++)s+=uint64_t(a[i])*b[i];return s;
}
__attribute__((target("avx512f,avx512bw,avx512vnni"))) uint64_t vnni_dot(const uint8_t*a,const uint8_t*b,size_t k,unsigned chunk){
 size_t i=0;uint64_t s=0;alignas(64) uint32_t v[16];
 while(k-i>=64){__m512i sum=_mm512_setzero_si512();size_t n=std::min<size_t>((k-i)/64,chunk);for(size_t j=0;j<n;j++,i+=64){auto x=_mm512_loadu_si512(a+i);auto y=_mm512_loadu_si512(b+i);sum=_mm512_dpbusd_epi32(sum,x,y);} _mm512_store_si512(v,sum);for(auto x:v)s+=x;}
 for(;i<k;i++)s+=uint64_t(a[i])*b[i];return s;
}
extern "C" void matrix(const void*aa,const void*bb,uint64_t*out,size_t m,size_t n,size_t k,int mode,unsigned chunk){
 for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){
 switch(mode){case 0:out[i*n+j]=native_dot((const uint8_t*)aa+i*k,(const uint8_t*)bb+j*k,k);break;case 1:out[i*n+j]=native_dot((const uint16_t*)aa+i*k,(const uint16_t*)bb+j*k,k);break;case 2:out[i*n+j]=native_dot((const uint32_t*)aa+i*k,(const uint32_t*)bb+j*k,k);break;case 3:out[i*n+j]=avx_dot((const uint16_t*)aa+i*k,(const uint16_t*)bb+j*k,k,chunk);break;case 4:out[i*n+j]=vnni_dot((const uint8_t*)aa+i*k,(const uint8_t*)bb+j*k,k,chunk);break;}
 }}
// IEEE operation order preserved; compile with -ffp-contract=off -fno-fast-math.
template<class T>void stages(const T*a,const T*b,const T*c,const T*d,T*t,T*u,T*out,size_t n){for(size_t i=0;i<n;i++)t[i]=a[i]*b[i];for(size_t i=0;i<n;i++)u[i]=t[i]+c[i];for(size_t i=0;i<n;i++)out[i]=u[i]*d[i];}
template<class T>void fused(const T*a,const T*b,const T*c,const T*d,T*out,size_t n){for(size_t i=0;i<n;i++)out[i]=((a[i]*b[i])+c[i])*d[i];}
#define FLOAT_API(T,S) extern "C" void stages##S(const T*a,const T*b,const T*c,const T*d,T*t,T*u,T*out,size_t n){stages(a,b,c,d,t,u,out,n);} extern "C" void fused##S(const T*a,const T*b,const T*c,const T*d,T*out,size_t n){fused(a,b,c,d,out,n);}
FLOAT_API(float,32) FLOAT_API(double,64)

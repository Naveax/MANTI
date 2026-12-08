// Experimental CUDA backend; not compiled or run in the CPU-only research environment.
#include "wide.hpp"
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);}}while(0)
template<int L,int OP> __global__ void eval(const Wide<uint32_t,uint64_t,L>*a,const Wide<uint32_t,uint64_t,L>*b,const unsigned*s,Wide<uint32_t,uint64_t,L>*o,size_t n){using T=Wide<uint32_t,uint64_t,L>;for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x){if constexpr(OP>=8)o[i]=T::div_aligned(a[i],b[i],OP==9);else o[i]=T::eval(a[i],b[i],s[i],OP);}}
template<int L,int OP> void bench(){using T=Wide<uint32_t,uint64_t,L>;const size_t n=32768;std::vector<T>a(n),b(n),o(n),ref(n);std::vector<unsigned>s(n);std::mt19937 rng(991+L+OP);for(size_t i=0;i<n;i++){for(int j=0;j<L;j++){a[i].v[j]=rng();b[i].v[j]=rng();}s[i]=rng()%(L*32+1);ref[i]=T::eval(a[i],b[i],s[i],OP);}T *da,*db,*dout;unsigned*ds;CK(cudaMalloc((void**)&da,n*sizeof(T)));CK(cudaMalloc((void**)&db,n*sizeof(T)));CK(cudaMalloc((void**)&dout,n*sizeof(T)));CK(cudaMalloc((void**)&ds,n*sizeof(unsigned)));CK(cudaMemcpy(da,a.data(),n*sizeof(T),cudaMemcpyHostToDevice));CK(cudaMemcpy(db,b.data(),n*sizeof(T),cudaMemcpyHostToDevice));CK(cudaMemcpy(ds,s.data(),n*sizeof(unsigned),cudaMemcpyHostToDevice));cudaEvent_t start,stop;CK(cudaEventCreate(&start));CK(cudaEventCreate(&stop));for(int block:{64,128,256}){int grid=(n+block-1)/block;eval<L,OP><<<grid,block>>>(da,db,ds,dout,n);CK(cudaGetLastError());CK(cudaDeviceSynchronize());CK(cudaMemcpy(o.data(),dout,n*sizeof(T),cudaMemcpyDeviceToHost));if(memcmp(o.data(),ref.data(),n*sizeof(T))){fprintf(stderr,"Mismatch\n");exit(2);}CK(cudaEventRecord(start));for(int r=0;r<30;r++)eval<L,OP><<<grid,block>>>(da,db,ds,dout,n);CK(cudaGetLastError());CK(cudaEventRecord(stop));CK(cudaEventSynchronize(stop));float ms;CK(cudaEventElapsedTime(&ms,start,stop));printf("%d,%d,%d,%.8f,PASS\n",L*32,OP,block,ms/30);}CK(cudaEventDestroy(start));CK(cudaEventDestroy(stop));CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(dout));CK(cudaFree(ds));}
template<int L> void all(){bench<L,0>();bench<L,1>();bench<L,2>();bench<L,3>();bench<L,4>();bench<L,5>();bench<L,6>();bench<L,7>();bench<L,8>();bench<L,9>();}
int main(){cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));printf("GPU: %s\nbits,op,block,mean_ms,check\n",p.name);all<4>();all<8>();all<16>();all<32>();}

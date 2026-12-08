// CUDA candidate: one uint32 limb per lane, independent groups of power-of-two width.
// Build: nvcc -O3 -arch=sm_86 warp_add.cu -o warp_add
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <random>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#define CK(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
using U=uint32_t;
__global__ void serial(const U*a,const U*b,U*out,U*carry,int count,int n){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;uint64_t c=0;for(int j=0;j<n;j++){uint64_t s=uint64_t(a[id*n+j])+b[id*n+j]+c;out[id*n+j]=U(s);c=s>>32;}carry[id]=U(c);}
__global__ void group(const U*a,const U*b,U*out,U*carry,int count,int n,int w){int tid=blockIdx.x*blockDim.x+threadIdx.x;int lane=tid%w,id=tid/w;bool active=id<count&&lane<n;U x=active?a[id*n+lane]:0,y=active?b[id*n+lane]:0,s=x+y;U g=s<x,p=s==0xffffffffu;
 // All lanes execute every shuffle, including padding and invalid groups.
 for(int d=1;d<w;d*=2){U gl=__shfl_up_sync(0xffffffffu,g,d,w),pl=__shfl_up_sync(0xffffffffu,p,d,w);if(lane>=d){g|=p&gl;p&=pl;}}
 U prev=__shfl_up_sync(0xffffffffu,g,1,w);if(active){out[id*n+lane]=s+(lane?prev:0);if(lane==n-1)carry[id]=g;}}
int main(){try{int count=32771,block=128;std::mt19937 rng(42);cudaEvent_t start,stop;CK(cudaEventCreate(&start));CK(cudaEventCreate(&stop));for(int n=1;n<=32;n++){int w=1;while(w<n)w*=2;size_t bytes=size_t(count)*n*sizeof(U),cb=size_t(count)*sizeof(U);std::vector<U>a(count*n),b(count*n),out(count*n),ref(count*n),c(count),rc(count);for(auto&v:a)v=rng();for(auto&v:b)v=rng();for(int j=0;j<n;j++){a[j]=0xffffffffu;b[j]=j==0?1:0;}for(int i=0;i<count;i++){uint64_t carry=0;for(int j=0;j<n;j++){uint64_t s=uint64_t(a[i*n+j])+b[i*n+j]+carry;ref[i*n+j]=U(s);carry=s>>32;}rc[i]=carry;}
 U *da,*db,*dout,*dc;CK(cudaMalloc(&da,bytes));CK(cudaMalloc(&db,bytes));CK(cudaMalloc(&dout,bytes));CK(cudaMalloc(&dc,cb));CK(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice));CK(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice));
 auto launch=[&](int mode){if(mode==0)serial<<<(count+block-1)/block,block>>>(da,db,dout,dc,count,n);else group<<<(count*w+block-1)/block,block>>>(da,db,dout,dc,count,n,w);CK(cudaGetLastError());};
 std::vector<float> timings[2];for(int mode=0;mode<2;mode++){launch(mode);CK(cudaDeviceSynchronize());CK(cudaMemcpy(out.data(),dout,bytes,cudaMemcpyDeviceToHost));CK(cudaMemcpy(c.data(),dc,cb,cudaMemcpyDeviceToHost));if(out!=ref||c!=rc)throw std::runtime_error("mismatch");}
 for(int r=0;r<9;r++)for(int j=0;j<2;j++){int mode=(r+j)%2;CK(cudaEventRecord(start));for(int i=0;i<30;i++)launch(mode);CK(cudaEventRecord(stop));CK(cudaEventSynchronize(stop));float ms;CK(cudaEventElapsedTime(&ms,start,stop));timings[mode].push_back(ms/30);}
 for(auto&v:timings)std::sort(v.begin(),v.end());std::cout<<n<<","<<w<<","<<timings[0][4]<<","<<timings[1][4]<<",PASS\n";CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(dout));CK(cudaFree(dc));}CK(cudaEventDestroy(start));CK(cudaEventDestroy(stop));return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

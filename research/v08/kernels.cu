typedef unsigned int U;
extern "C" {
__constant__ U factors[256];
__device__ __forceinline__ U calc(U x,U y,unsigned char k){
    switch(k){case 0:return (x*3u+y)*36u;case 1:return ((x*7u+5u)*x+3u)*x+y;case 2:return (x^y)*2654435761u;default:return (x>>5)+(y<<3);}
}
__global__ void dense(const U*x,const U*y,const unsigned char*k,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=calc(x[i],y[i],k[i]);}
__global__ void grid_stride(const U*x,const U*y,const unsigned char*k,U*out,int n){for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)out[i]=calc(x[i],y[i],k[i]);}
__global__ void sparse(const U*x,const U*y,const unsigned char*k,U*out,const int*ids,int m){int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<m){int i=ids[j];out[i]=calc(x[i],y[i],k[i]);}}
__global__ void stage1(const U*x,const U*y,U*tmp,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)tmp[i]=x[i]*3u+y[i];}
__global__ void stage2(const U*tmp,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=tmp[i]*36u;}
__global__ void fused(const U*x,const U*y,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=(x[i]*3u+y[i])*36u;}
__global__ void stencil_global(const U*x,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=x[i?i-1:n-1]+3u*x[i]+x[i+1==n?0:i+1];}
__global__ void stencil_shared(const U*x,U*out,int n){extern __shared__ U s[];int i=blockIdx.x*blockDim.x+threadIdx.x;int t=threadIdx.x;int j=i%n;s[t+1]=x[j];if(t==0)s[0]=x[j?j-1:n-1];if(t==blockDim.x-1)s[t+2]=x[(j+1)%n];__syncthreads();if(i<n)out[i]=s[t]+3u*s[t+1]+s[t+2];}
__global__ void lut_global(const U*x,const U*lut,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=lut[x[i]&255u];}
__global__ void lut_constant(const U*x,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=factors[x[i]&255u];}
__global__ void decode(const U*pred,const U*res,U*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=pred[i]^res[i];}
}

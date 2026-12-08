#include <cstdint>
#include <cstddef>
extern "C" void wide_matrix(const uint32_t*a,const uint32_t*b,uint64_t*out,size_t m,size_t n,size_t k){
 for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){
  unsigned __int128 sum=0;for(size_t h=0;h<k;h++)sum+=(uint64_t)a[i*k+h]*b[j*k+h];
  out[2*(i*n+j)]=(uint64_t)sum;out[2*(i*n+j)+1]=(uint64_t)(sum>>64);
 }
}

#include <gmp.h>
#include <cstdint>
#include <vector>
#include <algorithm>
static_assert(GMP_NUMB_BITS==64 && sizeof(mp_limb_t)==8);
using W=mp_limb_t; using D=unsigned __int128;
// canonical disjoint buffers, ceil(bits/64) limbs; results modulo 2^bits
extern "C" int run(unsigned bits,int route,int op,const W*a,const W*b,W*out,size_t count){
 if(!bits||bits>131072||route<0||route>2||op<0||op>3||(route==2&&op!=2))return 0;
 size_t n=(bits+63)/64; W mask=bits%64?(W(1)<<(bits%64))-1:~W(0);
 std::vector<W> scratch(op==2&&route!=0?2*n:0);
 for(size_t k=0;k<count;k++,a+=n,b+=n,out+=n){
 if(op==0){if(route==1)mpn_add_n(out,a,b,n);else{D c=0;for(size_t i=0;i<n;i++){D z=D(a[i])+b[i]+c;out[i]=W(z);c=z>>64;}}}
 else if(op==3){if(route==1)mpn_sub_n(out,a,b,n);else{W c=0;for(size_t i=0;i<n;i++){W t=a[i]-b[i];out[i]=t-c;c=(a[i]<b[i])|(t<c);}}}
 else if(op==1){if(route==1)mpn_xor_n(out,a,b,n);else for(size_t i=0;i<n;i++)out[i]=a[i]^b[i];}
 else if(route==0){std::fill_n(out,n,0);for(size_t i=0;i<n;i++){D c=0;for(size_t j=0;j<n-i;j++){D t=D(a[i])*b[j]+out[i+j]+c;out[i+j]=W(t);c=t>>64;}}}
 else if(route==1){mpn_mul_n(scratch.data(),a,b,n);std::copy_n(scratch.data(),n,out);}
 else{size_t na=n,nb=n;while(na&&a[na-1]==0)--na;while(nb&&b[nb-1]==0)--nb;if(!na||!nb)std::fill_n(out,n,0);else{if(na>=nb)mpn_mul(scratch.data(),a,na,b,nb);else mpn_mul(scratch.data(),b,nb,a,na);size_t used=std::min(n,na+nb);std::copy_n(scratch.data(),used,out);std::fill(out+used,out+n,0);}}
 out[n-1]&=mask;
 }return 1;
}
// Full exact product with separate compact input/output widths.
// Both operands have n canonical limbs. Output uses 2*n limbs; no truncation.
extern "C" int compact_mul(unsigned n,const W*a,const W*b,W*out,size_t count){
 if(!n||n>1024)return 0;
 for(size_t k=0;k<count;k++,a+=n,b+=n,out+=2*n)mpn_mul_n(out,a,b,n);
 return 1;
}

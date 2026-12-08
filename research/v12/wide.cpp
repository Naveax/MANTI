#include "wide.hpp"
#include <cstring>
#include <cstddef>
#include <boost/multiprecision/cpp_int.hpp>
using namespace boost::multiprecision;
template<int B, class W,class D,int OP, bool ALIGNED=false> void batch(const uint64_t*a,const uint64_t*b,const uint32_t*s,uint64_t*out,size_t n){using T=Wide<W,D,B/(8*sizeof(W))>;for(size_t i=0;i<n;i++){T x,y;memcpy(x.v,a+i*(B/64),B/8);memcpy(y.v,b+i*(B/64),B/8);T z; if constexpr(ALIGNED && OP>=8)z=T::div_aligned(x,y,OP==9);else z=T::eval(x,y,s[i],OP);memcpy(out+i*(B/64),z.v,B/8);}}
template<int B,int OP> void boostbatch(const uint64_t*a,const uint64_t*b,const uint32_t*s,uint64_t*out,size_t n){using T=number<cpp_int_backend<B,B,unsigned_magnitude,unchecked,void>,et_off>;for(size_t i=0;i<n;i++){T x=0,y=0,z=0;import_bits(x,a+i*(B/64),a+(i+1)*(B/64),64,false);import_bits(y,b+i*(B/64),b+(i+1)*(B/64),64,false);if constexpr(OP==0)z=x+y;else if constexpr(OP==1)z=x-y;else if constexpr(OP==2)z=x*y;else if constexpr(OP==3)z=x^y;else if constexpr(OP==4)z=x&y;else if constexpr(OP==5)z=x|y;else if constexpr(OP==6)z=s[i]>=B?T(0):T(x<<s[i]);else if constexpr(OP==7)z=s[i]>=B?T(0):T(x>>s[i]);else if constexpr(OP==8){if(y!=0)z=x/y;}else if constexpr(OP==9){if(y!=0)z=x%y;}auto p=out+i*(B/64);std::memset(p,0,B/8);export_bits(z,p,64,false);}}
template<int B,int OP> void route(int impl,const uint64_t*a,const uint64_t*b,const uint32_t*s,uint64_t*out,size_t n){if(impl==0)batch<B,uint32_t,uint64_t,OP>(a,b,s,out,n);else if(impl==1)batch<B,uint64_t,__uint128_t,OP>(a,b,s,out,n);else if(impl==2)boostbatch<B,OP>(a,b,s,out,n);else batch<B,uint64_t,__uint128_t,OP,true>(a,b,s,out,n);}
template<int B> void ops(int impl,int op,const uint64_t*a,const uint64_t*b,const uint32_t*s,uint64_t*out,size_t n){switch(op){
#define CASE(i) case i:route<B,i>(impl,a,b,s,out,n);break;
CASE(0) CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(9)
#undef CASE
}}
extern "C" int run(int bits,int impl,int op,const uint64_t*a,const uint64_t*b,const uint32_t*s,uint64_t*out,size_t n){if(impl<0||impl>3||op<0||op>9||!a||!b||!s||!out)return 0;switch(bits){case 128:ops<128>(impl,op,a,b,s,out,n);break;case 256:ops<256>(impl,op,a,b,s,out,n);break;case 512:ops<512>(impl,op,a,b,s,out,n);break;case 1024:ops<1024>(impl,op,a,b,s,out,n);break;default:return 0;}return 1;}

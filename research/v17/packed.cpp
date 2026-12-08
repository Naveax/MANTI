#include <cstdint>
#include <cstddef>
using U=uint64_t; using Z=size_t;
static U low(unsigned w){return w==64?~U(0):(U(1)<<w)-1;}
static U ones(unsigned w){U r=0;for(unsigned j=0;j<64/w;j++)r|=U(1)<<(j*w);return r;}
// Caller proves all intermediate lane values fit and unused lanes are zero.
extern "C" void chain(const U*a,const U*b,U*out,Z n,unsigned w,unsigned rounds){
 U keep=ones(w)*low(w-1);
 for(Z i=0;i<n;i++){U v=a[i];if(rounds==8){for(unsigned j=0;j<8;j++)v=((v*3+b[i])>>1)&keep;}else for(unsigned j=0;j<rounds;j++)v=((v*3+b[i])>>1)&keep;out[i]=v;}
}
template<unsigned R,class T> void ncf(const T*a,const T*b,T*out,Z n,unsigned r){for(Z i=0;i<n;i++){T v=a[i];for(unsigned j=0;j<(R?R:r);j++)v=T((v*3+b[i])>>1);out[i]=v;}}
template<class T> void nc(const T*a,const T*b,T*out,Z n,unsigned r){if(r==1)ncf<1>(a,b,out,n,r);else if(r==8)ncf<8>(a,b,out,n,r);else ncf<0>(a,b,out,n,r);}
extern "C" void native_chain(const void*a,const void*b,void*out,Z n,unsigned r,unsigned size){
 #define CASE(N,T) case N:nc((const T*)a,(const T*)b,(T*)out,n,r);break;
 switch(size){CASE(1,uint8_t) CASE(2,uint16_t) CASE(4,uint32_t) CASE(8,uint64_t)}
 #undef CASE
}
extern "C" void pack(const U*a,U*out,Z n,unsigned w){Z p=0;for(Z i=0;i<n;){U v=0;for(unsigned j=0;j<64/w&&i<n;j++,i++)v|=a[i]<<(j*w);out[p++]=v;}}
extern "C" void unpack(const U*a,U*out,Z n,unsigned w){Z p=0;for(Z i=0;i<n;){U v=a[p++];for(unsigned j=0;j<64/w&&i<n;j++,i++)out[i]=(v>>(j*w))&low(w);}}
extern "C" void multiply(const U*a,const U*b,U*out,Z n,unsigned w,unsigned bb){U o=ones(w),m=low(w);for(Z i=0;i<n;i++){U r=0;for(unsigned j=0;j<bb;j++){U select=((b[i]>>j)&o)*m;r+=(a[i]&select)<<j;}out[i]=r;}}
// Each lane needs one guard bit; denominator nonzero in every live lane.
extern "C" void divide(const U*a,const U*b,U*q,U*rem,Z n,unsigned w,unsigned ab){U o=ones(w),h=o<<(w-1),m=low(w-1);for(Z i=0;i<n;i++){U r=0,z=0;for(unsigned j=ab;j-->0;){r=(r<<1)|((a[i]>>j)&o);U d=(r|h)-b[i];U flags=(d&h)>>(w-1);U select=flags*m;r=(r&~select)|(d&select);z|=flags<<j;}q[i]=z;rem[i]=r;}}
extern "C" void native_mul(const U*a,const U*b,U*out,Z n){for(Z i=0;i<n;i++)out[i]=a[i]*b[i];}
extern "C" void native_div(const U*a,const U*b,U*q,U*r,Z n){for(Z i=0;i<n;i++){q[i]=a[i]/b[i];r[i]=a[i]%b[i];}}
// Stronger baselines: use smallest fitting unsigned input/output storage.
template<class T,class O> void nm(const T*a,const T*b,O*out,Z n){for(Z i=0;i<n;i++)out[i]=O(a[i])*O(b[i]);}
template<class T> void nd(const T*a,const T*b,T*q,T*r,Z n){for(Z i=0;i<n;i++){q[i]=a[i]/b[i];r[i]=a[i]%b[i];}}
extern "C" void narrow_mul(const void*a,const void*b,void*out,Z n,unsigned bits){if(bits<=4)nm((const uint8_t*)a,(const uint8_t*)b,(uint8_t*)out,n);else if(bits<=8)nm((const uint8_t*)a,(const uint8_t*)b,(uint16_t*)out,n);else if(bits<=16)nm((const uint16_t*)a,(const uint16_t*)b,(uint32_t*)out,n);else nm((const uint32_t*)a,(const uint32_t*)b,(uint64_t*)out,n);}
extern "C" void narrow_div(const void*a,const void*b,void*q,void*r,Z n,unsigned bits){if(bits<=8)nd((const uint8_t*)a,(const uint8_t*)b,(uint8_t*)q,(uint8_t*)r,n);else if(bits<=16)nd((const uint16_t*)a,(const uint16_t*)b,(uint16_t*)q,(uint16_t*)r,n);else nd((const uint32_t*)a,(const uint32_t*)b,(uint32_t*)q,(uint32_t*)r,n);}

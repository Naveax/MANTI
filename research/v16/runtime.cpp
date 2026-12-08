#include <cstdint>
#include <cstddef>
#include <cstring>
using W=uint64_t; using Z=size_t;
template<class I,class O> void native(const I*a,const I*b,const I*c,O*out,Z n,unsigned r){for(Z i=0;i<n;i++){O v=a[i];for(unsigned j=0;j<r;j++)v=O((v^O(c[i]))+O(b[i]));out[i]=v;}}
template<class I> void pack(const I*a,W*out,Z n,unsigned w){unsigned k=64/w;Z p=0;for(Z i=0;i<n;){W v=0;for(unsigned j=0;j<k&&i<n;j++,i++)v|=W(a[i])<<(j*w);out[p++]=v;}}
template<class O> void unpack(const W*a,O*out,Z n,unsigned w){unsigned k=64/w;W mask=w==64?~W(0):(W(1)<<w)-1;Z p=0;for(Z i=0;i<n;){W v=a[p++];for(unsigned j=0;j<k&&i<n;j++,i++)out[i]=O((v>>(j*w))&mask);}}
extern "C" void lane_run(const W*a,const W*b,const W*c,W*out,Z n,unsigned r){native(a,b,c,out,n,r);}
#define DISPATCH(T,sz,call) switch(sz){case 1:{using T=uint8_t;call;break;}case 2:{using T=uint16_t;call;break;}case 4:{using T=uint32_t;call;break;}case 8:{using T=uint64_t;call;break;}default:break;}
template<class I> void native_out(const void*a,const void*b,const void*c,void*out,Z n,unsigned r,unsigned os){DISPATCH(O,os,native((const I*)a,(const I*)b,(const I*)c,(O*)out,n,r))}
extern "C" void native_run(const void*a,const void*b,const void*c,void*out,Z n,unsigned r,unsigned is,unsigned os){DISPATCH(I,is,native_out<I>(a,b,c,out,n,r,os))}
extern "C" void lane_pack(const void*a,W*out,Z n,unsigned w,unsigned is){if(!w||w>64)return;DISPATCH(I,is,pack((const I*)a,out,n,w))}
extern "C" void lane_unpack(const W*a,void*out,Z n,unsigned w,unsigned os){if(!w||w>64)return;DISPATCH(O,os,unpack(a,(O*)out,n,w))}
// Trusted buffers only: caller proves width and size. Every packed lane is independent
// if each intermediate result is below 2^w. All inputs are unsigned.
template<unsigned R,class I,class O> void fixed(const I*a,const I*b,const I*c,O*out,Z n){for(Z i=0;i<n;i++){O v=a[i];for(unsigned j=0;j<R;j++)v=O((v^O(c[i]))+O(b[i]));out[i]=v;}}
template<class I,class O> void fixed_select(const I*a,const I*b,const I*c,O*out,Z n,unsigned r){if(r==1)fixed<1>(a,b,c,out,n);else if(r==8)fixed<8>(a,b,c,out,n);else native(a,b,c,out,n,r);}
template<class I> void fixed_out(const void*a,const void*b,const void*c,void*out,Z n,unsigned r,unsigned os){DISPATCH(O,os,fixed_select((const I*)a,(const I*)b,(const I*)c,(O*)out,n,r))}
extern "C" void native_fixed(const void*a,const void*b,const void*c,void*out,Z n,unsigned r,unsigned is,unsigned os){DISPATCH(I,is,fixed_out<I>(a,b,c,out,n,r,os))}
extern "C" void lane_fixed(const W*a,const W*b,const W*c,W*out,Z n,unsigned r){fixed_select(a,b,c,out,n,r);}
extern "C" void lane_e2e(const void*a,const void*b,const void*c,void*out,W*pa,W*pb,W*pc,W*po,Z n,unsigned r,unsigned w,unsigned is,unsigned os){lane_pack(a,pa,n,w,is);lane_pack(b,pb,n,w,is);lane_pack(c,pc,n,w,is);lane_fixed(pa,pb,pc,po,(n+64/w-1)/(64/w),r);lane_unpack(po,out,n,w,os);}

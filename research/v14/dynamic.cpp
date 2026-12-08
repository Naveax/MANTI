#include <cstdint>
#include <cstddef>
#include <cstring>
#include <algorithm>
#include <limits>
using U=uint32_t; using W=uint64_t; using Z=size_t;
static unsigned width(U v){return v?32-__builtin_clz(v):0;}
static W mask(unsigned b){return b==64?~W(0):((W(1)<<b)-1);}
static Z bytes(Z n,unsigned b){return (n*b+7)/8;}
static void pack(const U*x,Z n,unsigned b,U base,uint8_t*out){
 if(b==0)return;
 if(b==32 && base==0){std::memcpy(out,x,n*4);return;}
 if(b==4){Z i=0;for(;i+1<n;i+=2)out[i/2]=uint8_t((x[i]-base)|((x[i+1]-base)<<4));if(i<n)out[i/2]=uint8_t(x[i]-base);return;}
 if(b==8){for(Z i=0;i<n;i++)out[i]=uint8_t(x[i]-base);return;}
 if(b==16){for(Z i=0;i<n;i++){U v=x[i]-base;out[2*i]=uint8_t(v);out[2*i+1]=uint8_t(v>>8);}return;}
 W acc=0;unsigned k=0;Z p=0;
 for(Z i=0;i<n;i++){acc|=W(x[i]-base)<<k;k+=b;while(k>=8){out[p++]=uint8_t(acc);acc>>=8;k-=8;}}
 if(k)out[p]=uint8_t(acc);
}
static bool unpack(const uint8_t*in,Z n,unsigned b,U base,U*out){
 if(b==0){std::fill(out,out+n,base);return true;}
 if(b==32 && base==0){std::memcpy(out,in,n*4);return true;}
 if(W(base)+mask(b)<=UINT32_MAX){
  if(b==4){Z i=0;for(;i+1<n;i+=2){uint8_t v=in[i/2];out[i]=base+(v&15);out[i+1]=base+(v>>4);}if(i<n){uint8_t v=in[i/2];if(v>>4)return false;out[i]=base+v;}return true;}
  if(b==8){for(Z i=0;i<n;i++)out[i]=base+in[i];return true;}
  if(b==16){for(Z i=0;i<n;i++)out[i]=base+U(in[2*i])+(U(in[2*i+1])<<8);return true;}
 }
 W acc=0;unsigned k=0;Z p=0;W m=mask(b);
 for(Z i=0;i<n;i++){while(k<b){acc|=W(in[p++])<<k;k+=8;}W v=(acc&m)+base;if(v>UINT32_MAX)return false;out[i]=U(v);acc>>=b;k-=b;}
 return acc==0;
}
extern "C" Z encode(const U*x,Z n,Z block,uint8_t*out,Z cap,int usebase){
 if(!block||n>SIZE_MAX/32)return SIZE_MAX;Z pos=0;
 for(Z i=0;i<n;){Z len=std::min(block,n-i);U lo=usebase?x[i]:0,hi=x[i];for(Z j=0;j<len;j++){if(usebase)lo=std::min(lo,x[i+j]);hi=std::max(hi,x[i+j]);}unsigned b=width(hi-lo);Z need=bytes(len,b);if(cap-pos<5||cap-pos-5<need)return SIZE_MAX;for(unsigned j=0;j<4;j++)out[pos+j]=uint8_t(lo>>(j*8));out[pos+4]=uint8_t(b);pack(x+i,len,b,lo,out+pos+5);pos+=5+need;i+=len;}
 return pos;
}
extern "C" int decode(const uint8_t*in,Z size,Z n,Z block,U*out){
 if(!block||n>SIZE_MAX/32)return 0;Z pos=0;
 for(Z i=0;i<n;){Z len=std::min(block,n-i);if(size-pos<5)return 0;U base=0;for(unsigned j=0;j<4;j++)base|=U(in[pos+j])<<(8*j);unsigned b=in[pos+4];if(b>32)return 0;Z need=bytes(len,b);if(size-pos-5<need)return 0;if(!unpack(in+pos+5,len,b,base,out+i))return 0;pos+=5+need;i+=len;}
 return pos==size;
}
extern "C" int pack_lanes(const U*x,Z n,unsigned b,W*out){
 if(!b||b>32)return 0;unsigned lane=b+1, count=64/lane; W m=mask(b); Z k=0;
 for(Z i=0;i<n;){W word=0;for(unsigned j=0;j<count&&i<n;j++,i++){if(x[i]>m)return 0;word|=W(x[i])<<(j*lane);}out[k++]=word;}return 1;
}
extern "C" int unpack_lanes(const W*x,Z n,unsigned b,W*out){
 if(!b||b>32)return 0;unsigned lane=b+1,count=64/lane;W m=mask(lane);Z k=0;
 for(Z i=0;i<n;){W word=x[k++];for(unsigned j=0;j<count&&i<n;j++,i++)out[i]=(word>>(j*lane))&m;}return 1;
}
extern "C" void packed_op(const W*a,const W*b,W*out,Z n,int op){if(op==0)for(Z i=0;i<n;i++)out[i]=a[i]+b[i];else for(Z i=0;i<n;i++)out[i]=a[i]^b[i];}
extern "C" void raw_op(const U*a,const U*b,W*out,Z n,int op){if(op==0)for(Z i=0;i<n;i++)out[i]=W(a[i])+b[i];else for(Z i=0;i<n;i++)out[i]=a[i]^b[i];}
template<class T,class O> static void typed(const T*a,const T*b,O*out,Z n,int op){if(op==0)for(Z i=0;i<n;i++)out[i]=O(a[i])+O(b[i]);else for(Z i=0;i<n;i++)out[i]=O(a[i]^b[i]);}
extern "C" int typed_op(const void*a,const void*b,void*out,Z n,unsigned bits,int op){
 if(!bits||bits>32)return 0;
 if(bits<=8){if(bits==8&&op==0)typed((const uint8_t*)a,(const uint8_t*)b,(uint16_t*)out,n,op);else typed((const uint8_t*)a,(const uint8_t*)b,(uint8_t*)out,n,op);}
 else if(bits<=16){if(bits==16&&op==0)typed((const uint16_t*)a,(const uint16_t*)b,(uint32_t*)out,n,op);else typed((const uint16_t*)a,(const uint16_t*)b,(uint16_t*)out,n,op);}
 else {if(bits==32&&op==0)typed((const U*)a,(const U*)b,(W*)out,n,op);else typed((const U*)a,(const U*)b,(U*)out,n,op);}
 return 1;
}
// repeated accumulation with a fixed lane capacity; caller proves sum <= mask(lane).
extern "C" void packed_chain(const W*a,const W*b,W*out,Z n,unsigned steps){for(Z i=0;i<n;i++){W v=a[i];for(unsigned j=0;j<steps;j++)v+=b[i];out[i]=v;}}

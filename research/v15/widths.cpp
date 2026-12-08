#include <cstdint>
#include <cstddef>
#include <cstring>
#include <algorithm>
using U=uint16_t; using W=uint64_t; using X=__uint128_t; using Z=size_t;
template<unsigned B> void pack(const U* a, Z n,uint8_t* o){
 if constexpr(B==16){std::memcpy(o,a,n*2);return;}
 if constexpr(B==8){for(Z i=0;i<n;++i)o[i]=uint8_t(a[i]);return;}
 Z i=0; for(;i+8<=n;i+=8,o+=B){X w=0;for(unsigned j=0;j<8;++j)w|=X(a[i+j])<<(j*B);std::memcpy(o,&w,B);}
 if(i<n){X w=0; for(Z j=0;j<n-i;++j)w|=X(a[i+j])<<(j*B);std::memcpy(o,&w,((n-i)*B+7)/8);}
}
template<unsigned B> void unpack(const uint8_t* a,Z n,U* o){
 if constexpr(B==16){std::memcpy(o,a,n*2);return;}
 if constexpr(B==8){for(Z i=0;i<n;++i)o[i]=a[i];return;}
 constexpr X mask=(X(1)<<B)-1;Z i=0;for(;i+8<=n;i+=8,a+=B){X w=0;std::memcpy(&w,a,B);for(unsigned j=0;j<8;++j)o[i+j]=U((w>>(j*B))&mask);}
 if(i<n){X w=0;std::memcpy(&w,a,((n-i)*B+7)/8);for(Z j=0;j<n-i;++j)o[i+j]=U((w>>(j*B))&mask);}
}
#define WIDTHS(F) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) F(16)
extern "C" int encode(const U*a,Z n,unsigned b,uint8_t*o){switch(b){
#define CASE(B) case B: pack<B>(a,n,o);return 1;
 WIDTHS(CASE)
#undef CASE
 default:return 0;}}
extern "C" int decode(const uint8_t*a,Z n,unsigned b,U*o){switch(b){
#define CASE(B) case B: unpack<B>(a,n,o);return 1;
 WIDTHS(CASE)
#undef CASE
 default:return 0;}}
extern "C" int lanes(const U*a,Z n,unsigned b,W*o){if(b<5||b>17)return 0;unsigned k=64/b;Z p=0;for(Z i=0;i<n;){W w=0;for(unsigned j=0;j<k&&i<n;++j,++i)w|=W(a[i])<<(j*b);o[p++]=w;}return 1;}
extern "C" int unlanes(const W*a,Z n,unsigned b,uint32_t*o){if(b<5||b>17)return 0;unsigned k=64/b;W mask=(W(1)<<b)-1;Z p=0;for(Z i=0;i<n;){W w=a[p++];for(unsigned j=0;j<k&&i<n;++j,++i)o[i]=uint32_t((w>>(j*b))&mask);}return 1;}
extern "C" void add(const W*a,const W*b,W*o,Z n){for(Z i=0;i<n;++i)o[i]=a[i]+b[i];}
template<class T,class R> void native(const T*a,const T*b,R*o,Z n){for(Z i=0;i<n;++i)o[i]=R(a[i])+R(b[i]);}
extern "C" void nativeadd(const void*a,const void*b,void*o,Z n,unsigned bits){if(bits<8)native((const uint8_t*)a,(const uint8_t*)b,(uint8_t*)o,n);else if(bits==8)native((const uint8_t*)a,(const uint8_t*)b,(uint16_t*)o,n);else if(bits<16)native((const U*)a,(const U*)b,(U*)o,n);else native((const U*)a,(const U*)b,(uint32_t*)o,n);}
#include <immintrin.h>
template<unsigned B> void unpack_avx(const uint8_t* a,Z n,U* o){
 if constexpr(B==8||B==16){unpack<B>(a,n,o);return;}
 alignas(32) uint8_t sh[32];alignas(32) uint32_t shifts[8];
 for(unsigned j=0;j<8;++j){unsigned p=j*B/8; shifts[j]=j*B%8;for(unsigned k=0;k<4;++k)sh[4*j+k]=p+k<B?uint8_t(p+k):uint8_t(0x80);}
 auto mask=_mm256_load_si256((const __m256i*)sh);auto sv=_mm256_load_si256((const __m256i*)shifts);auto bits=_mm256_set1_epi32((1u<<B)-1); Z i=0;
 // Only load when 16 bytes remain; remainder uses exact-size scalar loads.
 for(;i+8<=n && ((n-i)*B+7)/8>=16;i+=8,a+=B){auto v=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)a));auto t=_mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(v,mask),sv),bits);auto packed=_mm_packus_epi32(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));_mm_storeu_si128((__m128i*)(o+i),packed);}
 unpack<B>(a,n-i,o+i);
}
extern "C" int decode_avx(const uint8_t*a,Z n,unsigned b,U*o){switch(b){
#define CASE(B) case B: unpack_avx<B>(a,n,o);return 1;
 WIDTHS(CASE)
#undef CASE
 default:return 0;}}

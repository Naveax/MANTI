#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <immintrin.h>
#include <limits>
namespace lanes37 {
using W=uint64_t;using U=__uint128_t;
inline W mask(unsigned w){return w==64?~W(0):w?(W(1)<<w)-1:0;}
inline unsigned bits(W x){return x?64-__builtin_clzll(x):0;}
// Guarded, word-aligned lanes; the public packer validates every value.
struct Packed{size_t n;unsigned width;W maximum;std::vector<W> words;};
inline Packed pack(const std::vector<W>&x,unsigned w){if(!w||w>64)throw std::invalid_argument("width");size_t lanes=64/w;Packed p{x.size(),w,0,std::vector<W>(x.size()/lanes+(x.size()%lanes!=0))};for(size_t i=0;i<x.size();++i){if(x[i]>mask(w))throw std::invalid_argument("range");p.maximum=std::max(p.maximum,x[i]);p.words[i/lanes]|=x[i]<<((i%lanes)*w);}return p;}
inline W get(const Packed&p,size_t i){if(i>=p.n)throw std::out_of_range("index");size_t lanes=64/p.width;return (p.words[i/lanes]>>((i%lanes)*p.width))&mask(p.width);}
// Internal kernel: layout and bound verified by Plan. No carries cross lanes.
inline void affine_scalar(W*o,const W*a,const W*b,size_t n,W k){for(size_t i=0;i<n;++i)o[i]=a[i]*k+b[i];}
inline void affine_avx2(W*o,const W*a,const W*b,size_t n,W k){size_t i=0;auto kk=_mm256_set1_epi64x(k);for(;i+4<=n;i+=4){auto x=_mm256_loadu_si256((const __m256i*)(a+i));auto y=_mm256_loadu_si256((const __m256i*)(b+i)); // 64-bit modular multiplication using low and cross 32-bit products.
 auto lo=_mm256_mul_epu32(x,kk);auto c1=_mm256_mul_epu32(_mm256_srli_epi64(x,32),kk);auto c2=_mm256_mul_epu32(x,_mm256_srli_epi64(kk,32));auto z=_mm256_add_epi64(lo,_mm256_slli_epi64(_mm256_add_epi64(c1,c2),32));if(k==1)z=x;_mm256_storeu_si256((__m256i*)(o+i),_mm256_add_epi64(z,y));}for(;i<n;++i)o[i]=a[i]*k+b[i];}
inline void affine(Packed&o,const Packed&a,const Packed&b,W k,bool simd){if(a.n!=b.n||a.width!=b.width||o.n!=a.n||o.width!=a.width||a.words.size()!=b.words.size()||o.words.size()!=a.words.size())throw std::invalid_argument("layout");U bound=U(a.maximum)*k+b.maximum;if(bound>mask(a.width))throw std::overflow_error("lane carry");if(simd)affine_avx2(o.words.data(),a.words.data(),b.words.data(),a.words.size(),k);else affine_scalar(o.words.data(),a.words.data(),b.words.data(),a.words.size(),k);o.maximum=W(bound);}
}

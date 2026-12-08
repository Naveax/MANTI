#pragma once
#include "../v66/exact_dag.hpp"
#include <array>
#include <cstdint>
#include <climits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI69_X86 1
#else
#define MANTI69_X86 0
#endif
namespace manti::dag69 {
using dag66::Q;using dag66::Op;using I=std::int64_t;
using Lanes=std::array<I,8>;
enum class Mode {gmp,native4,native8,avx2,avx512};
inline bool avx2_available()noexcept{
#if MANTI69_X86
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
inline bool avx512_available()noexcept{
#if MANTI69_X86
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}
inline bool scalar(Op op,I a,I b,I& out)noexcept{
    constexpr I lo=INT64_MIN,hi=INT64_MAX;
    switch(op){
    case Op::add:if((b>0&&a>hi-b)||(b<0&&a<lo-b))return false;out=a+b;return true;
    case Op::sub:if((b>0&&a<lo+b)||(b<0&&a>hi+b))return false;out=a-b;return true;
    case Op::mul:
        if(a>0?(b>0?a>hi/b:b<lo/a):a<0?(b>0?a<lo/b:b<0&&a<hi/b):false)return false;
        out=a*b;return true;
    case Op::div:if(!b||(a==lo&&b==-1)||a%b)return false;out=a/b;return true;
    default:return false;
    }
}
struct Mask {unsigned valid=0;bool vectorized=false;};
inline Mask scalar_block(Op op,const Lanes& a,const Lanes& b,Lanes& out,unsigned width)noexcept{
    Mask m;for(unsigned i=0;i<width;++i){I v=0;if(scalar(op,a[i],b[i],v))m.valid|=1u<<i;out[i]=v;}return m;
}
#if MANTI69_X86
__attribute__((target("avx2"))) inline Mask avx2_block(Op op,const Lanes& a,const Lanes& b,Lanes& out)noexcept{
    auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.data())),y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data()));__m256i z,overflow;
    if(op==Op::add){z=_mm256_add_epi64(x,y);overflow=_mm256_and_si256(_mm256_xor_si256(x,z),_mm256_xor_si256(y,z));}
    else if(op==Op::sub){z=_mm256_sub_epi64(x,y);overflow=_mm256_and_si256(_mm256_xor_si256(x,y),_mm256_xor_si256(x,z));}
    else if(op==Op::mul){
        for(unsigned i=0;i<4;++i)if(a[i]<INT32_MIN||a[i]>INT32_MAX||b[i]<INT32_MIN||b[i]>INT32_MAX)return scalar_block(op,a,b,out,4);
        z=_mm256_mul_epi32(x,y);overflow=_mm256_setzero_si256();
    }else return scalar_block(op,a,b,out,4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.data()),z);
    return {15u&~static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(overflow))),true};
}
__attribute__((target("avx512f"))) inline Mask avx512_block(Op op,const Lanes& a,const Lanes& b,Lanes& out)noexcept{
    auto x=_mm512_loadu_si512(a.data()),y=_mm512_loadu_si512(b.data());__m512i z,overflow;
    if(op==Op::add){z=_mm512_add_epi64(x,y);overflow=_mm512_and_si512(_mm512_xor_si512(x,z),_mm512_xor_si512(y,z));}
    else if(op==Op::sub){z=_mm512_sub_epi64(x,y);overflow=_mm512_and_si512(_mm512_xor_si512(x,y),_mm512_xor_si512(x,z));}
    else if(op==Op::mul){
        for(unsigned i=0;i<8;++i)if(a[i]<INT32_MIN||a[i]>INT32_MAX||b[i]<INT32_MIN||b[i]>INT32_MAX)return scalar_block(op,a,b,out,8);
        z=_mm512_maskz_mul_epi32(0xff,x,y);overflow=_mm512_setzero_si512();
    }else return scalar_block(op,a,b,out,8);
    _mm512_storeu_si512(out.data(),z);
    return {255u&~static_cast<unsigned>(_mm512_cmp_epi64_mask(overflow,_mm512_setzero_si512(),_MM_CMPINT_LT)),true};
}
#endif
inline Mode resolved(Mode m)noexcept{
    if(m==Mode::avx2&&!avx2_available())return Mode::native4;
    if(m==Mode::avx512&&!avx512_available())return Mode::native8;
    return m;
}
inline unsigned width(Mode m)noexcept{return m==Mode::native4||m==Mode::avx2?4:8;}
// Internal: m must have been resolved against the current ISA.
inline Mask block(Mode m,Op op,const Lanes& a,const Lanes& b,Lanes& out)noexcept{
#if MANTI69_X86
    if(m==Mode::avx2)return avx2_block(op,a,b,out);
    if(m==Mode::avx512)return avx512_block(op,a,b,out);
#endif
    return scalar_block(op,a,b,out,width(m));
}
inline Q rational(I v){
    if constexpr(sizeof(long)>=sizeof(I))return Q(static_cast<long>(v));
    else{
        auto mag=v<0?std::uint64_t(0)-static_cast<std::uint64_t>(v):static_cast<std::uint64_t>(v);
        mpz_class z;mpz_import(z.get_mpz_t(),1,-1,sizeof(mag),0,0,&mag);if(v<0)z=-z;return Q(z);
    }
}
inline bool native(const Q& value,I& out){
    auto z=mpq_numref(value.get_mpq_t());
    if(mpz_cmp_ui(mpq_denref(value.get_mpq_t()),1)!=0)return false;
    if constexpr(sizeof(long)==sizeof(I)){
        if(!mpz_fits_slong_p(z))return false;out=static_cast<I>(mpz_get_si(z));return true;
    }else{
        if(mpz_sizeinbase(z,2)>64)return false;
        std::uint64_t mag=0;std::size_t count=0;mpz_export(&mag,&count,-1,sizeof(mag),0,0,z);
        constexpr auto sign=std::uint64_t(1)<<63;bool neg=mpz_sgn(z)<0;
        if(mag>sign||(!neg&&mag==sign))return false;
        out=neg?(mag==sign?INT64_MIN:-static_cast<I>(mag)):static_cast<I>(mag);return true;
    }
}
}
#undef MANTI69_X86

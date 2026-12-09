#pragma once
#include "../v89/geometry.hpp"
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI98_X86 1
#else
#define MANTI98_X86 0
#endif
namespace manti::geometry98 {
using geometry89::Case3;using geometry89::I;
using Rows=std::vector<Case3>;using Signs=std::vector<int>;
enum class Mode{scalar,avx2,avx512f,avx512dq};
struct Stats{std::size_t native=0,fallback=0,blocks=0,tail=0;};
inline bool available(Mode mode)noexcept{
    if(mode==Mode::scalar)return true;
#if MANTI98_X86
    if(mode==Mode::avx2)return __builtin_cpu_supports("avx2");
    if(mode==Mode::avx512f)return __builtin_cpu_supports("avx512f");
    if(mode==Mode::avx512dq)return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512dq");
#endif
    return false;
}
inline unsigned width(Mode m){return m==Mode::avx2?4:m==Mode::scalar?1:8;}
struct Block {std::array<int,8> signs{};unsigned mask=0;};
using Kernel=Block(*)(const Case3*) noexcept;
// Each case comprises twelve contiguous 64-bit coordinates; byte offsets are
// bounded by the caller's full block check. Gather only complete rows.
static_assert(sizeof(Case3)==12*sizeof(I),"case layout");
#if MANTI98_X86
__attribute__((target("avx2"))) inline Block kernel4(const Case3* rows)noexcept{
    const auto idx=_mm256_set_epi64x(288,192,96,0);
    const auto bias=_mm256_set1_epi64x(I(1)<<14),limit=_mm256_set1_epi64x((I(1)<<15)-1);
    auto bits=_mm256_setzero_si256();__m256i c[12];
    for(unsigned k=0;k<12;++k){
        auto base=reinterpret_cast<const char*>(rows)+k*sizeof(I);
        c[k]=_mm256_i64gather_epi64(reinterpret_cast<const long long*>(base),idx,1);
        bits=_mm256_or_si256(bits,_mm256_add_epi64(c[k],bias));
    }
    // Signed compare is safe after separately excluding the high sign bit.
    auto ok=_mm256_and_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(I(1)<<15),bits),_mm256_cmpgt_epi64(bits,_mm256_set1_epi64x(-1)));
    Block out;out.mask=static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(ok)));
    for(auto& v:c)v=_mm256_and_si256(v,ok);
    auto x=_mm256_sub_epi64(c[3],c[0]),y=_mm256_sub_epi64(c[4],c[1]),z=_mm256_sub_epi64(c[5],c[2]);
    auto u=_mm256_sub_epi64(c[6],c[0]),v=_mm256_sub_epi64(c[7],c[1]),w=_mm256_sub_epi64(c[8],c[2]);
    auto p=_mm256_sub_epi64(c[9],c[0]),q=_mm256_sub_epi64(c[10],c[1]),r=_mm256_sub_epi64(c[11],c[2]);
    // Differences <2^15; cross product difference <2^31.
    // All signed low-32 operands are exact; final determinant <6*2^45.
    auto a=_mm256_sub_epi64(_mm256_mul_epi32(v,r),_mm256_mul_epi32(w,q));
    auto b=_mm256_sub_epi64(_mm256_mul_epi32(u,r),_mm256_mul_epi32(w,p));
    auto d=_mm256_sub_epi64(_mm256_mul_epi32(u,q),_mm256_mul_epi32(v,p));
    auto det=_mm256_add_epi64(_mm256_sub_epi64(_mm256_mul_epi32(x,a),_mm256_mul_epi32(y,b)),_mm256_mul_epi32(z,d));
    alignas(32) I values[4];_mm256_store_si256(reinterpret_cast<__m256i*>(values),det);
    for(unsigned i=0;i<4;++i)out.signs[i]=(values[i]>0)-(values[i]<0);
    (void)limit;return out;
}
__attribute__((target("avx512f"))) inline unsigned load8(const Case3* rows,__m512i* c,I bound)noexcept{
    const auto idx=_mm512_set_epi64(672,576,480,384,288,192,96,0);
    const auto bias=_mm512_set1_epi64(bound);auto bits=_mm512_setzero_si512();
    for(unsigned k=0;k<12;++k){
        auto base=reinterpret_cast<const char*>(rows)+k*sizeof(I);
        c[k]=_mm512_i64gather_epi64(idx,base,1);
        bits=_mm512_or_si512(bits,_mm512_add_epi64(c[k],bias));
    }
    auto ok=_mm512_cmp_epu64_mask(bits,_mm512_set1_epi64(2*bound),_MM_CMPINT_LT);
    for(unsigned k=0;k<12;++k)c[k]=_mm512_maskz_mov_epi64(ok,c[k]);
    return ok;
}
__attribute__((target("avx512f"))) inline Block signs8(__m512i d,unsigned mask)noexcept{
    Block b;b.mask=mask;
    auto pos=_mm512_cmp_epi64_mask(d,_mm512_setzero_si512(),_MM_CMPINT_GT),neg=_mm512_cmp_epi64_mask(d,_mm512_setzero_si512(),_MM_CMPINT_LT);
    for(unsigned i=0;i<8;++i)b.signs[i]=int((pos>>i)&1)-int((neg>>i)&1);
    return b;
}
#define MANTI98_DIFFS \
    auto x=_mm512_sub_epi64(c[3],c[0]),y=_mm512_sub_epi64(c[4],c[1]),z=_mm512_sub_epi64(c[5],c[2]); \
    auto u=_mm512_sub_epi64(c[6],c[0]),v=_mm512_sub_epi64(c[7],c[1]),w=_mm512_sub_epi64(c[8],c[2]); \
    auto p=_mm512_sub_epi64(c[9],c[0]),q=_mm512_sub_epi64(c[10],c[1]),r=_mm512_sub_epi64(c[11],c[2]);
__attribute__((target("avx512f"))) inline Block kernel8f(const Case3* rows)noexcept{
    __m512i c[12];auto mask=load8(rows,c,I(1)<<14);MANTI98_DIFFS
    auto a=_mm512_sub_epi64(_mm512_mul_epi32(v,r),_mm512_mul_epi32(w,q));
    auto b=_mm512_sub_epi64(_mm512_mul_epi32(u,r),_mm512_mul_epi32(w,p));
    auto d=_mm512_sub_epi64(_mm512_mul_epi32(u,q),_mm512_mul_epi32(v,p));
    return signs8(_mm512_add_epi64(_mm512_sub_epi64(_mm512_mul_epi32(x,a),_mm512_mul_epi32(y,b)),_mm512_mul_epi32(z,d)),mask);
}
__attribute__((target("avx512f,avx512dq"))) inline Block kernel8dq(const Case3* rows)noexcept{
    __m512i c[12];auto mask=load8(rows,c,geometry89::bound3);MANTI98_DIFFS
    // V89 proof: differences <2^20; all six triple products sum <2^63.
    auto a=_mm512_sub_epi64(_mm512_mullo_epi64(v,r),_mm512_mullo_epi64(w,q));
    auto b=_mm512_sub_epi64(_mm512_mullo_epi64(u,r),_mm512_mullo_epi64(w,p));
    auto d=_mm512_sub_epi64(_mm512_mullo_epi64(u,q),_mm512_mullo_epi64(v,p));
    return signs8(_mm512_add_epi64(_mm512_sub_epi64(_mm512_mullo_epi64(x,a),_mm512_mullo_epi64(y,b)),_mm512_mullo_epi64(z,d)),mask);
}
#undef MANTI98_DIFFS
#endif
inline Kernel select(Mode mode){
    if(!available(mode))throw std::invalid_argument("geometry ISA unavailable");
#if MANTI98_X86
    if(mode==Mode::avx2)return kernel4;
    if(mode==Mode::avx512f)return kernel8f;
    if(mode==Mode::avx512dq)return kernel8dq;
#endif
    return nullptr;
}
inline Signs batch3(const Rows& rows,Mode mode=Mode::scalar,Stats* evidence=nullptr){
    auto kernel=select(mode);auto w=width(mode);
    Stats s;Signs out(rows.size());std::size_t i=0;
    if(kernel)for(;rows.size()-i>=w;i+=w){
        auto block=kernel(rows.data()+i);++s.blocks;
        for(unsigned k=0;k<w;++k){
            if(block.mask&(1u<<k)){out[i+k]=block.signs[k];++s.native;}
            else{out[i+k]=geometry89::orientation3(rows[i+k]);++s.fallback;}
        }
    }
    for(;i<rows.size();++i){
        out[i]=geometry89::orientation3(rows[i]);++s.tail;
    }
    if(evidence)*evidence=s;return out;
}
}
#undef MANTI98_X86

#pragma once
#include "../v101/geometry.hpp"
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI108_AVX2 1
#else
#define MANTI108_AVX2 0
#endif
namespace manti::geometry108 {
using geometry101::Case3;using geometry101::Rows;using geometry101::Signs;using geometry101::I;
enum class Mode{scalar,avx2,adaptive};
inline bool avx2_available() noexcept {
#if MANTI108_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
// Exact coordinate differences, including translated cases near INT64_MIN/MAX.
// Avoid signed subtraction until the unsigned magnitude has been checked.
inline bool narrow(I a,I b,std::int32_t& dst) noexcept {
    const bool negative=a<b;
    const auto mag=negative?std::uint64_t(b)-std::uint64_t(a):std::uint64_t(a)-std::uint64_t(b);
    if(mag>32767)return false;
    dst=negative?-static_cast<std::int32_t>(mag):static_cast<std::int32_t>(mag);
    return true;
}
struct Block { std::int32_t d[9][8]{}; };
inline int scalar(const Block& b,unsigned i)noexcept{
    auto x=I(b.d[0][i]),y=I(b.d[1][i]),z=I(b.d[2][i]);
    auto u=I(b.d[3][i]),v=I(b.d[4][i]),w=I(b.d[5][i]);
    auto p=I(b.d[6][i]),q=I(b.d[7][i]),r=I(b.d[8][i]);
    const auto det=x*(v*r-w*q)-y*(u*r-w*p)+z*(u*q-v*p);
    return (det>0)-(det<0);
}
#if MANTI108_AVX2
__attribute__((target("avx2"))) inline void vector8(const Block& block,int* out)noexcept{
    __m256i d[9];
    for(unsigned j=0;j<9;++j)d[j]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.d[j]));
    // Each cross-product difference is <= 2*32767^2 < INT32_MAX.
    // Signed final products and their sum fit int64 (<6*32767^3).
    const auto a=_mm256_sub_epi32(_mm256_mullo_epi32(d[4],d[8]),_mm256_mullo_epi32(d[5],d[7]));
    const auto b=_mm256_sub_epi32(_mm256_mullo_epi32(d[3],d[8]),_mm256_mullo_epi32(d[5],d[6]));
    const auto c=_mm256_sub_epi32(_mm256_mullo_epi32(d[3],d[7]),_mm256_mullo_epi32(d[4],d[6]));
    auto even=_mm256_add_epi64(_mm256_sub_epi64(_mm256_mul_epi32(d[0],a),_mm256_mul_epi32(d[1],b)),_mm256_mul_epi32(d[2],c));
    auto odddet=_mm256_add_epi64(_mm256_sub_epi64(_mm256_mul_epi32(_mm256_srli_epi64(d[0],32),_mm256_srli_epi64(a,32)),_mm256_mul_epi32(_mm256_srli_epi64(d[1],32),_mm256_srli_epi64(b,32))),_mm256_mul_epi32(_mm256_srli_epi64(d[2],32),_mm256_srli_epi64(c,32)));
    I ev[4],od[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev),even);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(od),odddet);
    for(unsigned k=0;k<4;++k){out[2*k]=(ev[k]>0)-(ev[k]<0);out[2*k+1]=(od[k]>0)-(od[k]<0);}
}
#endif
// Owned immutable-after-construction representation, not caller range metadata.
// Wide rows are copied only into fallback storage; no result caching.
class Packed{
    std::size_t size_;
    std::vector<Block> blocks_;
    std::vector<std::pair<std::size_t,Case3>> wide_;
public:
    explicit Packed(const Rows& rows):size_(rows.size()),blocks_(size_/8+std::size_t(size_%8!=0)){
        for(std::size_t i=0;i<size_;++i){
            auto& b=blocks_[i/8];unsigned lane=static_cast<unsigned>(i%8);bool ok=true;
            for(unsigned j=0;j<9;++j)if(!narrow(rows[i][1+j/3][j%3],rows[i][0][j%3],b.d[j][lane]))ok=false;
            if(!ok){for(auto& col:b.d)col[lane]=0;wide_.emplace_back(i,rows[i]);}
        }
    }
    std::size_t size()const noexcept{return size_;}
    std::size_t fallback_count()const noexcept{return wide_.size();}
    Signs evaluate(Mode mode=Mode::adaptive)const{
        if(mode!=Mode::scalar&&mode!=Mode::avx2&&mode!=Mode::adaptive)throw std::invalid_argument("packed mode");
        const bool vec=mode!=Mode::scalar&&avx2_available();
        if(mode==Mode::avx2&&!vec)throw std::invalid_argument("AVX2 unavailable");
        Signs out(size_);std::size_t i=0;
#if MANTI108_AVX2
        if(vec)for(;size_-i>=8;i+=8)vector8(blocks_[i/8],out.data()+i);
#endif
        for(;i<size_;++i)out[i]=scalar(blocks_[i/8],static_cast<unsigned>(i%8));
        const bool filter=geometry101::filter_available();
        for(const auto& item:wide_){
            const auto& a=item.second;
            int sign=0;
            if(geometry89::small(a,geometry89::bound3))sign=geometry89::small3(a);
            else {
                if(filter)sign=geometry101::certified3(a);
                if(!sign){
#if defined(__SIZEOF_INT128__)
                    sign=geometry101::fixed3(a);
#else
                    sign=geometry71::orientation3(a[0],a[1],a[2],a[3],geometry71::Mode::gmp);
#endif
                }
            }
            out[item.first]=sign;
        }
        return out;
    }
};
inline Signs batch3(const Rows& rows,Mode mode=Mode::adaptive){return Packed(rows).evaluate(mode);}
}
#undef MANTI108_AVX2

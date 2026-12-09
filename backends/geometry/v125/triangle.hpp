#pragma once
#include "../v117/triangle.hpp"
#include <optional>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI125_AVX2 1
#else
#define MANTI125_AVX2 0
#endif
namespace manti::geometry125 {
using geometry117::I;using geometry117::Point;using geometry117::Triangle;
using geometry117::Queries;using geometry117::Locations;using geometry117::Location;
enum class Mode{scalar,avx2,adaptive,four};
struct Stats{std::size_t vector_rows=0,scalar_rows=0,fallback_rows=0,eight_rows=0,early_reject_rows=0;};
inline bool available()noexcept{
#if MANTI125_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
class Prepared{
    Point base_,lo_,hi_;std::array<geometry117::Edge<I>,3> edges_{};
    bool compact_=false,narrow_=false,degenerate_=false;
    std::optional<geometry117::Prepared> fallback_;
    Location scalar(Point p)const{
        if(p[0]<lo_[0]||p[0]>hi_[0]||p[1]<lo_[1]||p[1]>hi_[1])return Location::outside;
        return geometry117::classify(edges_,p[0]-base_[0],p[1]-base_[1]);
    }
#if MANTI125_AVX2
    __attribute__((target("avx2"))) void vector4(const Point* p,Location* out)const noexcept{
        // SIMD subtraction is modulo 2^64. Outside lanes are masked before
        // publication. Inside AABB, deltas and coefficients fit signed32;
        // each product <=2^60 and four products bound the edge by 2^62.
        auto x=_mm256_setr_epi64x(p[0][0],p[1][0],p[2][0],p[3][0]);
        auto y=_mm256_setr_epi64x(p[0][1],p[1][1],p[2][1],p[3][1]);
        auto reject=_mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(lo_[0]),x),_mm256_cmpgt_epi64(x,_mm256_set1_epi64x(hi_[0])));
        reject=_mm256_or_si256(reject,_mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(lo_[1]),y),_mm256_cmpgt_epi64(y,_mm256_set1_epi64x(hi_[1]))));
        x=_mm256_sub_epi64(x,_mm256_set1_epi64x(base_[0]));
        y=_mm256_sub_epi64(y,_mm256_set1_epi64x(base_[1]));
        auto zero=_mm256_setzero_si256(),boundary=zero;
        for(const auto& e:edges_){
            auto a=_mm256_mul_epi32(x,_mm256_set1_epi64x(e.x));
            auto b=_mm256_mul_epi32(y,_mm256_set1_epi64x(e.y));
            auto v=_mm256_add_epi64(_mm256_add_epi64(a,b),_mm256_set1_epi64x(e.c));
            reject=_mm256_or_si256(reject,_mm256_cmpgt_epi64(zero,v));
            boundary=_mm256_or_si256(boundary,_mm256_cmpeq_epi64(zero,v));
        }
        const unsigned r=_mm256_movemask_pd(_mm256_castsi256_pd(reject));
        const unsigned b=_mm256_movemask_pd(_mm256_castsi256_pd(boundary));
        for(unsigned i=0;i<4;++i)out[i]=(r&(1u<<i))?Location::outside:(b&(1u<<i))?Location::boundary:Location::inside;
    }
    __attribute__((target("avx2"))) static __m256i pack_low(__m256i a,__m256i b)noexcept{
        auto order=_mm256_setr_epi32(0,2,4,6,0,2,4,6);
        a=_mm256_permutevar8x32_epi32(a,order);b=_mm256_permutevar8x32_epi32(b,order);
        return _mm256_inserti128_si256(a,_mm256_castsi256_si128(b),1);
    }
    __attribute__((target("avx2"))) void load4(const Point* p,__m256i& x,__m256i& y,__m256i& reject)const noexcept{
        x=_mm256_setr_epi64x(p[0][0],p[1][0],p[2][0],p[3][0]);
        y=_mm256_setr_epi64x(p[0][1],p[1][1],p[2][1],p[3][1]);
        reject=_mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(lo_[0]),x),_mm256_cmpgt_epi64(x,_mm256_set1_epi64x(hi_[0])));
        reject=_mm256_or_si256(reject,_mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(lo_[1]),y),_mm256_cmpgt_epi64(y,_mm256_set1_epi64x(hi_[1]))));
        x=_mm256_sub_epi64(x,_mm256_set1_epi64x(base_[0]));
        y=_mm256_sub_epi64(y,_mm256_set1_epi64x(base_[1]));
    }
    __attribute__((target("avx2"))) bool vector8(const Point* p,Location* out)const noexcept{
        __m256i x0,y0,r0,x1,y1,r1;load4(p,x0,y0,r0);load4(p+4,x1,y1,r1);
        auto reject=pack_low(r0,r1);
        if(_mm256_movemask_ps(_mm256_castsi256_ps(reject))==255){
            for(unsigned i=0;i<8;++i)out[i]=Location::outside;
            return true;
        }
        // In-AABB lanes: span <= 2^14, four products bound the
        // expression by 2^30. Rejected lanes remain masked even
        // when their modular SIMD subtraction/product wraps.
        auto x=pack_low(x0,x1),y=pack_low(y0,y1);
        auto zero=_mm256_setzero_si256(),boundary=zero;
        for(const auto& e:edges_){
            auto a=_mm256_mullo_epi32(x,_mm256_set1_epi32(static_cast<int>(e.x)));
            auto b=_mm256_mullo_epi32(y,_mm256_set1_epi32(static_cast<int>(e.y)));
            auto v=_mm256_add_epi32(_mm256_add_epi32(a,b),_mm256_set1_epi32(static_cast<int>(e.c)));
            reject=_mm256_or_si256(reject,_mm256_cmpgt_epi32(zero,v));
            boundary=_mm256_or_si256(boundary,_mm256_cmpeq_epi32(zero,v));
        }
        unsigned r=_mm256_movemask_ps(_mm256_castsi256_ps(reject)),b=_mm256_movemask_ps(_mm256_castsi256_ps(boundary));
        for(unsigned i=0;i<8;++i)out[i]=(r&(1u<<i))?Location::outside:(b&(1u<<i))?Location::boundary:Location::inside;
        return false;
    }
#endif
public:
    explicit Prepared(const Triangle& t):base_(t[0]),lo_(t[0]),hi_(t[0]){
        for(auto p:t)for(unsigned j=0;j<2;++j){lo_[j]=std::min(lo_[j],p[j]);hi_[j]=std::max(hi_[j],p[j]);}
        auto span=std::max(std::uint64_t(hi_[0])-std::uint64_t(lo_[0]),std::uint64_t(hi_[1])-std::uint64_t(lo_[1]));
        compact_=span<=(UINT64_C(1)<<30);
        narrow_=span<=(UINT64_C(1)<<14);
        if(!compact_){fallback_.emplace(t);return;}
        auto sign=geometry71::sign(geometry71::det2(
            Point{0,0},Point{t[1][0]-base_[0],t[1][1]-base_[1]},Point{t[2][0]-base_[0],t[2][1]-base_[1]}));
        degenerate_=sign==0;
        if(!degenerate_)edges_=geometry117::coefficients<I>(t,sign);
    }
    bool compact()const noexcept{return compact_;}
    bool narrow()const noexcept{return narrow_;}
    Locations locate(const Queries& q,Mode mode=Mode::adaptive,Stats* evidence=nullptr)const{
        if(mode!=Mode::scalar&&mode!=Mode::avx2&&mode!=Mode::adaptive&&mode!=Mode::four)throw std::invalid_argument("triangle mode");
        const bool vector=mode!=Mode::scalar&&available();
        if((mode==Mode::avx2||mode==Mode::four)&&!vector)throw std::invalid_argument("AVX2 unavailable");
        Stats s;Locations out;
        if(!compact_){out=fallback_->locate(q);s.fallback_rows=q.size();}
        else if(degenerate_){out.assign(q.size(),Location::degenerate);s.scalar_rows=q.size();}
        else{
            out.resize(q.size());std::size_t i=0;
#if MANTI125_AVX2
            if(vector&&narrow_&&mode!=Mode::four){
                for(;q.size()-i>=8;i+=8)if(vector8(q.data()+i,out.data()+i))s.early_reject_rows+=8;
                s.eight_rows=i;
            }
            if(vector)for(;q.size()-i>=4;i+=4)vector4(q.data()+i,out.data()+i);
#endif
            s.vector_rows=i;
            for(;i<q.size();++i)out[i]=scalar(q[i]);
            s.scalar_rows=q.size()-s.vector_rows;
        }
        if(evidence)*evidence=s;return out;
    }
};
}
#undef MANTI125_AVX2

#pragma once
#include "../v117/triangle.hpp"
#include <optional>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI124_AVX2 1
#else
#define MANTI124_AVX2 0
#endif
namespace manti::geometry124 {
using geometry117::I;using geometry117::Point;using geometry117::Triangle;
using geometry117::Queries;using geometry117::Locations;using geometry117::Location;
enum class Mode{scalar,avx2,adaptive};
struct Stats{std::size_t vector_rows=0,scalar_rows=0,fallback_rows=0;};
inline bool available()noexcept{
#if MANTI124_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
class Prepared{
    Point base_,lo_,hi_;std::array<geometry117::Edge<I>,3> edges_{};
    bool compact_=false,degenerate_=false;
    std::optional<geometry117::Prepared> fallback_;
    Location scalar(Point p)const{
        if(p[0]<lo_[0]||p[0]>hi_[0]||p[1]<lo_[1]||p[1]>hi_[1])return Location::outside;
        return geometry117::classify(edges_,p[0]-base_[0],p[1]-base_[1]);
    }
#if MANTI124_AVX2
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
#endif
public:
    explicit Prepared(const Triangle& t):base_(t[0]),lo_(t[0]),hi_(t[0]){
        for(auto p:t)for(unsigned j=0;j<2;++j){lo_[j]=std::min(lo_[j],p[j]);hi_[j]=std::max(hi_[j],p[j]);}
        auto span=std::max(std::uint64_t(hi_[0])-std::uint64_t(lo_[0]),std::uint64_t(hi_[1])-std::uint64_t(lo_[1]));
        compact_=span<=(UINT64_C(1)<<30);
        if(!compact_){fallback_.emplace(t);return;}
        auto sign=geometry71::sign(geometry71::det2(
            Point{0,0},Point{t[1][0]-base_[0],t[1][1]-base_[1]},Point{t[2][0]-base_[0],t[2][1]-base_[1]}));
        degenerate_=sign==0;
        if(!degenerate_)edges_=geometry117::coefficients<I>(t,sign);
    }
    bool compact()const noexcept{return compact_;}
    Locations locate(const Queries& q,Mode mode=Mode::adaptive,Stats* evidence=nullptr)const{
        if(mode!=Mode::scalar&&mode!=Mode::avx2&&mode!=Mode::adaptive)throw std::invalid_argument("triangle mode");
        const bool vector=mode!=Mode::scalar&&available();
        if(mode==Mode::avx2&&!vector)throw std::invalid_argument("AVX2 unavailable");
        Stats s;Locations out;
        if(!compact_){out=fallback_->locate(q);s.fallback_rows=q.size();}
        else if(degenerate_){out.assign(q.size(),Location::degenerate);s.scalar_rows=q.size();}
        else{
            out.resize(q.size());std::size_t i=0;
#if MANTI124_AVX2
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
#undef MANTI124_AVX2

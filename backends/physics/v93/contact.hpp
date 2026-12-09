#pragma once
#include "../v92/contact.hpp"
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI93_X86 1
#else
#define MANTI93_X86 0
#endif
namespace manti::physics93 {
using physics92::I;using physics92::Point;using physics92::Points;
enum class Mode{scalar,avx2,avx512};
enum class Route{all_pairs,sweep,moments,adaptive};
inline bool available(Mode m)noexcept{
    if(m==Mode::scalar)return true;
#if MANTI93_X86
    if(m==Mode::avx2)return __builtin_cpu_supports("avx2");
    if(m==Mode::avx512)return __builtin_cpu_supports("avx512f");
#endif
    return false;
}
inline Mode best_mode()noexcept{return available(Mode::avx512)?Mode::avx512:available(Mode::avx2)?Mode::avx2:Mode::scalar;}
struct Stats{Mode mode=Mode::scalar;Route route=Route::sweep;std::uint64_t candidates=0,contacts=0,blocks=0,aggregated=0;unsigned axis=0;};
struct Result{Points force;Stats stats;};
// Sorted coordinate columns and force columns share the same order. No gather
// from the original AoS in the inner loop; final scatter preserves input IDs.
struct Columns{
    std::vector<I> x,y,z,fx,fy,fz;
    std::vector<std::size_t> ids;
    explicit Columns(const Points& p,bool sorted,unsigned a):x(p.size()),y(p.size()),z(p.size()),fx(p.size()),fy(p.size()),fz(p.size()),ids(p.size()){
        std::iota(ids.begin(),ids.end(),0);
        if(sorted)std::sort(ids.begin(),ids.end(),[&](auto i,auto j){return physics92::axis(p[i],a)<physics92::axis(p[j],a);});
        for(std::size_t i=0;i<p.size();++i){auto q=p[ids[i]];x[i]=q.x;y[i]=q.y;z[i]=q.z;}
    }
    const std::vector<I>& axis(unsigned a)const{return a==0?x:a==1?y:z;}
    Point point(std::size_t i)const{return {x[i],y[i],z[i]};}
    Points output()const{Points p(ids.size());for(std::size_t i=0;i<ids.size();++i)p[ids[i]]={fx[i],fy[i],fz[i]};return p;}
};
struct Block{unsigned mask=0;std::array<I,8> x{},y{},z{},m{};};
// All calls have validated coordinates and radius. Lanes outside each
// axis bound are masked before squaring, so 32x32->64 products are exact.
using Filter=Block(*)(const Columns&,std::size_t,std::size_t,I) noexcept;
inline Block scalar(const Columns& c,std::size_t i,std::size_t j,I r)noexcept{
    Block b;I x=c.x[i]-c.x[j],y=c.y[i]-c.y[j],z=c.z[i]-c.z[j];
    if(x<=-r||x>=r||y<=-r||y>=r||z<=-r||z>=r)return b;
    I d=x*x+y*y+z*z;if(d>=r*r)return b;
    b.mask=1;b.x[0]=x;b.y[0]=y;b.z[0]=z;b.m[0]=r*r-d;return b;
}
#if MANTI93_X86
__attribute__((target("avx2"))) inline Block avx2(const Columns& c,std::size_t i,std::size_t j,I r)noexcept{
    auto hi=_mm256_set1_epi64x(r),lo=_mm256_set1_epi64x(-r),valid=_mm256_set1_epi64x(-1),sum=_mm256_setzero_si256();
    Block b;const I* cols[]={c.x.data(),c.y.data(),c.z.data()};I* dst[]={b.x.data(),b.y.data(),b.z.data()};
    for(unsigned k=0;k<3;++k){
        auto d=_mm256_sub_epi64(_mm256_set1_epi64x(cols[k][i]),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cols[k]+j)));
        auto ok=_mm256_and_si256(_mm256_cmpgt_epi64(hi,d),_mm256_cmpgt_epi64(d,lo));
        valid=_mm256_and_si256(valid,ok);auto safe=_mm256_and_si256(d,ok);
        sum=_mm256_add_epi64(sum,_mm256_mul_epi32(safe,safe));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[k]),safe);
    }
    auto rr=_mm256_set1_epi64x(r*r);valid=_mm256_and_si256(valid,_mm256_cmpgt_epi64(rr,sum));
    b.mask=static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(valid)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b.m.data()),_mm256_and_si256(valid,_mm256_sub_epi64(rr,sum)));return b;
}
__attribute__((target("avx512f"))) inline Block avx512(const Columns& c,std::size_t i,std::size_t j,I r)noexcept{
    auto hi=_mm512_set1_epi64(r),lo=_mm512_set1_epi64(-r),sum=_mm512_setzero_si512();__mmask8 valid=255;
    Block b;const I* cols[]={c.x.data(),c.y.data(),c.z.data()};I* dst[]={b.x.data(),b.y.data(),b.z.data()};
    for(unsigned k=0;k<3;++k){
        auto d=_mm512_sub_epi64(_mm512_set1_epi64(cols[k][i]),_mm512_loadu_si512(cols[k]+j));
        auto ok=_mm512_cmp_epi64_mask(d,hi,_MM_CMPINT_LT)&_mm512_cmp_epi64_mask(d,lo,_MM_CMPINT_GT);
        valid&=ok;auto safe=_mm512_maskz_mov_epi64(ok,d);
        sum=_mm512_add_epi64(sum,_mm512_maskz_mul_epi32(255,safe,safe));_mm512_storeu_si512(dst[k],safe);
    }
    auto rr=_mm512_set1_epi64(r*r);valid&=_mm512_cmp_epi64_mask(sum,rr,_MM_CMPINT_LT);b.mask=valid;
    _mm512_storeu_si512(b.m.data(),_mm512_maskz_sub_epi64(valid,rr,sum));return b;
}
#endif
inline Filter select(Mode mode){
    if(!available(mode))throw std::invalid_argument("ISA unavailable");
#if MANTI93_X86
    if(mode==Mode::avx2)return avx2;
    if(mode==Mode::avx512)return avx512;
#endif
    return scalar;
}
inline unsigned width(Mode mode){return mode==Mode::avx512?8:mode==Mode::avx2?4:1;}
inline Result compute(const Points& p,I r,Route route=Route::adaptive,Mode mode=Mode::scalar){
    auto filter=select(mode);cuda58::validate(p,r);
    if(route!=Route::all_pairs&&route!=Route::sweep&&route!=Route::moments&&route!=Route::adaptive)throw std::invalid_argument("route");
    Result result;result.stats.mode=mode;
    auto box=physics92::bounds(p);
    if(route==Route::adaptive)route=physics92::complete(box,box,r)?Route::moments:(p.size()<32?Route::all_pairs:Route::sweep);
    result.stats.route=route;
    if(route==Route::moments){auto v=physics92::aggregate(p,r);result.force=std::move(v.force);result.stats.candidates=v.stats.pairs;result.stats.aggregated=v.stats.aggregated_pairs;return result;}
    auto axis=physics92::sweep_axis(box);result.stats.axis=axis;
    Columns c(p,route==Route::sweep,axis);const auto& a=c.axis(axis);unsigned w=width(mode);
    std::size_t end=0;
    for(std::size_t i=0;i<p.size();++i){
        if(route==Route::all_pairs)end=p.size();
        else{end=std::max(end,i+1);while(end<p.size()&&a[end]-a[i]<r)++end;}
        std::size_t j=i+1;result.stats.candidates+=end-j;
        I fx=c.fx[i],fy=c.fy[i],fz=c.fz[i];
        auto consume=[&](const Block& b,std::size_t base){
            unsigned mask=b.mask;
            while(mask){unsigned lane=static_cast<unsigned>(__builtin_ctz(mask));mask&=mask-1;
                auto x=b.x[lane]*b.m[lane],y=b.y[lane]*b.m[lane],z=b.z[lane]*b.m[lane];auto k=base+lane;
                fx+=x;fy+=y;fz+=z;c.fx[k]-=x;c.fy[k]-=y;c.fz[k]-=z;++result.stats.contacts;
            }
        };
        for(;end-j>=w;j+=w){auto b=filter(c,i,j,r);consume(b,j);if(w>1)++result.stats.blocks;}
        for(;j<end;++j)consume(scalar(c,i,j,r),j);
        c.fx[i]=fx;c.fy[i]=fy;c.fz[i]=fz;
    }
    result.force=c.output();return result;
}
}
#undef MANTI93_X86

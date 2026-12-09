#pragma once
#include "../v93/contact.hpp"
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#define MANTI105_X86 1
#else
#define MANTI105_X86 0
#endif
namespace manti::physics105 {
using physics93::Columns;using physics93::I;using physics93::Point;using physics93::Points;
enum class Mode{scalar,avx2,avx512dq,adaptive};
struct Stats{Mode actual=Mode::scalar;std::uint64_t candidates=0,blocks=0,aggregated=0;};
struct Result{Points force;Stats stats;};
inline bool available(Mode m){
    if(m==Mode::scalar||m==Mode::adaptive)return true;
#if MANTI105_X86
    if(m==Mode::avx2)return __builtin_cpu_supports("avx2");
    if(m==Mode::avx512dq)return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512dq");
#endif
    return false;
}
inline void tail(Columns& c,std::size_t i,std::size_t j,std::size_t end,I r,Point& sum){
    for(;j<end;++j){
        auto f=cuda58::contribution(c.point(i),c.point(j),r);
        cuda58::add(sum,f);c.fx[j]-=f.x;c.fy[j]-=f.y;c.fz[j]-=f.z;
    }
}
inline void scalar_row(Columns& c,std::size_t i,std::size_t end,I r,Stats&){
    Point sum{c.fx[i],c.fy[i],c.fz[i]};
    tail(c,i,i+1,end,r,sum);c.fx[i]=sum.x;c.fy[i]=sum.y;c.fz[i]=sum.z;
}
#if MANTI105_X86
// AVX2 exact 64-bit product modulo 2^64 via 32-bit partial products.
// x and y are signed bit patterns; the low 64 bits equal the exact signed
// product under the validated force bound. No signed C++ overflow.
__attribute__((target("avx2"))) inline __m256i mul64(__m256i x,__m256i y){
    auto lo=_mm256_mul_epu32(x,y);
    auto cross=_mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(x,32),y),_mm256_mul_epu32(x,_mm256_srli_epi64(y,32)));
    return _mm256_add_epi64(lo,_mm256_slli_epi64(cross,32));
}
__attribute__((target("avx2"))) inline void row4(Columns& c,std::size_t i,std::size_t end,I r,Stats& s){
    const auto hi=_mm256_set1_epi64x(r),lo=_mm256_set1_epi64x(-r),rr=_mm256_set1_epi64x(r*r);
    const I* coords[]={c.x.data(),c.y.data(),c.z.data()};
    I* forces[]={c.fx.data(),c.fy.data(),c.fz.data()};
    __m256i origin[3],acc[3];
    for(unsigned k=0;k<3;++k){origin[k]=_mm256_set1_epi64x(coords[k][i]);acc[k]=_mm256_setzero_si256();}
    std::size_t j=i+1;
    for(;end-j>=4;j+=4){
        auto mask=_mm256_set1_epi64x(-1),d2=_mm256_setzero_si256();__m256i delta[3];
        for(unsigned k=0;k<3;++k){
            auto d=_mm256_sub_epi64(origin[k],_mm256_loadu_si256(reinterpret_cast<const __m256i*>(coords[k]+j)));
            auto ok=_mm256_and_si256(_mm256_cmpgt_epi64(hi,d),_mm256_cmpgt_epi64(d,lo));
            mask=_mm256_and_si256(mask,ok);delta[k]=_mm256_and_si256(d,ok);
            d2=_mm256_add_epi64(d2,_mm256_mul_epi32(delta[k],delta[k]));
        }
        mask=_mm256_and_si256(mask,_mm256_cmpgt_epi64(rr,d2));
        auto m=_mm256_and_si256(mask,_mm256_sub_epi64(rr,d2));
        for(unsigned k=0;k<3;++k){
            // m < 2^40, delta < 2^20; fast signed32 multiplication
            // for r <= 32768, general exact low64 otherwise.
            auto f=r<=32768?_mm256_mul_epi32(m,delta[k]):mul64(m,delta[k]);
            acc[k]=_mm256_add_epi64(acc[k],f);
            auto dst=reinterpret_cast<__m256i*>(forces[k]+j);
            _mm256_storeu_si256(dst,_mm256_sub_epi64(_mm256_loadu_si256(dst),f));
        }
        ++s.blocks;
    }
    I total[3];
    for(unsigned k=0;k<3;++k){alignas(32) I lane[4];_mm256_store_si256(reinterpret_cast<__m256i*>(lane),acc[k]);
        total[k]=forces[k][i];for(auto v:lane)total[k]+=v;}
    Point sum{total[0],total[1],total[2]};tail(c,i,j,end,r,sum);c.fx[i]=sum.x;c.fy[i]=sum.y;c.fz[i]=sum.z;
}
__attribute__((target("avx512f,avx512dq"))) inline void row8(Columns& c,std::size_t i,std::size_t end,I r,Stats& s){
    const auto hi=_mm512_set1_epi64(r),lo=_mm512_set1_epi64(-r),rr=_mm512_set1_epi64(r*r);
    const I* coords[]={c.x.data(),c.y.data(),c.z.data()};I* forces[]={c.fx.data(),c.fy.data(),c.fz.data()};
    __m512i origin[3],acc[3];
    for(unsigned k=0;k<3;++k){origin[k]=_mm512_set1_epi64(coords[k][i]);acc[k]=_mm512_setzero_si512();}
    std::size_t j=i+1;
    for(;end-j>=8;j+=8){
        __mmask8 mask=255;auto d2=_mm512_setzero_si512();__m512i delta[3];
        for(unsigned k=0;k<3;++k){
            auto d=_mm512_sub_epi64(origin[k],_mm512_loadu_si512(coords[k]+j));
            auto ok=_mm512_cmp_epi64_mask(d,hi,_MM_CMPINT_LT)&_mm512_cmp_epi64_mask(d,lo,_MM_CMPINT_GT);
            mask&=ok;delta[k]=_mm512_maskz_mov_epi64(ok,d);
            d2=_mm512_add_epi64(d2,_mm512_mul_epi32(delta[k],delta[k]));
        }
        mask&=_mm512_cmp_epi64_mask(d2,rr,_MM_CMPINT_LT);
        auto m=_mm512_maskz_sub_epi64(mask,rr,d2);
        for(unsigned k=0;k<3;++k){
            auto f=_mm512_mullo_epi64(m,delta[k]);acc[k]=_mm512_add_epi64(acc[k],f);
            _mm512_storeu_si512(forces[k]+j,_mm512_sub_epi64(_mm512_loadu_si512(forces[k]+j),f));
        }++s.blocks;
    }
    I total[3];
    for(unsigned k=0;k<3;++k)total[k]=forces[k][i]+_mm512_reduce_add_epi64(acc[k]);
    Point sum{total[0],total[1],total[2]};tail(c,i,j,end,r,sum);c.fx[i]=sum.x;c.fy[i]=sum.y;c.fz[i]=sum.z;
}
#endif
inline Result compute(const Points& p,I r,Mode mode=Mode::adaptive,bool sweep=true){
    cuda58::validate(p,r);
    if(!available(mode))throw std::invalid_argument("physics105 ISA");
    if(p.size()>UINT32_MAX)throw std::range_error("pair accounting");
    if(mode==Mode::adaptive)mode=available(Mode::avx512dq)?Mode::avx512dq:available(Mode::avx2)?Mode::avx2:Mode::scalar;
    Result out;out.stats.actual=mode;
    auto box=physics92::bounds(p);
    if(physics92::complete(box,box,r)){
        auto v=physics92::aggregate(p,r);out.force=std::move(v.force);out.stats.aggregated=v.stats.aggregated_pairs;return out;
    }
    auto axis=physics92::sweep_axis(box);Columns c(p,sweep,axis);const auto& a=c.axis(axis);
    using Row=void(*)(Columns&,std::size_t,std::size_t,I,Stats&);Row row=scalar_row;
#if MANTI105_X86
    if(mode==Mode::avx2)row=row4;
    if(mode==Mode::avx512dq)row=row8;
#endif
    std::size_t end=0;
    for(std::size_t i=0;i<p.size();++i){
        if(!sweep)end=p.size();
        else{end=std::max(end,i+1);while(end<p.size()&&a[end]-a[i]<r)++end;}
        out.stats.candidates+=end-i-1;row(c,i,end,r,out.stats);
    }
    out.force=c.output();return out;
}
}
#undef MANTI105_X86

#pragma once
#include "contact_filter8.hpp"
#include <cstddef>
#include <vector>
namespace manti::detail {
// Optional mirror: AoS remains authoritative for the existing public native API.
// Single caller updates between read-only parallel phases.
class ContactSoA {
    std::array<std::vector<long long>,3> axes_;
public:
    void reset(const std::vector<ContactPoint>& points){
        for(unsigned t=0;t<3;++t){axes_[t].resize(points.size());for(std::size_t i=0;i<points.size();++i)axes_[t][i]=points[i][t];}
    }
    void set(std::size_t i,const ContactPoint& p) noexcept {for(unsigned t=0;t<3;++t)axes_[t][i]=p[t];}
    const long long* axis(unsigned t) const noexcept{return axes_[t].data();}
    std::size_t inline_bytes() const noexcept {std::size_t n=0;for(const auto& a:axes_)n+=a.capacity()*sizeof(long long);return n;}
};
static_assert(sizeof(long long)==8,"gather requires 64-bit long long");
// Internal contract: all indices valid and <= INT64_MAX; coordinates and R satisfy V52 bounds.
template<std::size_t N> inline std::array<ContactPoint,N> soa_load(const ContactSoA& q,const std::array<std::size_t,N>& js) noexcept {
    std::array<ContactPoint,N> p{};for(std::size_t i=0;i<N;++i)for(unsigned t=0;t<3;++t)p[i][t]=q.axis(t)[js[i]];return p;
}
inline ContactBatch soa_scalar4(const ContactPoint& p,const ContactSoA& q,const std::array<std::size_t,4>& js,std::int64_t r) noexcept {return scalar_contacts4(p,soa_load(q,js),r);}
inline ContactBatch8 soa_scalar8(const ContactPoint& p,const ContactSoA& q,const std::array<std::size_t,8>& js,std::int64_t r) noexcept {return scalar_contacts8(p,soa_load(q,js),r);}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
__attribute__((target("avx2"))) inline ContactBatch soa_avx2(const ContactPoint& p,const ContactSoA& q,const std::array<std::size_t,4>& js,std::int64_t r) noexcept {
    auto idx=_mm256_set_epi64x(js[3],js[2],js[1],js[0]);auto hi=_mm256_set1_epi64x(r),lo=_mm256_set1_epi64x(-r);
    auto valid=_mm256_set1_epi64x(-1),sum=_mm256_setzero_si256();
    for(unsigned t=0;t<3;++t){
        auto d=_mm256_sub_epi64(_mm256_set1_epi64x(p[t]),_mm256_i64gather_epi64(q.axis(t),idx,8));
        auto ok=_mm256_and_si256(_mm256_cmpgt_epi64(hi,d),_mm256_cmpgt_epi64(d,lo));valid=_mm256_and_si256(valid,ok);
        auto safe=_mm256_and_si256(d,ok);sum=_mm256_add_epi64(sum,_mm256_mul_epi32(safe,safe));
    }
    valid=_mm256_and_si256(valid,_mm256_cmpgt_epi64(_mm256_set1_epi64x(r*r),sum));
    ContactBatch out;out.mask=static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(valid)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.distance2.data()),_mm256_and_si256(sum,valid));return out;
}
__attribute__((target("avx512f"))) inline ContactBatch8 soa_avx512(const ContactPoint& p,const ContactSoA& q,const std::array<std::size_t,8>& js,std::int64_t r) noexcept {
    auto idx=_mm512_set_epi64(js[7],js[6],js[5],js[4],js[3],js[2],js[1],js[0]);auto hi=_mm512_set1_epi64(r),lo=_mm512_set1_epi64(-r);
    __mmask8 valid=0xff;auto sum=_mm512_setzero_si512();
    for(unsigned t=0;t<3;++t){
        auto d=_mm512_sub_epi64(_mm512_set1_epi64(p[t]),_mm512_i64gather_epi64(idx,q.axis(t),8));
        auto ok=_mm512_cmp_epi64_mask(d,lo,_MM_CMPINT_GT)&_mm512_cmp_epi64_mask(d,hi,_MM_CMPINT_LT);valid&=ok;
        auto safe=_mm512_maskz_mov_epi64(ok,d);sum=_mm512_add_epi64(sum,_mm512_maskz_mul_epi32(ok,safe,safe));
    }
    valid&=_mm512_cmp_epi64_mask(sum,_mm512_set1_epi64(r*r),_MM_CMPINT_LT);
    ContactBatch8 out;out.mask=valid;_mm512_storeu_si512(out.distance2.data(),_mm512_maskz_mov_epi64(valid,sum));return out;
}
#endif
using SoAFilter4=decltype(&soa_scalar4);using SoAFilter8=decltype(&soa_scalar8);
inline SoAFilter4 select_soa4(bool enable) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    if(enable&&contact_avx2_available())return soa_avx2;
#else
    (void)enable;
#endif
    return soa_scalar4;
}
inline SoAFilter8 select_soa8(bool enable) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    if(enable&&contact_avx512_available())return soa_avx512;
#else
    (void)enable;
#endif
    return soa_scalar8;
}
}

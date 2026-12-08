#pragma once
#include <array>
#include <cstdint>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define MANTI_CONTACT_AVX2 1
#else
#define MANTI_CONTACT_AVX2 0
#endif
namespace manti::detail {
using ContactPoint = std::array<std::int64_t, 3>;
struct ContactBatch { unsigned mask=0; std::array<std::int64_t,4> distance2{}; };
// Internal lattice contract: abs(coordinate)<=2^40, 1<=r<=2^20.
// Inactive lanes have no meaningful distance; active distances are exact.
inline ContactBatch scalar_contacts4(const ContactPoint& p, const std::array<ContactPoint,4>& q, std::int64_t r) noexcept {
    ContactBatch out;
    for(unsigned i=0;i<4;++i){
        std::int64_t sum=0;
        for(unsigned t=0;t<3;++t){
            const auto d=p[t]-q[i][t];
            if(d<=-r || d>=r){sum=r*r;break;}
            sum+=d*d;
        }
        if(sum<r*r){out.mask|=1u<<i;out.distance2[i]=sum;}
    }
    return out;
}
inline bool contact_avx2_available() noexcept {
#if MANTI_CONTACT_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
#if MANTI_CONTACT_AVX2
__attribute__((target("avx2"))) inline ContactBatch avx2_contacts4(const ContactPoint& p, const std::array<ContactPoint,4>& q, std::int64_t r) noexcept {
    const auto hi=_mm256_set1_epi64x(r), lo=_mm256_set1_epi64x(-r);
    auto valid=_mm256_set1_epi64x(-1), sum=_mm256_setzero_si256();
    for(unsigned t=0;t<3;++t){
        const auto d=_mm256_sub_epi64(_mm256_set1_epi64x(p[t]),_mm256_set_epi64x(q[3][t],q[2][t],q[1][t],q[0][t]));
        const auto ok=_mm256_and_si256(_mm256_cmpgt_epi64(hi,d),_mm256_cmpgt_epi64(d,lo));
        valid=_mm256_and_si256(valid,ok);
        const auto safe=_mm256_and_si256(d,ok);
        sum=_mm256_add_epi64(sum,_mm256_mul_epi32(safe,safe));
    }
    valid=_mm256_and_si256(valid,_mm256_cmpgt_epi64(_mm256_set1_epi64x(r*r),sum));
    ContactBatch out;
    out.mask=static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(valid)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.distance2.data()),_mm256_and_si256(sum,valid));
    return out;
}
#endif
using ContactFilter = ContactBatch(*)(const ContactPoint&,const std::array<ContactPoint,4>&,std::int64_t) noexcept;
inline ContactFilter select_contact_filter(bool enable) noexcept {
#if MANTI_CONTACT_AVX2
    if(enable && contact_avx2_available()) return avx2_contacts4;
#else
    (void)enable;
#endif
    return scalar_contacts4;
}
}
#undef MANTI_CONTACT_AVX2

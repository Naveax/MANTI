#pragma once
#include "contact_filter.hpp"
namespace manti::detail {
struct ContactBatch8 { unsigned mask=0; std::array<std::int64_t,8> distance2{}; };
using ContactPoints8=std::array<ContactPoint,8>;
inline ContactBatch8 scalar_contacts8(const ContactPoint& p,const ContactPoints8& q,std::int64_t r) noexcept {
    ContactBatch8 out;
    for(unsigned half=0;half<2;++half){
        std::array<ContactPoint,4> part{q[4*half],q[4*half+1],q[4*half+2],q[4*half+3]};
        auto b=scalar_contacts4(p,part,r);out.mask|=b.mask<<(4*half);
        for(unsigned i=0;i<4;++i)out.distance2[4*half+i]=b.distance2[i];
    }
    return out;
}
inline bool contact_avx512_available() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
// Same validated coordinate/radius contract as contact_filter.hpp.
__attribute__((target("avx512f"))) inline ContactBatch8 avx512_contacts8(const ContactPoint& p,const ContactPoints8& q,std::int64_t r) noexcept {
    auto hi=_mm512_set1_epi64(r),lo=_mm512_set1_epi64(-r);
    __mmask8 valid=0xff;auto sum=_mm512_setzero_si512();
    for(unsigned t=0;t<3;++t){
        auto d=_mm512_sub_epi64(_mm512_set1_epi64(p[t]),_mm512_set_epi64(q[7][t],q[6][t],q[5][t],q[4][t],q[3][t],q[2][t],q[1][t],q[0][t]));
        auto ok=_mm512_cmp_epi64_mask(d,lo,_MM_CMPINT_GT)&_mm512_cmp_epi64_mask(d,hi,_MM_CMPINT_LT);
        valid&=ok;
        auto safe=_mm512_maskz_mov_epi64(ok,d);
        sum=_mm512_add_epi64(sum,_mm512_maskz_mul_epi32(ok,safe,safe));
    }
    valid&=_mm512_cmp_epi64_mask(sum,_mm512_set1_epi64(r*r),_MM_CMPINT_LT);
    ContactBatch8 out;out.mask=valid;
    _mm512_storeu_si512(out.distance2.data(),_mm512_maskz_mov_epi64(valid,sum));
    return out;
}
#endif
using ContactFilter8=ContactBatch8(*)(const ContactPoint&,const ContactPoints8&,std::int64_t) noexcept;
inline ContactFilter8 select_contact_filter8(bool enable) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    if(enable&&contact_avx512_available())return avx512_contacts8;
#else
    (void)enable;
#endif
    return scalar_contacts8;
}
}

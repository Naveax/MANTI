#pragma once
#include "../v160/liveness.hpp"
namespace manti::dag175 {
#if defined(__SIZEOF_INT128__)
using W=dag102::W;using U=dag102::U;
inline U magnitude(W x) noexcept{return x<0?U(0)-static_cast<U>(x):static_cast<U>(x);}
inline void set_unsigned128(mpz_ptr out,U x){
    const std::uint64_t words[2]={static_cast<std::uint64_t>(x),static_cast<std::uint64_t>(x>>64)};
    mpz_import(out,words[1]?2:1,-1,sizeof(words[0]),0,0,words);
}
// Only wide numerator / word denominator. Preserve output on rejection.
// Unsigned arithmetic also covers signed128 minimum.
inline bool reduce_wide_word(mpq_ptr out,W n,W d){
    if(d==0)return false;
    U an=magnitude(n),ad=magnitude(d);
    constexpr auto max=std::numeric_limits<unsigned long>::max();
    if(an<=max||ad>max)return false;
    auto b=static_cast<unsigned long>(ad);
    if(b!=1){
        const auto g=std::gcd(static_cast<unsigned long>(an%b),b);
        an/=g;b/=g;
    }
    set_unsigned128(mpq_numref(out),an);
    mpz_set_ui(mpq_denref(out),b);
    if((n<0)!=(d<0))mpz_neg(mpq_numref(out),mpq_numref(out));
    return true;
}
#endif
// Caller owns q and passes a nonzero denominator. Reject without mutation
// when the magnitude does not fit unsigned long. mpz_get_ui returns abs.
inline bool reduce_gmp_word(mpq_ptr q){
    auto n=mpq_numref(q),d=mpq_denref(q);
    if(mpz_sgn(d)==0||mpz_sizeinbase(d,2)>std::numeric_limits<unsigned long>::digits)return false;
    const auto b=mpz_get_ui(d);
    const bool negative=mpz_sgn(d)<0;
    const auto g=b==1?1ul:std::gcd(mpz_fdiv_ui(n,b),b);
    if(g!=1)mpz_divexact_ui(n,n,g);
    if(negative)mpz_neg(n,n);
    mpz_set_ui(d,b/g);
    return true;
}
// Independent hand-specialized exact integer GMP competitor for the fixed
// benchmark expressions. All conversions and canonicalization included.
inline dag102::Q direct_integer_formula(const dag102::Q& x,const dag102::Q& y,unsigned kind){
    using dag102::Z;using dag102::Q;
    if(kind>2)throw std::invalid_argument("formula kind");
    const Z a=x.get_num(),b=x.get_den(),c=y.get_num(),d=y.get_den();
    if(b==0||d==0)throw std::domain_error("zero denominator");
    const Z ac=a*c,bd=b*d;
    Z num=3*ac+4095*b*(d-6*c),den=12288*bd;
    if(kind==1){num*=a*d+b*c;den*=bd;}
    else if(kind==2){num=num*bd+12288*ac*ac;den*=bd;}
    Q result(num,den);result.canonicalize();return result;
}
}

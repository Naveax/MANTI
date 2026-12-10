#pragma once
#include "../v172/matrix.hpp"
namespace manti::matrix173 {
using manti::matrix172::I;
using manti::matrix172::Values;
using manti::matrix172::Shape;
using manti::matrix172::PairWords;
using manti::matrix172::Narrow;
// Explicit experimental tile choice, not an adaptive or default dispatcher.
template<unsigned R>
inline Values multiply(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
    static_assert(R==2 || R==4);
    manti::matrix172::validate(s,a,b);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if(allow_avx2 && manti::matrix172::avx2_available() && s.k>=2 && s.n>=8){
        I ma=0,mb=0;
        for(auto v:a){I x=v<0?-v:v;if(x>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);ma=std::max(ma,x);}
        for(auto v:b){I x=v<0?-v:v;if(x>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);mb=std::max(mb,x);}
        const auto pairs=s.k/2,stride=2*s.n;
        const I bound=2*ma*mb;
        // Multi-chunk four-row would need 12 accumulators before scratch.
        // Retain the proven two-row kernel for that case.
        if(bound && I(pairs)>INT32_MAX/bound)
            return manti::matrix172::paired_unchecked(s,a,b,true,true,isa);
        PairWords ap(s.m*pairs); Narrow bp(pairs*stride);
        for(std::size_t i=0;i<s.m;++i)for(std::size_t p=0;p<pairs;++p)
            ap[i*pairs+p]=std::int32_t(a[i*s.k+2*p+1])*65536+std::uint16_t(a[i*s.k+2*p]);
        for(std::size_t p=0;p<pairs;++p)for(std::size_t j=0;j<s.n;++j){
            bp[p*stride+2*j]=static_cast<std::int16_t>(b[2*p*s.n+j]);
            bp[p*stride+2*j+1]=static_cast<std::int16_t>(b[(2*p+1)*s.n+j]);
        }
        Values c(s.m*s.n);std::size_t i=0;
        bool four=false;
        if constexpr(R==4) for(;i+4<=s.m;i+=4){
            manti::matrix172::paired_rows<4,true>(s,a,b,ap,bp,c,i,pairs);four=true;
        }
        for(;i+2<=s.m;i+=2)manti::matrix172::paired_rows<2,true>(s,a,b,ap,bp,c,i,pairs);
        for(;i<s.m;++i)manti::matrix172::paired_rows<1,true>(s,a,b,ap,bp,c,i,pairs);
        isa=four?12u:10u+(s.m>=2);return c;
    }
#endif
    return manti::matrix172::paired_unchecked(s,a,b,allow_avx2,true,isa);
}
}

#pragma once
#include "../v89/geometry.hpp"
#include <cfenv>
#include <cfloat>
#include <cmath>
namespace manti::geometry101 {
using geometry89::I;using geometry89::Case3;
using Rows=std::vector<Case3>;using Signs=std::vector<int>;
enum class Mode{fixed,filtered,adaptive};
struct Stats{std::size_t native64=0,certified=0,fixed=0,gmp=0;};
#if defined(__SIZEOF_INT128__)
using U=std::uint64_t;using W=unsigned __int128;
struct Diff{U mag;bool neg;};
inline Diff diff(I a,I b)noexcept{
    // Compare signed coordinates first, then subtract modulo 2^64.
    // Magnitude of any signed64 difference is at most 2^64-1.
    return a>=b?Diff{U(a)-U(b),false}:Diff{U(b)-U(a),true};
}
struct Accumulator{
    std::array<U,4> limb{};
    void triple(Diff a,Diff b,Diff c,bool minus)noexcept{
        W ab=W(a.mag)*b.mag;
        W lo=W(U(ab))*c.mag;
        W hi=W(U(ab>>64))*c.mag+(lo>>64);
        U term[4]={U(lo),U(hi),U(hi>>64),0};
        // The sum of six signed triple products has magnitude < 6*2^192.
        // Modulo 2^256 accumulation therefore preserves the true sign.
        if(a.neg^b.neg^c.neg^minus){
            U borrow=0;
            for(unsigned i=0;i<4;++i){U x=limb[i],y=term[i],v=x-y;limb[i]=v-borrow;borrow=U(x<y)|U(v<borrow);}
        }else{
            W carry=0;
            for(unsigned i=0;i<4;++i){W s=W(limb[i])+term[i]+carry;limb[i]=U(s);carry=s>>64;}
        }
    }
    int sign()const noexcept{
        return limb[3]>>63?-1:(limb[0]|limb[1]|limb[2]|limb[3])?1:0;
    }
};
inline int fixed3(const Case3& a)noexcept{
    auto x=diff(a[1][0],a[0][0]),y=diff(a[1][1],a[0][1]),z=diff(a[1][2],a[0][2]);
    auto u=diff(a[2][0],a[0][0]),v=diff(a[2][1],a[0][1]),w=diff(a[2][2],a[0][2]);
    auto p=diff(a[3][0],a[0][0]),q=diff(a[3][1],a[0][1]),r=diff(a[3][2],a[0][2]);
    Accumulator s;
    s.triple(x,v,r,false);s.triple(x,w,q,true);
    s.triple(y,u,r,true);s.triple(y,w,p,false);
    s.triple(z,u,q,false);s.triple(z,v,p,true);
    return s.sign();
}
#endif
inline bool filter_available()noexcept{
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0) || FLT_EVAL_METHOD != 0
    return false;
#else
    return std::numeric_limits<double>::is_iec559&&std::numeric_limits<double>::radix==2&&
        std::numeric_limits<double>::digits==53&&std::numeric_limits<double>::max_exponent>=256&&
        std::fegetround()==FE_TONEAREST;
#endif
}
// Proof (binary64 nearest, no fast-math): coordinates <=2^63, conversion
// error <=2^11 even allowing either adjacent representable value.
// Differences <=2^64 with total absolute error <=2^13; rounded differences
// <=2^64. Each true vs rounded triple differs by <=3*2^141.
// Two multiplications contribute <=2^141 additional error per triple.
// Six triple terms, five additions: each addition error <=2^143
// (partial magnitude <2^196). Total <2^149; use strict 2^150 threshold.
// Fused multiply-add reduces intermediate rounding, also inside this bound.
// No exponent under/overflow: converted coordinates and differences integral,
// products have magnitude <=2^192. Uncertain/zero signs never accepted.
inline int certified3(const Case3& a)noexcept{
    double x=double(a[1][0])-double(a[0][0]),y=double(a[1][1])-double(a[0][1]),z=double(a[1][2])-double(a[0][2]);
    double u=double(a[2][0])-double(a[0][0]),v=double(a[2][1])-double(a[0][1]),w=double(a[2][2])-double(a[0][2]);
    double p=double(a[3][0])-double(a[0][0]),q=double(a[3][1])-double(a[0][1]),r=double(a[3][2])-double(a[0][2]);
    double d=x*v*r-x*w*q-y*u*r+y*w*p+z*u*q-z*v*p;
    constexpr double bound=0x1p150;
    return d>bound?1:d< -bound?-1:0;
}
inline Signs batch3(const Rows& rows,Mode mode=Mode::adaptive,Stats* evidence=nullptr){
    if(mode!=Mode::fixed&&mode!=Mode::filtered&&mode!=Mode::adaptive)throw std::invalid_argument("geometry101 mode");
    bool filter=mode!=Mode::fixed&&filter_available();Stats s;Signs out;out.reserve(rows.size());
    for(auto& a:rows){
        if(mode==Mode::adaptive&&geometry89::small(a,geometry89::bound3)){
            out.push_back(geometry89::small3(a));++s.native64;continue;
        }
        if(filter){int sign=certified3(a);if(sign){out.push_back(sign);++s.certified;continue;}}
#if defined(__SIZEOF_INT128__)
        out.push_back(fixed3(a));++s.fixed;
#else
        out.push_back(geometry71::orientation3(a[0],a[1],a[2],a[3],geometry71::Mode::gmp));++s.gmp;
#endif
    }
    if(evidence)*evidence=s;return out;
}
}

#pragma once
#include "../v71/geometry.hpp"
#include <vector>
namespace manti::geometry89 {
using geometry71::I;using geometry71::P2;using geometry71::P3;using geometry71::Location;
using Case3=std::array<P3<I>,4>;
using Case2=std::array<P2<I>,3>;
struct Stats {std::size_t native64=0,other=0;bool batch64=false;};
enum class Mode {per_case,batch_probe};
inline constexpr I bound3=I(1)<<19,bound2=I(1)<<29;
// Unsigned addition is defined modulo 2^64, including INT64_MIN/MAX.
// All accepted coordinates lie in [-bound,bound), so each 3D difference
// has magnitude < 2^20 and all six triple products sum in magnitude < 2^63.
// For 2D each difference < 2^30 and determinant magnitude < 2^61.
template<std::size_t N,std::size_t K> inline std::uint64_t biased_or(const std::array<std::array<I,N>,K>& p,I bound)noexcept{
    std::uint64_t bits=0;
    for(auto& v:p)for(I x:v)bits|=static_cast<std::uint64_t>(x)+static_cast<std::uint64_t>(bound);
    return bits;
}
template<std::size_t N,std::size_t K> inline bool small(const std::array<std::array<I,N>,K>& p,I bound)noexcept{
    return biased_or(p,bound)<static_cast<std::uint64_t>(bound)*2;
}
inline int small3(const Case3& a)noexcept{return geometry71::sign(geometry71::det3(a[0],a[1],a[2],a[3]));}
inline int small2(const Case2& a)noexcept{return geometry71::sign(geometry71::det2(a[0],a[1],a[2]));}
inline int orientation3(const Case3& a,Stats* stats=nullptr){
    if(small(a,bound3)){if(stats)++stats->native64;return small3(a);}
    if(stats)++stats->other;
    return geometry71::orientation3(a[0],a[1],a[2],a[3]);
}
inline int orientation2(const Case2& a,Stats* stats=nullptr){
    if(small(a,bound2)){if(stats)++stats->native64;return small2(a);}
    if(stats)++stats->other;
    return geometry71::orientation2(a[0],a[1],a[2]);
}
template<std::size_t N> inline int compare_distance(const std::array<std::array<I,N>,4>& a,Stats* stats=nullptr){
    static_assert(N==2||N==3,"dimension");
    // Each squared difference < 2^60; sum of at most three fits signed64.
    if(small(a,bound2)){if(stats)++stats->native64;auto x=geometry71::dist2(a[0],a[1]),y=geometry71::dist2(a[2],a[3]);return (x>y)-(x<y);}
    if(stats)++stats->other;
    return geometry71::compare_distance(a[0],a[1],a[2],a[3]);
}
inline bool intersects(const std::array<P2<I>,4>& a,Stats* stats=nullptr){
    if(small(a,bound2)){if(stats)++stats->native64;return geometry71::segments(a[0],a[1],a[2],a[3]);}
    if(stats)++stats->other;
    return geometry71::intersects(a[0],a[1],a[2],a[3]);
}
inline Location locate(const std::array<P2<I>,4>& a,Stats* stats=nullptr){
    if(small(a,bound2)){if(stats)++stats->native64;return geometry71::triangle(a[0],a[1],a[2],a[3]);}
    if(stats)++stats->other;
    return geometry71::locate(a[0],a[1],a[2],a[3]);
}
inline std::vector<int> batch3(const std::vector<Case3>& rows,Mode mode=Mode::batch_probe,Stats* evidence=nullptr){
    if(mode!=Mode::batch_probe&&mode!=Mode::per_case)throw std::invalid_argument("geometry mode");
    Stats s;std::vector<int> out(rows.size());
    // Validate the actual immutable input each call, never trust a cached range.
    // A whole-batch proof enables a branch-free exact native loop.
    if(mode==Mode::batch_probe){
        std::uint64_t bits=0;
        for(const auto& a:rows)bits|=biased_or(a,bound3);
        if(bits<static_cast<std::uint64_t>(bound3)*2){
            for(std::size_t i=0;i<rows.size();++i)out[i]=small3(rows[i]);
            s.native64=rows.size();s.batch64=true;if(evidence)*evidence=s;return out;
        }
    }
    for(std::size_t i=0;i<rows.size();++i)out[i]=orientation3(rows[i],&s);
    if(evidence)*evidence=s;return out;
}
}

#pragma once
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
namespace manti::cuda58 {
using I=std::int64_t;
struct Point { I x,y,z; }; // POD: shared CUDA tiles require trivial initialization.
inline bool operator==(const Point& a,const Point& b) noexcept{return a.x==b.x&&a.y==b.y&&a.z==b.z;}
inline bool operator!=(const Point& a,const Point& b) noexcept{return !(a==b);}
inline constexpr I coordinate_limit=I(1)<<40;
inline constexpr I radius_limit=I(1)<<20;
inline void validate(const std::vector<Point>& points,I r){
    if(r<=0||r>radius_limit)throw std::invalid_argument("radius");
    // V50 bound N*4*R^3 <= INT64_MAX, without overflowing the check.
    const auto max_n=static_cast<std::uint64_t>(std::numeric_limits<I>::max())/4/
        static_cast<std::uint64_t>(r)/static_cast<std::uint64_t>(r)/static_cast<std::uint64_t>(r);
    if(points.size()>max_n||points.size()>std::numeric_limits<std::size_t>::max()/sizeof(Point))
        throw std::range_error("force or allocation bound");
    for(const auto& p:points)for(I x:{p.x,p.y,p.z})if(x< -coordinate_limit||x>coordinate_limit)throw std::range_error("coordinate");
}
#if defined(__CUDACC__)
#define MANTI_HD __host__ __device__
#else
#define MANTI_HD
#endif
// Validated lattice only. Strict contact radius; every integer intermediate fits.
MANTI_HD inline Point contribution(Point a,Point b,I r) noexcept{
    const I x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
    if(x<=-r||x>=r||y<=-r||y>=r||z<=-r||z>=r)return {};
    const I d2=x*x+y*y+z*z,rr=r*r;
    if(d2>=rr)return {};
    const I m=rr-d2;return {m*x,m*y,m*z};
}
MANTI_HD inline void add(Point& a,Point b) noexcept {a.x+=b.x;a.y+=b.y;a.z+=b.z;}
#undef MANTI_HD
// Independent unordered-pair traversal, exact equal/opposite forces.
inline std::vector<Point> cpu_reference(const std::vector<Point>& p,I r){
    validate(p,r);std::vector<Point> out(p.size());
    for(std::size_t i=0;i<p.size();++i)for(std::size_t j=i+1;j<p.size();++j){
        const auto f=contribution(p[i],p[j],r);add(out[i],f);add(out[j],{-f.x,-f.y,-f.z});
    }
    return out;
}
}

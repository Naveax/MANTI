#pragma once
#include "../v89/geometry.hpp"
namespace manti::geometry113 {
using geometry71::I;using geometry71::Z;using geometry71::Location;
using Point=geometry71::P2<I>;using Triangle=std::array<Point,3>;
using Queries=std::vector<Point>;using Locations=std::vector<Location>;
struct Stats{std::size_t rejected=0,native=0,gmp=0,degenerate=0;};
enum class Mode{adaptive,gmp};
inline bool difference(I a,I b,I& out)noexcept{
    constexpr std::uint64_t limit=UINT64_C(1)<<30;
    const bool negative=a<b;
    auto mag=negative?std::uint64_t(b)-std::uint64_t(a):std::uint64_t(a)-std::uint64_t(b);
    if(mag>limit)return false;
    out=negative?-I(mag):I(mag);return true;
}
class Prepared{
    struct Edge{Point origin;I dx=0,dy=0;Z wx,wy;};
    std::array<Edge,3> edges_;
    Point lo_,hi_;int orientation_=0;bool compact_=true;
    bool outside(const Point& p)const noexcept{
        return p[0]<lo_[0]||p[0]>hi_[0]||p[1]<lo_[1]||p[1]>hi_[1];
    }
    Location wide(const Point& p)const{
        auto x=geometry71::integer(p[0]),y=geometry71::integer(p[1]);bool boundary=false;
        for(const auto& e:edges_){
            Z v=e.wx*(y-geometry71::integer(e.origin[1]))-e.wy*(x-geometry71::integer(e.origin[0]));
            int s=mpz_sgn(v.get_mpz_t())*orientation_;
            if(s<0)return Location::outside;
            boundary|=s==0;
        }
        return boundary?Location::boundary:Location::inside;
    }
public:
    explicit Prepared(const Triangle& t):lo_(t[0]),hi_(t[0]){
        for(const auto& p:t)for(unsigned j=0;j<2;++j){lo_[j]=std::min(lo_[j],p[j]);hi_[j]=std::max(hi_[j],p[j]);}
        orientation_=geometry71::orientation2(t[0],t[1],t[2]);
        for(unsigned j=0;j<2;++j){I span;compact_ &= difference(hi_[j],lo_[j],span);}
        for(unsigned i=0;i<3;++i){
            auto& e=edges_[i];e.origin=t[i];const auto& b=t[(i+1)%3];
            e.wx=geometry71::integer(b[0])-geometry71::integer(e.origin[0]);
            e.wy=geometry71::integer(b[1])-geometry71::integer(e.origin[1]);
            if(compact_){difference(b[0],e.origin[0],e.dx);difference(b[1],e.origin[1],e.dy);}
        }
    }
    bool compact()const noexcept{return compact_;}
    Locations locate(const Queries& queries,Mode mode=Mode::adaptive,Stats* evidence=nullptr)const{
        if(mode!=Mode::adaptive&&mode!=Mode::gmp)throw std::invalid_argument("triangle mode");
        Stats stats;Locations out;out.reserve(queries.size());
        for(const auto& p:queries){
            // Degenerate takes precedence over AABB rejection, matching V71.
            if(!orientation_){out.push_back(Location::degenerate);++stats.degenerate;continue;}
            if(outside(p)){out.push_back(Location::outside);++stats.rejected;continue;}
            if(compact_&&mode==Mode::adaptive){
                // All vertices and accepted query lie in an AABB of span
                // <=2^30 on both axes. Differences fit signed64; each
                // product <=2^60, difference <=2^61. No signed overflow.
                bool boundary=false,exterior=false;
                for(const auto& e:edges_){
                    auto d=e.dx*(p[1]-e.origin[1])-e.dy*(p[0]-e.origin[0]);
                    int s=geometry71::sign(d)*orientation_;
                    if(s<0){exterior=true;break;}boundary|=s==0;
                }
                out.push_back(exterior?Location::outside:boundary?Location::boundary:Location::inside);++stats.native;
            }else{out.push_back(wide(p));++stats.gmp;}
        }
        if(evidence)*evidence=stats;return out;
    }
};
}

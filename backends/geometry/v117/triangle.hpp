#pragma once
#include "../v113/triangle.hpp"
#include <boost/multiprecision/cpp_int.hpp>
namespace manti::geometry117 {
using geometry113::I;using geometry113::Point;using geometry113::Triangle;
using geometry113::Queries;using geometry113::Locations;using geometry113::Location;
using Wide=boost::multiprecision::int256_t;
enum class Mode{adaptive,fixed};
struct Stats{std::size_t rejected=0,native=0,fixed=0,degenerate=0;};
template<class T> struct Edge{T x,y,c;};
template<class T> std::array<Edge<T>,3> coefficients(const Triangle& t,int orientation){
    std::array<Edge<T>,3> e;
    for(unsigned i=0;i<3;++i){
        auto a=t[i],b=t[(i+1)%3];T x=T(a[1])-T(b[1]),y=T(b[0])-T(a[0]);
        // Query coordinates relative to vertex 0, coefficients oriented inward.
        T u=T(a[0])-T(t[0][0]),v=T(a[1])-T(t[0][1]);
        T c=-(x*u+y*v);
        if(orientation<0){x=-x;y=-y;c=-c;}
        e[i]={x,y,c};
    }return e;
}
template<class T> Location classify(const std::array<Edge<T>,3>& e,T x,T y){
    T a=e[0].x*x+e[0].y*y+e[0].c;
    T b=e[1].x*x+e[1].y*y+e[1].c;
    T c=e[2].x*x+e[2].y*y+e[2].c;
    if(a<0||b<0||c<0)return Location::outside;
    return a==0||b==0||c==0?Location::boundary:Location::inside;
}
class Prepared{
    Point base_,lo_,hi_;int orientation_=0;unsigned tier_=0;
    std::array<Edge<I>,3> small_{};
#if defined(__SIZEOF_INT128__)
    std::array<Edge<__int128>,3> medium_{};
#endif
    std::array<Edge<Wide>,3> wide_{};
    bool outside(const Point& p)const noexcept{
        return p[0]<lo_[0]||p[0]>hi_[0]||p[1]<lo_[1]||p[1]>hi_[1];
    }
    template<class T> Locations run(const Queries& q,const std::array<Edge<T>,3>& e,Stats& s,bool fixed)const{
        Locations out;out.reserve(q.size());
        for(const auto& p:q){
            if(outside(p)){out.push_back(Location::outside);++s.rejected;continue;}
            out.push_back(classify(e,T(p[0])-T(base_[0]),T(p[1])-T(base_[1])));
            if(fixed)++s.fixed;else ++s.native;
        }return out;
    }
public:
    explicit Prepared(const Triangle& t):base_(t[0]),lo_(t[0]),hi_(t[0]){
        for(auto p:t)for(unsigned j=0;j<2;++j){lo_[j]=std::min(lo_[j],p[j]);hi_[j]=std::max(hi_[j],p[j]);}
        auto x=geometry71::convert<Wide>(t[0]),y=geometry71::convert<Wide>(t[1]),z=geometry71::convert<Wide>(t[2]);
        orientation_=geometry71::sign(geometry71::det2(x,y,z));
        auto span=std::max(std::uint64_t(hi_[0])-std::uint64_t(lo_[0]),std::uint64_t(hi_[1])-std::uint64_t(lo_[1]));
        // Accepted query in AABB implies all relative differences <=span.
        // Each coefficient product <=span^2; four such products bound
        // a whole edge expression. 2^30 -> 2^62, 2^62 -> 2^126.
        // Full signed64 domain: span < 2^64, expression < 2^130,
        // far below signed-magnitude 256-bit capacity.
        wide_=coefficients<Wide>(t,orientation_);
        if(span<=(UINT64_C(1)<<30)){tier_=1;small_=coefficients<I>(t,orientation_);}
#if defined(__SIZEOF_INT128__)
        else if(span<=(UINT64_C(1)<<62)){tier_=2;medium_=coefficients<__int128>(t,orientation_);}
#endif
    }
    unsigned tier()const noexcept{return tier_;}
    Locations locate(const Queries& q,Mode mode=Mode::adaptive,Stats* evidence=nullptr)const{
        if(mode!=Mode::adaptive&&mode!=Mode::fixed)throw std::invalid_argument("fixed triangle mode");
        Stats s;Locations out;
        if(!orientation_){out.assign(q.size(),Location::degenerate);s.degenerate=q.size();}
        else if(mode==Mode::adaptive&&tier_==1)out=run(q,small_,s,false);
#if defined(__SIZEOF_INT128__)
        else if(mode==Mode::adaptive&&tier_==2)out=run(q,medium_,s,false);
#endif
        else out=run(q,wide_,s,true);
        if(evidence)*evidence=s;return out;
    }
};
}

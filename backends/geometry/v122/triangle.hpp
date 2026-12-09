#pragma once
#include "../v117/triangle.hpp"
namespace manti::geometry122 {
using geometry117::I;using geometry117::Point;using geometry117::Triangle;
using geometry117::Queries;using geometry117::Locations;using geometry117::Location;
using U=std::uint64_t;
struct Magnitude{U value;bool negative;};
inline Magnitude difference(I a,I b)noexcept{
    return a<b?Magnitude{U(b)-U(a),true}:Magnitude{U(a)-U(b),false};
}
struct Product{U hi,lo;};
inline Product portable_product(U a,U b)noexcept{
    constexpr U mask=UINT64_C(0xffffffff);
    const U a0=a&mask,a1=a>>32,b0=b&mask,b1=b>>32;
    const U x=a0*b0,y=a1*b0+(x>>32),z=a0*b1+(y&mask);
    return {a1*b1+(y>>32)+(z>>32),(z<<32)|(x&mask)};
}
inline Product native_product(U a,U b)noexcept{
#if defined(__SIZEOF_INT128__)
    auto v=static_cast<unsigned __int128>(a)*b;return {U(v>>64),U(v)};
#else
    return portable_product(a,b);
#endif
}
inline int compare(Product a,Product b)noexcept{
    return a.hi!=b.hi?(a.hi>b.hi?1:-1):(a.lo>b.lo)-(a.lo<b.lo);
}
template<bool Portable> inline int determinant_sign(Magnitude a,Magnitude b,Magnitude c,Magnitude d)noexcept{
    // sign(a*b-c*d): each absolute product fits 128 unsigned bits.
    // Opposite product signs determine the answer without adding magnitudes.
    // Same signs require only a lexicographic magnitude comparison.
    const int s=a.value&&b.value?(a.negative==b.negative?1:-1):0;
    const int t=c.value&&d.value?(c.negative==d.negative?1:-1):0;
    if(s!=t)return (s>t)-(s<t);
    if(!s)return 0;
    const auto x=Portable?portable_product(a.value,b.value):native_product(a.value,b.value);
    const auto y=Portable?portable_product(c.value,d.value):native_product(c.value,d.value);
    return s*compare(x,y);
}
struct Edge{Point origin;Magnitude dx,dy;};
inline Edge edge(Point a,Point b)noexcept{return {a,difference(b[0],a[0]),difference(b[1],a[1])};}
template<bool Portable> inline int orient(const Edge& e,Point p)noexcept{
    return determinant_sign<Portable>(e.dx,difference(p[1],e.origin[1]),e.dy,difference(p[0],e.origin[0]));
}
enum class Mode{native,portable};
struct Stats{std::size_t rejected=0,native=0,portable=0,degenerate=0;};
class Prepared{
    std::array<Edge,3> edges_;Point lo_,hi_;int orientation_;
    template<bool Portable> Locations run(const Queries& q,Stats& s)const{
        Locations out;out.reserve(q.size());
        for(auto p:q){
            if(p[0]<lo_[0]||p[0]>hi_[0]||p[1]<lo_[1]||p[1]>hi_[1]){out.push_back(Location::outside);++s.rejected;continue;}
            bool boundary=false,exterior=false;
            for(auto& e:edges_){
                int v=orientation_*orient<Portable>(e,p);
                if(v<0){exterior=true;break;}boundary|=v==0;
            }
            out.push_back(exterior?Location::outside:boundary?Location::boundary:Location::inside);
            if constexpr(Portable)++s.portable;else ++s.native;
        }return out;
    }
public:
    explicit Prepared(const Triangle& t):edges_{edge(t[0],t[1]),edge(t[1],t[2]),edge(t[2],t[0])},
        lo_(t[0]),hi_(t[0]),orientation_(orient<true>(edges_[0],t[2])){
        for(auto p:t)for(unsigned j=0;j<2;++j){lo_[j]=std::min(lo_[j],p[j]);hi_[j]=std::max(hi_[j],p[j]);}
    }
    Locations locate(const Queries& q,Mode mode=Mode::native,Stats* evidence=nullptr)const{
        if(mode!=Mode::native&&mode!=Mode::portable)throw std::invalid_argument("sign geometry mode");
        Stats s;Locations out;
        if(!orientation_){out.assign(q.size(),Location::degenerate);s.degenerate=q.size();}
        else if(mode==Mode::native){
#if defined(__SIZEOF_INT128__)
            out=run<false>(q,s);
#else
            out=run<true>(q,s);
#endif
        }else out=run<true>(q,s);
        if(evidence)*evidence=s;return out;
    }
};
}

#pragma once
#include "../v122/triangle.hpp"
#include <variant>
#include <type_traits>
namespace manti::geometry123 {
using geometry122::I;using geometry122::Point;using geometry122::Triangle;
using geometry122::Queries;using geometry122::Locations;using geometry122::Location;
using U=std::uint64_t;
enum class Tier{degenerate,native64,native128,sign_only};
// Called only after a proof of the triangle span. AABB filtering precedes
// query subtraction; four products bound each inward edge expression.
class Prepared{
    template<class T> class Native{
    Point base_,lo_,hi_;std::array<geometry117::Edge<T>,3> edges_;
public:
    Native(const Triangle& t,Point lo,Point hi,int orientation):base_(t[0]),lo_(lo),hi_(hi),
        edges_(geometry117::coefficients<T>(t,orientation)){}
    Locations locate(const Queries& q)const{
        Locations out;out.reserve(q.size());
        for(auto p:q){
            if(p[0]<lo_[0]||p[0]>hi_[0]||p[1]<lo_[1]||p[1]>hi_[1]){
                out.push_back(Location::outside);continue;
            }
            const T x=T(p[0])-T(base_[0]),y=T(p[1])-T(base_[1]);
            // Evaluate every edge independently; no determinant
            // materialization wider than the proven signed domain.
            out.push_back(geometry117::classify(edges_,x,y));
        }return out;
    }
};
    using Small=Native<I>;
#if defined(__SIZEOF_INT128__)
    using Medium=Native<__int128>;
    using Storage=std::variant<std::monostate,Small,Medium,geometry122::Prepared>;
#else
    using Storage=std::variant<std::monostate,Small,geometry122::Prepared>;
#endif
    Storage data_;Tier tier_=Tier::degenerate;
public:
    explicit Prepared(const Triangle& t){
        const int sign=geometry122::orient<true>(geometry122::edge(t[0],t[1]),t[2]);
        if(!sign)return;
        Point lo=t[0],hi=t[0];
        for(auto p:t)for(unsigned j=0;j<2;++j){lo[j]=std::min(lo[j],p[j]);hi[j]=std::max(hi[j],p[j]);}
        const U span=std::max(U(hi[0])-U(lo[0]),U(hi[1])-U(lo[1]));
        if(span<=(UINT64_C(1)<<30)){data_.emplace<Small>(t,lo,hi,sign);tier_=Tier::native64;return;}
#if defined(__SIZEOF_INT128__)
        if(span<=(UINT64_C(1)<<62)){data_.emplace<Medium>(t,lo,hi,sign);tier_=Tier::native128;return;}
#endif
        data_.emplace<geometry122::Prepared>(t);tier_=Tier::sign_only;
    }
    Tier tier()const noexcept{return tier_;}
    Locations locate(const Queries& q)const{
        return std::visit([&](const auto& engine)->Locations{
            using E=std::decay_t<decltype(engine)>;
            if constexpr(std::is_same_v<E,std::monostate>)return Locations(q.size(),Location::degenerate);
            else return engine.locate(q);
        },data_);
    }
};
}

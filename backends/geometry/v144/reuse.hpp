#pragma once
#include "../v143/reuse.hpp"
namespace manti::geometry144 {
using geometry143::I;using geometry143::Point;using geometry143::Triangle;
using geometry143::Queries;using geometry143::Summary;using geometry143::Mode;
using geometry143::RepeatPolicy;using geometry143::native_available;
enum class ReusePolicy{off,always,adaptive};
inline bool admit(const std::vector<Triangle>& ts)noexcept{
    if(ts.size()<2)return false;
    std::array<Triangle,8> keys;
    const auto n=std::min<std::size_t>(keys.size(),ts.size());
    for(std::size_t j=0;j<n;++j){
        const auto span=ts.size()-1,den=n-1;
        const auto i=(span/den)*j+((span%den)*j)/den;
        keys[j]=geometry143::canonical(ts[i]);
        for(std::size_t k=0;k<j;++k)if(keys[j]==keys[k])return true;
    }
    return false;
}
inline geometry143::Plan choose(const std::vector<Triangle>& ts,ReusePolicy policy){
    if(policy!=ReusePolicy::off&&policy!=ReusePolicy::always&&policy!=ReusePolicy::adaptive)
        throw std::invalid_argument("reuse policy");
    if(policy==ReusePolicy::off||ts.size()<2||
       (policy==ReusePolicy::adaptive&&!admit(ts)))return {};
    auto p=geometry143::make_plan(ts,geometry143::IndexMode::sorted);
    if(p.unique.size()==ts.size())return {};
    return p;
}
class Batch{
    geometry143::Plan plan_;
    std::size_t original_;
    geometry142::Batch engine_;
public:
    Batch(Point lo,Point hi,const std::vector<Triangle>& ts,
          ReusePolicy policy=ReusePolicy::off,RepeatPolicy repeat=RepeatPolicy::off):
        plan_(choose(ts,policy)),original_(ts.size()),
        engine_(lo,hi,plan_.unique.empty()?ts:plan_.unique,repeat){}
    std::size_t size()const noexcept{return original_;}
    bool reused()const noexcept{return !plan_.unique.empty();}
    std::size_t evaluated_size()const noexcept{return reused()?plan_.unique.size():original_;}
    Summary summarize(const Queries& q,Mode mode=Mode::adaptive)const{
        auto result=engine_.summarize(q,mode);
        if(!reused())return result;
        Summary out;out.covered=result.covered;out.rows.reserve(original_);
        for(auto i:plan_.original_to_unique)out.rows.push_back(result.rows[i]);
        return out;
    }
};
}

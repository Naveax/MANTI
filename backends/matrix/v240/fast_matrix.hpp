#pragma once
#include "fast_panel.hpp"
namespace manti::matrix240optimized {
using matrix239::I;using matrix239::Values;using matrix239::Shape;
using matrix239::Stats;using matrix239::Workspace;using matrix239::Route;
using matrix239::Isa;using matrix239::available;
using RatioPanel=matrix240fast::RatioPanel;
// Research-only route. Unselected inputs always use the actual V239
// implementation. No future call count, timing or fixture label is used.
class PreparedRight{
    using Engine=std::variant<matrix239::PreparedRight,RatioPanel>;
    Engine e_;Shape s_;
    static Engine make(Shape s,const Values& b){
        if(auto p=RatioPanel::admit(s,b))return Engine(std::in_place_index<1>,std::move(*p));
        return Engine(std::in_place_index<0>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):e_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    bool ratio_selected()const noexcept{return e_.index()==1;}
    unsigned engine_index()const noexcept{return ratio_selected()?12u:std::get<0>(e_).engine_index();}
    Route route()const noexcept{return ratio_selected()?Route::integer_panel:std::get<0>(e_).route();}
    std::size_t right_payload_bytes()const noexcept{return ratio_selected()?std::get<1>(e_).retained_bytes():std::get<0>(e_).right_payload_bytes();}
    static std::size_t workspace_capacity_bytes(const Workspace&w)noexcept{return matrix239::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace&w)const noexcept{return ratio_selected()?w.panel_output:std::get<0>(e_).output(w);}
    void multiply_into(const Values&a,Workspace&w,Stats&st,bool simd=true)const{
        if(ratio_selected())std::get<1>(e_).multiply_into(a,w,st,simd);
        else std::get<0>(e_).multiply_into(a,w,st,simd);
    }
    Values multiply(const Values&a,Stats&st,bool simd=true)const{
        if(!ratio_selected())return std::get<0>(e_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};
}

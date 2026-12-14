#pragma once
#include "../v239/matrix.hpp"
#include "factor_panel.hpp"
namespace manti::matrix241factorfull {
using matrix230::I;using matrix230::Values;using matrix230::Shape;
using matrix230::Stats;using matrix230::Workspace;using matrix230::Route;
using matrix230::Isa;using matrix230::available;using TinyPeriodic=matrix239tiny::TinyPeriodic;
using matrix230::NarrowPeriodic;using matrix230::TinyEntry;
using PrefixPanel=matrix234::PrefixPanel;
using SparsePanel=matrix235::SparsePanel;
using GroupPanel=matrix237::GroupPanel;
using SignedPanel=matrix238signed::SignedPanel;
using RatioPanel=matrix241factor::RatioPanel;
using FlatEntry=matrix231flat::FlatEntry;
class PreparedRight {
    using Engine=std::variant<matrix215::PreparedRight,matrix230prefix::PrefixPeriodic,
        matrix219::WidePeriodic,NarrowPeriodic,FlatEntry,matrix238::TinyPeriodic,TinyEntry,PrefixPanel,SparsePanel,GroupPanel,SignedPanel,TinyPeriodic,RatioPanel>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v241 B shape");
        // Every V216–V220 special admission requires all dimensions >=64.
        // Directly invoke the exact same original fallback below that bound.
        if(s.m<64||s.k<64||s.n<64){
            if(s.m<=32&&s.k<=32&&s.n<=32)
                if(auto p=TinyEntry::admit(s,b))return Engine(std::in_place_index<6>,std::move(*p));
            if(s.m>=8&&s.k>=8&&s.n>=8&&s.m<=32&&s.k<=32&&s.n<=32&&s.n%4==0){
                // On unsupported CPUs and all nonadmitted fixtures the
                // *original* V222 engine type executes, not a copied kernel.
                if(available(Isa::avx512bw))
                    if(auto p=TinyPeriodic::admit(s,b,true))
                        return Engine(std::in_place_index<11>,std::move(*p));
                if(auto p=matrix238::TinyPeriodic::admit(s,b))
                    return Engine(std::in_place_index<5>,std::move(*p));
            }
            return Engine(std::in_place_index<0>,s,b);
        }
        if(auto p=matrix230prefix::PrefixPeriodic::admit(s,b))
            return Engine(std::in_place_index<1>,std::move(*p));
        if(auto p=matrix219::WidePeriodic::admit(s,b))
            return Engine(std::in_place_index<2>,std::move(*p));
        if(auto p=NarrowPeriodic::admit(s,b))
            return Engine(std::in_place_index<3>,std::move(*p));
        if(auto p=PrefixPanel::admit(s,b))
            return Engine(std::in_place_index<7>,std::move(*p));
        if(auto p=FlatEntry::admit(s,b))
            return Engine(std::in_place_index<4>,std::move(*p));
        if(auto p=RatioPanel::admit(s,b))
            return Engine(std::in_place_index<12>,std::move(*p));
        if(auto p=SignedPanel::admit(s,b))
            return Engine(std::in_place_index<10>,std::move(*p));
        if(auto p=GroupPanel::admit(s,b))
            return Engine(std::in_place_index<9>,std::move(*p));
        if(auto p=SparsePanel::admit(s,b))
            return Engine(std::in_place_index<8>,std::move(*p));
        return Engine(std::in_place_index<0>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    bool ratio_selected()const noexcept{return engine_.index()==12;}
    // Diagnostic only, selected before A or benchmark results are known.
    unsigned engine_index()const noexcept{return engine_.index()==11?5u:unsigned(engine_.index());}
    Route route()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).route();
        case 4:return std::get<4>(engine_).route();
        case 5:case 11:return Route::tiny_exact;
        case 6:return std::get<6>(engine_).route();
        case 7:case 8:case 9:case 10:case 12:return Route::integer_panel;
        default:return Route::periodic_exact;
        }
    }
    std::size_t right_payload_bytes()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).right_payload_bytes();
        case 1:return std::get<1>(engine_).retained_bytes();
        case 2:return std::get<2>(engine_).retained_bytes();
        case 3:return std::get<3>(engine_).retained_bytes();
        case 4:return std::get<4>(engine_).retained_bytes();
        case 5:return std::get<5>(engine_).retained_bytes();
        case 6:return std::get<6>(engine_).retained_bytes();
        case 7:return std::get<7>(engine_).retained_bytes();
        case 8:return std::get<8>(engine_).retained_bytes();
        case 9:return std::get<9>(engine_).retained_bytes();
        case 10:return std::get<10>(engine_).retained_bytes();
        case 11:return std::get<11>(engine_).retained_bytes();
        case 12:return std::get<12>(engine_).retained_bytes();
        default:return 0; // immutable, never valueless after construction
        }
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return matrix215::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{
        return engine_.index()==0?std::get<0>(engine_).output(w):w.panel_output;
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        switch(engine_.index()){
        case 0:std::get<0>(engine_).multiply_into(a,w,st,simd);return;
        case 1:std::get<1>(engine_).multiply_into(a,w,st,simd);break;
        case 2:std::get<2>(engine_).multiply_into(a,w,st,simd);return;
        case 3:std::get<3>(engine_).multiply_into(a,w,st,simd);break;
        case 4:std::get<4>(engine_).multiply_into(a,w,st,simd);return;
        case 5:std::get<5>(engine_).multiply_into(a,w,st,simd);return;
        case 6:std::get<6>(engine_).multiply_into(a,w,st,simd);return;
        case 7:std::get<7>(engine_).multiply_into(a,w,st,simd);return;
        case 8:std::get<8>(engine_).multiply_into(a,w,st,simd);return;
        case 9:std::get<9>(engine_).multiply_into(a,w,st,simd);return;
        case 10:std::get<10>(engine_).multiply_into(a,w,st,simd);return;
        case 11:std::get<11>(engine_).multiply_into(a,w,st,simd);return;
        case 12:std::get<12>(engine_).multiply_into(a,w,st,simd);return;
        default:throw std::logic_error("v241 invalid engine");
        }
        // Match the V218/V220 outer wrapper's receipt finalization.
        st.workspace_capacity_bytes=workspace_capacity_bytes(w);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==0)return std::get<0>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};



} // namespace manti::matrix241factorfull

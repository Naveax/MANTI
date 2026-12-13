#pragma once
#include "../v224/matrix.hpp"
namespace manti::matrix225 {
using matrix224::I;using matrix224::Values;using matrix224::Shape;
using matrix224::Stats;using matrix224::Workspace;using matrix224::Route;
using matrix224::Isa;using matrix224::available;using matrix224::TinyPeriodic;
using matrix224::NarrowPeriodic;using matrix224::FlatEntry;
// One variant, identical six-engine admission priority. Tiny and large
// domains are disjoint (<=32 vs all dimensions >=64).
class PreparedRight {
    using Engine=std::variant<matrix215::PreparedRight,matrix220::PrefixPeriodic,
        matrix219::WidePeriodic,NarrowPeriodic,FlatEntry,TinyPeriodic>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v225 B shape");
        // Every V216–V220 special admission requires all dimensions >=64.
        // Directly invoke the exact same original fallback below that bound.
        if(s.m<64||s.k<64||s.n<64){
            if(s.m>=8&&s.k>=8&&s.n>=8&&s.m<=32&&s.k<=32&&s.n<=32&&s.n%4==0)
                if(auto p=TinyPeriodic::admit(s,b))
                    return Engine(std::in_place_index<5>,std::move(*p));
            return Engine(std::in_place_index<0>,s,b);
        }
        if(auto p=matrix220::PrefixPeriodic::admit(s,b))
            return Engine(std::in_place_index<1>,std::move(*p));
        if(auto p=matrix219::WidePeriodic::admit(s,b))
            return Engine(std::in_place_index<2>,std::move(*p));
        if(auto p=NarrowPeriodic::admit(s,b))
            return Engine(std::in_place_index<3>,std::move(*p));
        if(auto p=FlatEntry::admit(s,b))
            return Engine(std::in_place_index<4>,std::move(*p));
        return Engine(std::in_place_index<0>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    // Diagnostic only, selected before A or benchmark results are known.
    unsigned engine_index()const noexcept{return unsigned(engine_.index());}
    Route route()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).route();
        case 4:return std::get<4>(engine_).route();
        case 5:return Route::tiny_exact;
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
        default:throw std::logic_error("v225 invalid engine");
        }
        // Match the V218/V220 outer wrapper's receipt finalization.
        st.workspace_capacity_bytes=workspace_capacity_bytes(w);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==0)return std::get<0>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};


} // namespace manti::matrix225

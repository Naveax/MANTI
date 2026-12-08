#pragma once
#include "regional.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::dag81 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline Candidate candidate(const Builder& b,const std::vector<Id>& outputs,Mode mode){
    const char* name=nullptr;
    switch(mode){
    case Mode::native4:name="regional_native4";break;
    case Mode::native8:name="regional_native8";break;
    case Mode::avx2:name="regional_avx2";break;
    case Mode::avx512:name="regional_avx512";break;
    default:throw std::invalid_argument("regional mode");
    }
    if(dag69::resolved(mode)!=mode)throw std::runtime_error("requested ISA unavailable");
    auto graph=std::make_shared<const Builder>(b);
    return {name,[graph,outputs,mode](){auto e=std::make_shared<Batch>(*graph,outputs);return [e,mode](const Rows& rows){return e->evaluate(rows,mode).outputs;};}};
}
}

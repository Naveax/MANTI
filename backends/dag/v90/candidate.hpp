#pragma once
#include "rational.hpp"
#include <memory>
#include "../../runtime/v75/calibration.hpp"
namespace manti::dag90 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline Candidate candidate(const Builder& b,const std::vector<Id>& out){
    return {"v90/native_rational",[b,out](){auto e=std::make_shared<Batch>(b,out);return [e](const Rows& rows){return e->evaluate(rows).outputs;};}};
}
}

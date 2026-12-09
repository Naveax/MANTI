#pragma once
#include "integer.hpp"
#include "../../runtime/v75/calibration.hpp"
#include <memory>
namespace manti::dag91 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline Candidate candidate(const Builder& b,const std::vector<Id>& out){
    return {"v91/fixed_integer",[b,out](){auto e=std::make_shared<Batch>(b,out);return [e](const Rows& r){return e->evaluate(r).outputs;};}};
}
}

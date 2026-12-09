#pragma once
#include "workspace.hpp"
#include "../../runtime/v75/calibration.hpp"
#include <memory>
namespace manti::dag97 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline Candidate candidate(const Builder& b,const std::vector<Id>& out){
    return {"v97/gmp_reuse",[b,out](){auto p=std::make_shared<Batch>(b,out);return [p](const Rows& r){return p->evaluate(r).outputs;};}};
}
}

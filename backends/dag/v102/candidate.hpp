#pragma once
#include "polynomial.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::dag102 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline void append(std::vector<Candidate>& r,const Builder& b,const std::vector<Id>& out){
    auto p=Plan::compile(b,out);if(!p)return;
    auto shared=std::shared_ptr<const Plan>(std::move(p));
    r.push_back({"v102/factored_polynomial",[shared](){return [shared](const Rows& rows){return shared->evaluate(rows);};}});
}
}

#pragma once
#include "affine.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::dag88 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline void append(std::vector<Candidate>& routes,const Builder& b,const std::vector<Id>& out){
    auto plan=Plan::compile(b,out);if(!plan)return;
    auto p=std::shared_ptr<const Plan>(std::move(plan));
    routes.push_back({"v88/affine",[p](){return [p](const Rows& rows){return p->evaluate(rows);};}});
}
}

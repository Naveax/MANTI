#pragma once
#include "persistent.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::dag80 {
using Candidate=runtime75::Candidate<Rows,Rows>;
inline Candidate candidate(const Builder& b,const std::vector<Id>& outputs,Options o={}){
    auto graph=std::make_shared<const Builder>(b);
    return {o.mode==Mode::cuda?"compact_cuda_resident":"compact_host_resident",[graph,outputs,o](){
        auto e=std::make_shared<PersistentBatch>(*graph,outputs,o);
        return [e](const Rows& rows){return e->evaluate(rows).outputs;};
    }};
}
}

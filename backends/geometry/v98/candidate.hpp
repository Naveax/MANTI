#pragma once
#include "geometry.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::geometry98 {
using Candidate=runtime75::Candidate<Rows,Signs>;
inline void append(std::vector<Candidate>& routes){
    for(auto mode:{Mode::avx2,Mode::avx512f,Mode::avx512dq})if(available(mode))
        routes.push_back({"v98/"+std::to_string(int(mode)),[mode](){return [mode](const Rows& rows){return batch3(rows,mode);};}});
}
}

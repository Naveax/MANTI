#pragma once
#include "geometry.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::geometry101 {
using Candidate=runtime75::Candidate<Rows,Signs>;
inline void append(std::vector<Candidate>& r){
    for(auto mode:{Mode::fixed,Mode::filtered,Mode::adaptive})
        r.push_back({"v101/"+std::to_string(int(mode)),[mode](){return [mode](const Rows& rows){return batch3(rows,mode);};}});
}
}

#pragma once
#include "manti/calibration_policy.hpp"
#include <cmath>
namespace manti::hybrid63 {
struct Timing {double reset_ms=0,updates_ms=0;};
inline bool accept(Timing baseline,Timing candidate,double calibration_ms,std::size_t frames,const CalibrationPolicy& p) noexcept{
    if(!std::isfinite(baseline.reset_ms)||!std::isfinite(candidate.reset_ms)||!std::isfinite(baseline.updates_ms)||!std::isfinite(candidate.updates_ms)||
       !std::isfinite(calibration_ms)||!std::isfinite(p.min_gain)||baseline.reset_ms<0||candidate.reset_ms<0||
       baseline.updates_ms<=0||candidate.updates_ms<0||calibration_ms<0||!frames||!p.expected_frames||p.min_gain<0||p.min_gain>=1)return false;
    const double saved=baseline.updates_ms-candidate.updates_ms;
    const double projected=saved/static_cast<double>(frames)*static_cast<double>(p.expected_frames)+baseline.reset_ms-candidate.reset_ms;
    return saved>0&&saved/baseline.updates_ms>=p.min_gain&&std::isfinite(projected)&&projected>calibration_ms;
}
}

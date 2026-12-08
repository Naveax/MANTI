#pragma once
#include <cmath>
#include <cstddef>
namespace manti {
struct CalibrationPolicy {
    double min_gain=0.05; // Fraction of baseline time saved.
    std::size_t expected_frames=0; // Explicit caller estimate; zero never opts in.
    unsigned repeats=5;
};
inline bool calibration_accept(double baseline_ms,double candidate_ms,double calibration_ms,std::size_t holdout_frames,const CalibrationPolicy& p) noexcept {
    if(!std::isfinite(baseline_ms)||!std::isfinite(candidate_ms)||!std::isfinite(calibration_ms)||!std::isfinite(p.min_gain)||
       baseline_ms<=0||candidate_ms<0||calibration_ms<0||!holdout_frames||p.min_gain<0||p.min_gain>=1)return false;
    const double saved=baseline_ms-candidate_ms;
    return saved>0 && saved/baseline_ms>=p.min_gain &&
        (saved/static_cast<double>(holdout_frames))*static_cast<double>(p.expected_frames)>calibration_ms;
}
}

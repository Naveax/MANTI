#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
namespace manti::dag74 {
struct Policy {std::size_t expected_calls=0;unsigned repeats=5;double min_gain=0.05,max_p95_regression=0.10;};
struct Sample {double cold_ms=0;std::vector<double> warm_ms;};
struct Timing {double cold_ms=0,warm_ms=0,p95_ms=0;};
inline bool valid_policy(const Policy& p)noexcept{
    return p.repeats>=3&&p.repeats<=15&&p.repeats%2&&std::isfinite(p.min_gain)&&p.min_gain>=0&&p.min_gain<1&&
        std::isfinite(p.max_p95_regression)&&p.max_p95_regression>=0;
}
inline Timing summarize(const std::vector<Sample>& samples){
    if(samples.empty())throw std::invalid_argument("samples");
    std::vector<double> cold,means,all;
    for(auto& s:samples){
        if(!std::isfinite(s.cold_ms)||s.cold_ms<0||s.warm_ms.empty())throw std::invalid_argument("sample");
        cold.push_back(s.cold_ms);double sum=0;
        for(auto t:s.warm_ms){if(!std::isfinite(t)||t<0)throw std::invalid_argument("sample");sum+=t;all.push_back(t);}
        if(!std::isfinite(sum))throw std::invalid_argument("sample sum");means.push_back(sum/s.warm_ms.size());
    }
    auto median=[](std::vector<double>& a){std::sort(a.begin(),a.end());auto k=a.size()/2;return a.size()%2?a[k]:a[k-1]/2+a[k]/2;};
    std::sort(all.begin(),all.end());auto rank=all.size()-all.size()/20; // nearest rank ceil(0.95*n)
    return {median(cold),median(means),all[rank-1]};
}
inline double projected(Timing t,std::size_t calls)noexcept{
    if(!calls||!std::isfinite(t.cold_ms)||!std::isfinite(t.warm_ms)||t.cold_ms<0||t.warm_ms<0)return std::numeric_limits<double>::infinity();
    return t.cold_ms+static_cast<double>(calls-1)*t.warm_ms;
}
inline bool accept(Timing baseline,Timing candidate,double calibration_ms,const Policy& p)noexcept{
    if(!valid_policy(p)||!p.expected_calls||!std::isfinite(calibration_ms)||calibration_ms<0||
       !std::isfinite(baseline.p95_ms)||!std::isfinite(candidate.p95_ms)||baseline.p95_ms<0||candidate.p95_ms<0)return false;
    auto a=projected(baseline,p.expected_calls),b=projected(candidate,p.expected_calls),saved=a-b;
    return std::isfinite(a)&&std::isfinite(b)&&a>0&&saved>calibration_ms&&saved/a>=p.min_gain&&
        candidate.p95_ms<=baseline.p95_ms*(1+p.max_p95_regression);
}
}

#pragma once
#include "../../dag/v74/policy.hpp"
#include <chrono>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
namespace manti::runtime75 {
using dag74::Policy;using dag74::Sample;using dag74::Timing;
template<class In,class Out> using Call=std::function<Out(const In&)>;
template<class In,class Out> using Factory=std::function<Call<In,Out>()>;
template<class In,class Out> struct Candidate {std::string id;Factory<In,Out> factory;};
struct Evidence {std::string id;std::vector<Sample> raw;Timing timing;};
struct Decision {std::string selected,winner;bool accepted=false;double calibration_ms=0;std::vector<Evidence> training,holdout;};
// Each factory starts a fresh session; first call includes initialization.
// All calls must materialize equivalent outputs. Oracle is not timed as a candidate.
template<class In,class Out> Decision calibrate(const std::vector<Candidate<In,Out>>& routes,const Factory<In,Out>& oracle,
    const std::vector<In>& train,const std::vector<In>& holdout,Policy p={}){
    if(routes.empty()||!oracle||!dag74::valid_policy(p)||train.size()<2||holdout.size()<2)throw std::invalid_argument("calibration inputs");
    std::set<std::string> ids;
    for(auto& r:routes)if(r.id.empty()||!r.factory||!ids.insert(r.id).second)throw std::invalid_argument("route identity");
    Decision result;result.selected=result.winner=routes.front().id;
    if(!p.expected_calls)return result;
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();};
    auto start=Clock::now();std::mt19937 rng(750075);
    auto reference=[&](const std::vector<In>& trace){auto s=oracle();std::vector<Out> out;out.reserve(trace.size());for(auto& x:trace)out.push_back(s(x));return out;};
    auto measure=[&](const std::vector<std::size_t>& indices,const std::vector<In>& trace,const std::vector<Out>& expected){
        std::vector<Evidence> evidence;std::vector<std::size_t> order(indices.size());std::iota(order.begin(),order.end(),0);
        auto trial=[&](std::size_t index){
            auto t=Clock::now();auto s=routes[index].factory();auto first=s(trace.front());Sample sample;sample.cold_ms=elapsed(t);
            if(first!=expected.front())throw std::runtime_error("cold parity: "+routes[index].id);
            for(std::size_t i=1;i<trace.size();++i){t=Clock::now();auto out=s(trace[i]);sample.warm_ms.push_back(elapsed(t));
                if(out!=expected[i])throw std::runtime_error("warm parity: "+routes[index].id);}
            return sample;
        };
        for(auto i:indices){evidence.push_back({routes[i].id,{},{}});trial(i);}
        for(unsigned k=0;k<p.repeats;++k){std::shuffle(order.begin(),order.end(),rng);for(auto j:order)evidence[j].raw.push_back(trial(indices[j]));}
        for(auto& e:evidence)e.timing=dag74::summarize(e.raw);return evidence;
    };
    std::vector<std::size_t> all(routes.size());std::iota(all.begin(),all.end(),0);
    result.training=measure(all,train,reference(train));std::size_t winner=0;
    for(std::size_t i=1;i<all.size();++i)if(dag74::projected(result.training[i].timing,p.expected_calls)<dag74::projected(result.training[winner].timing,p.expected_calls))winner=i;
    result.winner=routes[winner].id;
    if(winner)result.holdout=measure({0,winner},holdout,reference(holdout));
    result.calibration_ms=elapsed(start);
    if(winner&&dag74::accept(result.holdout[0].timing,result.holdout[1].timing,result.calibration_ms,p)){result.selected=result.winner;result.accepted=true;}
    return result;
}
}

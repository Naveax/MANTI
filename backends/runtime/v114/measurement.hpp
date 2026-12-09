#pragma once
#include "../v100/baselines.hpp"
#include <iomanip>
#include <iostream>
namespace manti::runtime114 {
using runtime75::Candidate;using runtime75::Factory;using runtime75::Decision;
inline std::size_t selected_index(const Decision& decision,const std::vector<std::string>& ids){
    auto i=std::find(ids.begin(),ids.end(),decision.selected);
    if(i==ids.end())throw std::logic_error("selected route missing");
    return static_cast<std::size_t>(i-ids.begin());
}
inline double percentile(std::vector<double> values,unsigned percent){
    if(values.empty()||!percent||percent>100)throw std::invalid_argument("percentile");
    for(auto v:values)if(!std::isfinite(v)||v<0)throw std::invalid_argument("timing");
    std::sort(values.begin(),values.end());
    auto rank=(values.size()/100)*percent+((values.size()%100)*percent+99)/100;
    return values[rank-1];
}
struct Summary{double median_ns=0,p95_ns=0;};
inline Summary summarize(const std::vector<double>& samples){return {percentile(samples,50),percentile(samples,95)};}
template<class In,class Out> void measure(const std::string& name,std::size_t n,
    const std::vector<Candidate<In,Out>>& classic,const std::vector<Candidate<In,Out>>& modern,
    const Factory<In,Out>& oracle,const std::vector<In>& train,const std::vector<In>& validation,
    const std::vector<In>& blind,runtime75::Policy policy={100000,3,.05,.10}){
    if(train.size()!=2||validation.size()!=2||blind.size()<2||!oracle)throw std::invalid_argument("blind data");
    using Clock=std::chrono::steady_clock;using Call=runtime75::Call<In,Out>;
    struct Choice{Decision d;Factory<In,Out> factory;};
    auto choose=[&](const auto& routes){
        auto d=runtime75::calibrate(routes,oracle,train,validation,policy);
        std::vector<std::string> ids;for(auto& route:routes)ids.push_back(route.id);
        auto i=selected_index(d,ids);
        return Choice{std::move(d),routes[i].factory};
    };
    // Freeze both choices before inspecting any blind data. Never choose
    // a different route using measured blind results.
    auto a=choose(classic);
    // The frozen previous/classical winner is the mandatory reference route
    // for the extended family. Never discard it because a candidate belongs
    // to another implementation family. No blind input participates.
    std::vector<Candidate<In,Out>> anchored{{a.d.selected,a.factory}};
    for(const auto& route:modern)if(route.id!=a.d.selected)anchored.push_back(route);
    auto b=choose(anchored);
    std::array<Choice*,2> chosen{&a,&b};std::array<Call,2> calls;
    auto ref=oracle();std::vector<Out> expected;expected.reserve(blind.size());
    for(auto& x:blind)expected.push_back(ref(x));
    std::array<double,2> cold{};
    std::array<std::vector<double>,2> raw;
    std::mt19937 rng(1060107);std::array<unsigned,2> order{0,1};
    auto time_ns=[](Clock::time_point t){return std::chrono::duration<double,std::nano>(Clock::now()-t).count();};
    std::shuffle(order.begin(),order.end(),rng);
    for(auto i:order){
        auto t=Clock::now();calls[i]=chosen[i]->factory();auto out=calls[i](blind.front());cold[i]=time_ns(t);
        if(out!=expected.front())throw std::logic_error("blind cold parity");
    }
    // Two warm-up cycles; nine measured cycles. All individual calls
    // recorded, not a p95 of averaged traces. Parity outside timing.
    for(unsigned k=0;k<11;++k){
        for(std::size_t j=0;j<blind.size();++j){
            std::shuffle(order.begin(),order.end(),rng);
            for(auto i:order){
                auto t=Clock::now();auto out=calls[i](blind[j]);double ns=time_ns(t);
                if(out!=expected[j])throw std::logic_error("blind warm parity");
                if(k>=2)raw[i].push_back(ns);
            }
        }
    }
    std::array<Summary,2> summaries{summarize(raw[0]),summarize(raw[1])};
    for(unsigned i=0;i<2;++i){
        auto family=i?"manti":"classic";auto& d=chosen[i]->d;auto s=summaries[i];
        std::cout<<"DECISION,"<<name<<','<<n<<','<<family<<','<<d.winner<<','<<d.selected<<','<<d.accepted<<','<<d.calibration_ms<<','<<policy.expected_calls<<'\n';
        // Export calibration traces before the final blind evidence.
        // Each V106 calibration batch has one cold and one warm observation.
        std::cout<<"CALCOUNT,"<<name<<','<<n<<','<<family<<','<<d.training.size()<<','<<d.holdout.size()<<'\n';
        auto calibration=[&](const char* phase,const auto& entries){
            for(std::size_t j=0;j<entries.size();++j){
                const auto& entry=entries[j];
                for(std::size_t k=0;k<entry.raw.size();++k){
                    const auto& sample=entry.raw[k];
                    if(sample.warm_ms.size()!=1)throw std::logic_error("V106 calibration sample shape");
                    std::cout<<"CAL,"<<name<<','<<n<<','<<family<<','<<phase<<','<<j<<','<<entry.id<<','<<k<<','<<sample.cold_ms<<','<<sample.warm_ms.front()<<'\n';
                }
            }
        };
        calibration("train",d.training);calibration("validation",d.holdout);
        std::cout<<"BLIND,"<<name<<','<<n<<','<<family<<','<<d.selected<<','<<cold[i]<<','<<s.median_ns<<','<<s.p95_ns<<','<<raw[i].size()<<'\n';
        for(unsigned j=0;j<raw[i].size();++j)std::cout<<"RAW,"<<name<<','<<n<<','<<family<<','<<j<<','<<raw[i][j]<<'\n';
    }
    if(summaries[1].median_ns>0&&summaries[1].p95_ns>0)
        std::cout<<"RATIO,"<<name<<','<<n<<','<<summaries[0].median_ns/summaries[1].median_ns<<','<<summaries[0].p95_ns/summaries[1].p95_ns<<'\n';
}
}

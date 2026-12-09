#pragma once
#include "../v119/policy.hpp"
namespace manti::runtime120 {
using runtime119::Evidence;using runtime119::Decision;using runtime119::Policy;
using runtime119::quantile;
inline std::size_t training_winner(const std::vector<Evidence>& e,const std::string& baseline){
    std::size_t b=e.size();std::set<std::string> ids;
    for(std::size_t i=0;i<e.size();++i){
        if(e[i].id.empty()||!ids.insert(e[i].id).second||e[i].train.size()<3)throw std::invalid_argument("training evidence");
        quantile(e[i].train,50);if(e[i].id==baseline)b=i;
    }
    if(b==e.size())throw std::invalid_argument("baseline");
    auto w=b;
    for(std::size_t i=0;i<e.size();++i)if(quantile(e[i].train,50)<quantile(e[w].train,50))w=i;
    return w;
}
inline Decision decide(const std::vector<Evidence>& e,const std::string& baseline,double cost,Policy p={}){
    if(!std::isfinite(cost)||cost<0||!std::isfinite(p.min_gain)||p.min_gain<0||p.min_gain>=1||
       !std::isfinite(p.max_tail_ratio)||p.max_tail_ratio<1)throw std::invalid_argument("policy");
    auto w=training_winner(e,baseline);
    auto b=std::find_if(e.begin(),e.end(),[&](const auto& x){return x.id==baseline;});
    // Reject incomplete finalist evidence and any unrelated validation data.
    for(std::size_t i=0;i<e.size();++i){
        auto finalist=e[i].id==baseline||i==w;
        if(w!=std::size_t(b-e.begin())&&finalist){
            if(e[i].validation.size()<3)throw std::invalid_argument("missing finalist evidence");
            quantile(e[i].validation,95);
        }else if(!e[i].validation.empty())throw std::invalid_argument("unexpected validation");
    }
    if(e[w].id==baseline)return {baseline,baseline,baseline,false};
    return runtime119::decide({*b,e[w]},baseline,cost,p);
}
}

#pragma once
#include "../v118/contact.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
namespace manti::runtime119 {
using runtime118::Route;using runtime118::Trace;using runtime118::Points;
using Samples=std::vector<double>;
struct Evidence{std::string id;Samples train,validation;};
struct Policy{std::size_t horizon=1000;double min_gain=.05,max_tail_ratio=1.05;};
struct Decision{std::string baseline,winner,selected;bool accepted=false;};
inline double quantile(Samples v,unsigned percent){
    if(v.empty()||percent==0||percent>100)throw std::invalid_argument("quantile");
    for(auto x:v)if(!std::isfinite(x)||x<=0)throw std::invalid_argument("timing");
    std::sort(v.begin(),v.end());return v[(v.size()/100)*percent+((v.size()%100)*percent+99)/100-1];
}
inline Decision decide(const std::vector<Evidence>& e,const std::string& baseline,double calibration_ns,Policy p={}){
    if(e.empty()||!std::isfinite(calibration_ns)||calibration_ns<0||
       !std::isfinite(p.min_gain)||p.min_gain<0||p.min_gain>=1||
       !std::isfinite(p.max_tail_ratio)||p.max_tail_ratio<1)throw std::invalid_argument("policy");
    std::set<std::string> ids;std::size_t b=e.size(),w=0;
    for(std::size_t i=0;i<e.size();++i){
        if(e[i].id.empty()||!ids.insert(e[i].id).second||e[i].train.size()<3||e[i].validation.size()<3)
            throw std::invalid_argument("evidence");
        quantile(e[i].train,50);quantile(e[i].validation,95);
        if(e[i].id==baseline)b=i;
    }
    if(b==e.size())throw std::invalid_argument("baseline");
    w=b;
    for(std::size_t i=0;i<e.size();++i)
        if(quantile(e[i].train,50)<quantile(e[w].train,50))w=i;
    Decision d{baseline,e[w].id,baseline,false};
    if(w==b||!p.horizon)return d;
    long double old=quantile(e[b].validation,50),now=quantile(e[w].validation,50);
    long double projected=now+static_cast<long double>(calibration_ns)/p.horizon;
    if(projected<=old*(1-p.min_gain)&&
       quantile(e[w].validation,95)/quantile(e[b].validation,95)<=p.max_tail_ratio){
        d.selected=e[w].id;d.accepted=true;
    }
    return d;
}
}

#pragma once
#include "../v105/contact.hpp"
#include <unordered_map>
namespace manti::physics110 {
using physics92::I;using physics92::Point;using physics92::Points;
struct Stats{std::size_t unique=0;std::uint64_t evaluated=0,represented=0;bool fallback=false;};
struct Result{Points force;Stats stats;};
enum class Mode{grouped,adaptive};
struct Group{Point point;std::size_t count=0;};
inline Point weighted(Point f,std::size_t n)noexcept{
    // Original scene validation bounds N*4*R^3 <= INT64_MAX.
    // n<=N, each component magnitude < R^3, including all partial sums.
    auto k=static_cast<I>(n);return {f.x*k,f.y*k,f.z*k};
}
inline Result compute(const Points& points,I r,Mode mode=Mode::adaptive){
    cuda58::validate(points,r);
    if(mode!=Mode::grouped&&mode!=Mode::adaptive)throw std::invalid_argument("group mode");
    if(points.size()>UINT32_MAX)throw std::range_error("pair accounting");
    Result result;const auto n=points.size();if(!n)return result;
    auto all=physics92::bounds(points);
    if(mode==Mode::adaptive&&physics92::complete(all,all,r)){
        result.force=physics92::aggregate(points,r).force;result.stats.fallback=true;return result;
    }
    std::unordered_map<physics92::Key,std::size_t,physics92::Hash,physics92::Equal> index;
    index.reserve(n);std::vector<Group> groups;std::vector<std::size_t> mapping;mapping.reserve(n);
    for(const auto p:points){
        auto item=index.emplace(physics92::Key{p.x,p.y,p.z},groups.size());
        if(item.second)groups.push_back({p,0});
        auto i=item.first->second;++groups[i].count;mapping.push_back(i);
    }
    result.stats.unique=groups.size();
    // Avoid quadratic unique-pair path on predominantly distinct data.
    if(mode==Mode::adaptive&&groups.size()>n/2){
        result.force=physics105::compute(points,r).force;result.stats.fallback=true;return result;
    }
    auto axis=physics92::sweep_axis(all);
    std::vector<std::size_t> order(groups.size());std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](auto i,auto j){
        auto a=physics92::axis(groups[i].point,axis),b=physics92::axis(groups[j].point,axis);
        return a<b||(a==b&&i<j);
    });
    Points sums(groups.size());
    for(std::size_t i=0;i<order.size();++i){
        auto ai=order[i];const auto& a=groups[ai];
        for(std::size_t j=i+1;j<order.size();++j){
            auto bi=order[j];const auto& b=groups[bi];
            if(physics92::axis(b.point,axis)-physics92::axis(a.point,axis)>=r)break;
            auto f=cuda58::contribution(a.point,b.point,r);
            cuda58::add(sums[ai],weighted(f,b.count));
            cuda58::add(sums[bi],weighted({-f.x,-f.y,-f.z},a.count));
            ++result.stats.evaluated;result.stats.represented+=std::uint64_t(a.count)*b.count;
        }
    }
    result.force.reserve(n);for(auto i:mapping)result.force.push_back(sums[i]);return result;
}
}

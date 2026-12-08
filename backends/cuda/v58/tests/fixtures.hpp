#pragma once
#include "exact_contact.hpp"
#include <random>
#include <utility>
namespace manti::cuda58::test {
using Case=std::pair<std::vector<Point>,I>;
inline std::vector<Case> fixtures(){
    std::vector<Case> out{
        {{},1},{{{0,0,0}},radius_limit},
        {{{0,0,0},{1,0,0}},2},
        {{{0,0,0},{2,0,0},{-2,0,0}},2},
        {{{coordinate_limit,0,0},{coordinate_limit-1,0,0},{-coordinate_limit,0,0}},3},
        {{{0,0,0},{0,0,0},{1,1,0},{1,1,1}},2}
    };
    std::mt19937_64 g(580058);
    for(unsigned n:{1u,7u,127u,128u,129u,257u})for(I r:{1,8,32,128})for(I spacing:{1,64,1024}){
        std::vector<Point> p(n);
        for(auto& v:p){v.x=(static_cast<I>(g()%33)-16)*spacing;v.y=(static_cast<I>(g()%33)-16)*spacing;v.z=(static_cast<I>(g()%33)-16)*spacing;}
        out.push_back({std::move(p),r});
    }
    return out;
}
inline void require(bool ok){if(!ok)throw std::runtime_error("V58 parity");}
inline void conservation(const std::vector<Point>& f){
    // Tests use small scenes; sum is bounded by the same validated force contract.
    Point sum{};for(auto v:f)add(sum,v);require(sum==Point{});
}
}

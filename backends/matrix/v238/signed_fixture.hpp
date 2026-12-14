#pragma once
#include "matrix.hpp"
#include <random>
namespace manti::matrix238fixture {
using namespace matrix238;
struct Fixture {
    Values b;
    std::vector<std::pair<std::size_t,std::size_t>> pairs;
    std::vector<std::size_t> omitted;
};
// Held-out, nonperiodic B; force one sampled opposite witness and include
// last row to avoid conflating this test with the contiguous-prefix route.
inline Fixture make(Shape s,std::size_t groups,std::size_t active,std::mt19937_64& rng){
    if(!groups||active%2||active/2<groups||active>s.k)throw std::invalid_argument("fixture");
    Fixture out{Values(s.k*s.n),{},{}};
    Values unique(groups*s.n);
    for(std::size_t g=0;g<groups;++g){
        for(std::size_t j=0;j<s.n;++j)unique[g*s.n+j]=I(rng()%255)-127;
        unique[g*s.n]=I(g)+1;unique[g*s.n+4]=-127;unique[g*s.n+8]=127;
    }
    std::vector<std::size_t> order;
    for(std::size_t k=2;k+1<s.k;++k)order.push_back(k);
    std::shuffle(order.begin(),order.end(),rng);
    order.insert(order.begin(),{0,1,s.k-1});
    for(std::size_t k=0;k<active/2;++k){
        const auto lo=order[2*k],hi=order[2*k+1],g=k%groups;
        out.pairs.emplace_back(lo,hi);
        for(std::size_t j=0;j<s.n;++j){
            out.b[lo*s.n+j]=unique[g*s.n+j];out.b[hi*s.n+j]=-unique[g*s.n+j];
        }
    }
    out.omitted.assign(order.begin()+active,order.end());
    return out;
}
inline void fill_input(Shape s,const Fixture& f,Values& a,I mag,unsigned cancel,std::mt19937_64& rng){
    for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
    if(cancel)for(std::size_t i=0;i<s.m;++i)for(auto p:f.pairs)a[i*s.k+p.second]=a[i*s.k+p.first];
}
}

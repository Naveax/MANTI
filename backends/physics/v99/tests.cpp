#include "contact.hpp"
#include <random>
#include <iostream>
using namespace manti::physics99;
void ck(bool b){if(!b)throw std::runtime_error("V99 parity");}
int main(){
    std::mt19937_64 rng(990099);std::size_t checks=0,profiles=0,rejects=0;Stats total;
    auto check=[&](const Points& p,I r){
        auto expected=manti::cuda58::cpu_reference(p,r);
        for(auto o:{Options{8,8},Options{16,12},Options{32,16},Options{64,32}}){
            auto v=compute(p,r,o);ck(v.force==expected);
            ck(v.stats.explicit_pairs+v.stats.aggregated_pairs+v.stats.pruned_pairs==pair_count(p.size()));
            total.explicit_pairs+=v.stats.explicit_pairs;total.aggregated_pairs+=v.stats.aggregated_pairs;total.pruned_pairs+=v.stats.pruned_pairs;
            checks+=p.size()*3;++profiles;
        }
    };
    for(unsigned k=0;k<96;++k){
        Points p;auto n=k%8==0?0:1+rng()%256;I r=1+rng()%128;
        I origin=k%2?(I(1)<<40)-4096:-(I(1)<<40)+4096;
        for(unsigned i=0;i<n;++i){I s=k%4==0?4:k%4==1?64:k%4==2?256:2048;
            p.push_back({origin+I(rng()%s),origin+I(rng()%s),origin+I(rng()%s)});}
        check(p,r);
    }
    for(I s:{1,4,16,32,64,128}){
        Points p;for(I i=0;i<1024;++i)p.push_back({(i%16)*s,((i/16)%8)*s,(i/128)*s});check(p,64);
    }
    Points p;for(I i=0;i<512;++i)p.push_back({(i%4)*24+i%3,i%5,i%7});check(p,32);
    check({{0,0,0},{64,0,0},{63,0,0},{0,0,0}},64);
    check({{-(I(1)<<40),0,0},{I(1)<<40,0,0},{(I(1)<<40)-1,0,0}},64);
    check({{0,0,0}},I(1)<<20);
    try{compute({},0);throw std::logic_error("radius");}catch(const std::invalid_argument&){++rejects;}
    try{compute({{(I(1)<<40)+1,0,0}},64);throw std::logic_error("coordinate");}catch(const std::range_error&){++rejects;}
    try{compute({},64,{0,12});throw std::logic_error("leaf");}catch(const std::invalid_argument&){++rejects;}
    try{compute({{0,0,0},{1,0,0}},I(1)<<20);throw std::logic_error("force bound");}catch(const std::range_error&){++rejects;}
    ck(total.explicit_pairs&&total.aggregated_pairs&&total.pruned_pairs);
    std::cout<<"checks="<<checks<<" profiles="<<profiles<<" explicit="<<total.explicit_pairs<<" aggregated="<<total.aggregated_pairs<<" pruned="<<total.pruned_pairs<<" rejects="<<rejects<<"\n";
}

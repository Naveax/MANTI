#include "contact.hpp"
#include <random>
#include <iostream>
using namespace manti::physics110;
void ck(bool b){if(!b)throw std::runtime_error("V110 parity");}
int main(){
    std::mt19937_64 rng(1100101);std::size_t checks=0,rejects=0;bool compressed=false;
    auto check=[&](const Points& p,I r){
        auto expected=manti::cuda58::cpu_reference(p,r);
        for(auto mode:{Mode::grouped,Mode::adaptive}){
            auto v=compute(p,r,mode);ck(v.force==expected);checks+=p.size()*3;
            if(!v.stats.fallback){ck(v.stats.unique<=p.size());ck(v.stats.evaluated<=v.stats.represented);compressed|=v.stats.represented>v.stats.evaluated;}
        }
    };
    for(unsigned k=0;k<128;++k){
        Points base,p;unsigned u=1+rng()%128,n=k%11?1+rng()%512:0;
        I origin=k%2?(I(1)<<40)-8192:-(I(1)<<40)+8192;
        I span=k%3==0?8:k%3==1?128:4096;
        for(unsigned j=0;j<u;++j)base.push_back({origin+I(rng()%span),origin+I(rng()%span),origin+I(rng()%span)});
        for(unsigned i=0;i<n;++i)p.push_back(base[rng()%u]);
        check(p,1+rng()%256);
    }
    for(I r:{1,64,32768,32769,131072,262144}){
        Points p{{0,0,0},{r,0,0},{r-1,0,0},{r-1,0,0},{0,0,0},{0,0,0}};
        check(p,r);
    }
    check({{-(I(1)<<40),0,0},{I(1)<<40,0,0},{I(1)<<40,0,0}},64);
    try{compute({},0);throw std::logic_error("radius");}catch(const std::invalid_argument&){++rejects;}
    try{compute({{0,0,0},{1,0,0}},I(1)<<20);throw std::logic_error("bound");}catch(const std::range_error&){++rejects;}
    try{compute({},64,static_cast<Mode>(99));throw std::logic_error("mode");}catch(const std::invalid_argument&){++rejects;}
    ck(compressed);std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}

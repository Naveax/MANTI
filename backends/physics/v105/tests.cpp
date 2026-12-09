#include "contact.hpp"
#include <random>
#include <iostream>
using namespace manti::physics105;
void ck(bool b){if(!b)throw std::runtime_error("V105 parity");}
int main(){
    std::mt19937_64 rng(1050105);std::size_t checks=0,profiles=0,rejects=0;std::uint64_t blocks=0;
    std::vector<Mode> modes;for(auto m:{Mode::scalar,Mode::avx2,Mode::avx512dq,Mode::adaptive})if(available(m))modes.push_back(m);
    auto check=[&](const Points& p,I r){
        auto ref=manti::cuda58::cpu_reference(p,r);
        for(auto m:modes)for(bool sweep:{false,true}){
            auto result=compute(p,r,m,sweep);ck(result.force==ref);blocks+=result.stats.blocks;checks+=3*p.size();++profiles;
        }
    };
    for(unsigned k=0;k<128;++k){
        Points p;unsigned n=k%8==0?0:1+rng()%257;I r=1+rng()%256;
        I origin=k%2?(I(1)<<40)-4096:-(I(1)<<40)+4096;
        for(unsigned i=0;i<n;++i){I scale=k%3==0?8:k%3==1?128:2048;p.push_back({origin+I(rng()%scale),origin+I(rng()%scale),origin+I(rng()%scale)});}
        check(p,r);
    }
    for(I r:{32768,32769,65536,131072,262144}){
        Points p;for(I i=0;i<32;++i)p.push_back({(i%8)*r/4,(i/8)*r/3,i%5*r/5});check(p,r);
    }
    check({{0,0,0},{64,0,0},{63,0,0},{0,0,0}},64);
    check({{-(I(1)<<40),0,0},{I(1)<<40,0,0},{(I(1)<<40)-1,0,0}},64);
    for(I s:{1,4,16,32,128}){Points p;for(I i=0;i<1025;++i)p.push_back({i%16*s,(i/16)%16*s,i/256*s});check(p,64);}
    try{compute({},0);throw std::logic_error("radius");}catch(const std::invalid_argument&){++rejects;}
    try{compute({{0,0,0},{1,0,0}},I(1)<<20);throw std::logic_error("bound");}catch(const std::range_error&){++rejects;}
    try{compute({},64,static_cast<Mode>(99));throw std::logic_error("mode");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"checks="<<checks<<" profiles="<<profiles<<" modes="<<modes.size()<<" blocks="<<blocks<<" rejects="<<rejects<<"\n";
}

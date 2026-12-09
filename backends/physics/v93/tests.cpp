#include "contact.hpp"
#include <random>
#include <iostream>
using namespace manti::physics93;
void ck(bool x){if(!x)throw std::runtime_error("V93 parity");}
int main(){
    std::mt19937_64 rng(930093);std::size_t checks=0,profiles=0,rejects=0;std::uint64_t blocks=0;
    std::vector<Mode> modes;for(auto m:{Mode::scalar,Mode::avx2,Mode::avx512})if(available(m))modes.push_back(m);
    auto test=[&](const Points& p,I r){
        auto expected=manti::cuda58::cpu_reference(p,r);
        for(auto route:{Route::all_pairs,Route::sweep,Route::moments,Route::adaptive})for(auto mode:modes){
            auto v=compute(p,r,route,mode);ck(v.force==expected);ck(v.stats.contacts<=v.stats.candidates);
            ck(v.stats.candidates+v.stats.aggregated<=(p.empty()?0:manti::physics92::pairs(p.size())));
            checks+=3*p.size();++profiles;blocks+=v.stats.blocks;
        }
    };
    for(unsigned k=0;k<96;++k){
        Points p;unsigned n=k%20;I r=1+rng()%128;
        I offset=k%2?(I(1)<<40)-2048:-(I(1)<<40)+2048;
        for(unsigned i=0;i<n;++i){I s=k%3==0?4:k%3==1?256:2048;p.push_back({offset+I(rng()%s),offset+I(rng()%s),offset+I(rng()%s)});}
        test(p,r);
    }
    for(unsigned k=0;k<48;++k){Points p;unsigned n=64+rng()%128;I r=1+rng()%128;
        for(unsigned i=0;i<n;++i)p.push_back({I(rng()%257)-128,I(rng()%257)-128,I(rng()%257)-128});
        test(p,r);
    }
    for(I s:{1,4,32,128}){Points p;for(I i=0;i<512;++i)p.push_back({(i%8)*s,((i/8)%8)*s,(i/64)*s});test(p,64);}
    test({{0,0,0},{64,0,0},{63,0,0},{-64,0,0},{-63,0,0},{0,0,0}},64);
    test({{-(I(1)<<40),0,0},{I(1)<<40,0,0},{(I(1)<<40)-1,0,0}},64);
    test({{0,0,0}},I(1)<<20);
    test({{0,0,0},{(I(1)<<19)-1,0,0}},I(1)<<19);
    for(auto mode:modes){
        try{compute({{0,0,0},{(I(1)<<20)-1,0,0}},I(1)<<20,Route::sweep,mode);throw std::logic_error("force bound accepted");}catch(const std::range_error&){++rejects;}
        try{compute({{0,0,0}},0,Route::sweep,mode);throw std::logic_error("radius accepted");}catch(const std::invalid_argument&){++rejects;}
        try{compute({{(I(1)<<40)+1,0,0}},64,Route::all_pairs,mode);throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
    }
    if(modes.size()>1)ck(blocks>0);
    std::cout<<"checks="<<checks<<" profiles="<<profiles<<" modes="<<modes.size()<<" blocks="<<blocks<<" rejects="<<rejects<<"\n";
}

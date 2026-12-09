#include "contact.hpp"
#include <iostream>
#include <random>
using namespace manti::physics92;
void ck(bool b){if(!b)throw std::runtime_error("V92 parity");}
int main(){
    std::mt19937_64 rng(920092);std::size_t checks=0,profiles=0;std::uint64_t agg=0,moments=0;
    auto check=[&](const Points& p,I r){
        auto expected=manti::cuda58::cpu_reference(p,r);
        for(auto route:{Route::all_pairs,Route::sweep,Route::grid,Route::aggregate,Route::adaptive}){
            auto v=compute(p,r,route);ck(v.force==expected);
            ck(v.stats.pairs+v.stats.aggregated_pairs<=(p.empty()?0:pairs(p.size())));
            agg+=v.stats.aggregated_pairs;moments+=v.stats.moment_evaluations;checks+=3*p.size();++profiles;
        }
    };
    for(unsigned k=0;k<96;++k){
        Points p;unsigned n=k%3==0?0:1+rng()%160;I r=1+rng()%128;
        I shift=k%2?(I(1)<<40)-1024:-(I(1)<<40)+1024;
        for(unsigned i=0;i<n;++i){I scale=k%4==0?1:k%4==1?8:256;
            p.push_back({shift+I(rng()%scale),shift+I(rng()%scale),shift+I(rng()%scale)});}
        check(p,r);
    }
    for(I spacing:{1,4,16,32,64,128}){
        Points p;for(I i=0;i<512;++i)p.push_back({(i%8)*spacing,((i/8)%8)*spacing,(i/64)*spacing});
        check(p,64);
    }
    Points clusters;
    for(I i=0;i<256;++i)clusters.push_back({(i%2)*24+i%3,i%5,i%7});
    auto a=aggregate(clusters,32);ck(a.stats.aggregated_pairs>0);check(clusters,32);
    check({{0,0,0},{64,0,0},{63,0,0},{0,0,0}},64);
    check({{-(I(1)<<40),0,0},{I(1)<<40,0,0}},1);
    unsigned rejects=0;
    for(auto route:{Route::all_pairs,Route::sweep,Route::grid,Route::aggregate,Route::adaptive}){
        try{compute({{0,0,0}},0,route);throw std::logic_error("radius");}catch(const std::invalid_argument&){++rejects;}
        try{compute({{(I(1)<<40)+1,0,0}},64,route);throw std::logic_error("coordinate");}catch(const std::range_error&){++rejects;}
    }
    ck(agg&&moments);std::cout<<"checks="<<checks<<" profiles="<<profiles<<" aggregated_pairs="<<agg<<" moment_evaluations="<<moments<<" rejects="<<rejects<<"\n";
}

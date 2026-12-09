#include "contact.hpp"
#include <iostream>
#include <chrono>
#include <random>
using namespace manti::physics92;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937 rng(920093);std::cout<<"n,spacing,route,rep,us,pairs,aggregated,moments,actual\n";
    for(unsigned n:{512u,4096u})for(I spacing:{1,4,32,128}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*spacing+I(rng()%3),I((i/16)%16)*spacing+I(rng()%3),I(i/256)*spacing+I(rng()%3)});
        auto expected=manti::cuda58::cpu_reference(p,64);
        std::vector<Route> routes{Route::all_pairs,Route::sweep,Route::grid,Route::aggregate,Route::adaptive};
        for(unsigned rep=0;rep<10;++rep){std::shuffle(routes.begin(),routes.end(),rng);for(auto route:routes){
            auto t=Clock::now();auto result=compute(p,64,route);auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(result.force!=expected)throw std::runtime_error("benchmark parity");
            if(rep)std::cout<<n<<','<<spacing<<','<<int(route)<<','<<rep<<','<<us<<','<<result.stats.pairs<<','<<result.stats.aggregated_pairs<<','<<result.stats.moment_evaluations<<','<<int(result.stats.actual)<<'\n';
        }}
    }
}

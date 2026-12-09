#include "contact.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <functional>
using namespace manti::physics93;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937 data(930094),order_rng(930095);
    std::cout<<"n,spacing,route,rep,us\n";
    for(unsigned n:{512u,4096u})for(I s:{1,4,32,128}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*s+I(data()%3),I((i/16)%16)*s+I(data()%3),I(i/256)*s+I(data()%3)});
        auto expected=manti::cuda58::cpu_reference(p,64);
        using F=std::function<Points()>;std::vector<std::pair<std::string,F>> routes{
            {"classic_all",[&]{return manti::cuda58::cpu_reference(p,64);}},
            {"v92_sweep",[&]{return manti::physics92::sweep(p,64).force;}},
            {"v60_grid",[&]{return manti::cuda60::host_grid_force(p,64).force;}},
            {"v92_moments",[&]{return manti::physics92::aggregate(p,64).force;}},
            {"v92_adaptive",[&]{return manti::physics92::compute(p,64).force;}},
            {"v93_adaptive",[&]{return compute(p,64,Route::adaptive,best_mode()).force;}}};
        for(auto mode:{Mode::scalar,Mode::avx2,Mode::avx512})if(available(mode))for(auto route:{Route::all_pairs,Route::sweep}){
            routes.emplace_back("v93_"+std::to_string(int(route))+"_"+std::to_string(int(mode)),[&,mode,route]{return compute(p,64,route,mode).force;});
        }
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),order_rng);for(auto i:order){
            auto t=Clock::now();auto out=routes[i].second();auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(out!=expected)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<s<<','<<routes[i].first<<','<<k-1<<','<<us<<'\n';
        }}
    }
}

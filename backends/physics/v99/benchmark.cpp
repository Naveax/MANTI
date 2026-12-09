#include "contact.hpp"
#include "../v93/contact.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
using namespace manti::physics99;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 data(990100),order_rng(990101);
    std::cout<<"n,spacing,route,rep,us,explicit,aggregated,pruned,moments\n";
    for(unsigned n:{512u,4096u})for(I spacing:{1,4,16,32,128}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*spacing+I(data()%3),I((i/16)%16)*spacing+I(data()%3),I(i/256)*spacing+I(data()%3)});
        auto expected=manti::cuda58::cpu_reference(p,64);
        using F=std::function<Result()>;std::vector<std::pair<std::string,F>> routes{
            {"classic_all",[&]{return Result{manti::cuda58::cpu_reference(p,64),{}};}},
            {"classic_sweep",[&]{return Result{manti::physics92::sweep(p,64).force,{}};}},
            {"v92_aggregate",[&]{return Result{manti::physics92::aggregate(p,64).force,{}};}},
            {"v93_adaptive",[&]{return Result{manti::physics93::compute(p,64,manti::physics93::Route::adaptive,manti::physics93::best_mode()).force,{}};}}};
        for(auto o:{Options{8,8},Options{16,12},Options{32,16},Options{64,32}})
            routes.push_back({"v99_"+std::to_string(o.leaf),[&,o]{return compute(p,64,o);}});
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),order_rng);for(auto i:order){
            auto t=Clock::now();auto v=routes[i].second();auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(v.force!=expected)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<spacing<<','<<routes[i].first<<','<<k-1<<','<<us<<','<<v.stats.explicit_pairs<<','<<v.stats.aggregated_pairs<<','<<v.stats.pruned_pairs<<','<<v.stats.moment_evaluations<<'\n';
        }}
    }
}

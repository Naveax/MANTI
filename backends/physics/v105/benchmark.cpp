#include "contact.hpp"
#include "../v99/contact.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
using namespace manti::physics105;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 data(1050106),order_rng(1050107);
    std::cout<<"n,spacing,route,rep,us,blocks\n";
    for(unsigned n:{512u,4096u})for(I spacing:{1,4,16,32,128}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*spacing+I(data()%3),I((i/16)%16)*spacing+I(data()%3),I(i/256)*spacing+I(data()%3)});
        auto expected=manti::cuda58::cpu_reference(p,64);
        using F=std::function<Result()>;std::vector<std::pair<std::string,F>> routes{
            {"classic_all",[&]{return Result{manti::cuda58::cpu_reference(p,64),{}};}},
            {"classic_sweep",[&]{return Result{manti::physics92::sweep(p,64).force,{}};}},
            {"v92_aggregate",[&]{return Result{manti::physics92::aggregate(p,64).force,{}};}},
            {"v93",[&]{return Result{manti::physics93::compute(p,64,manti::physics93::Route::adaptive,manti::physics93::best_mode()).force,{}};}},
            {"v99_16",[&]{return Result{manti::physics99::compute(p,64,{16,12}).force,{}};}}};
        for(auto m:{Mode::scalar,Mode::avx2,Mode::avx512dq})if(available(m))
            for(bool sweep:{false,true})routes.push_back({"v105_"+std::to_string(int(m))+"_"+std::to_string(sweep),[&,m,sweep]{return compute(p,64,m,sweep);}});
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),order_rng);for(auto i:order){
            auto t=Clock::now();auto v=routes[i].second();auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(v.force!=expected)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<spacing<<','<<routes[i].first<<','<<k-1<<','<<us<<','<<v.stats.blocks<<'\n';
        }}
    }
}

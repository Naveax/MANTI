#include "session.hpp"
#include "../v99/contact.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
using namespace manti::physics111;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1110102),order_rng(1110103);
    std::cout<<"n,spacing,dirty_target,route,rep,ns\n";
    for(unsigned n:{512u,4096u})for(I spacing:{4,16,64})for(unsigned d:{0u,1u,8u,64u,256u}){
        Points initial;for(unsigned i=0;i<n;++i)initial.push_back({I(i%16)*spacing,I((i/16)%16)*spacing,I(i/256)*spacing});
        auto expected=manti::cuda58::cpu_reference(initial,64);
        Session delta,adaptive;
        auto t=Clock::now();auto a=delta.update(initial,64,Mode::delta);
        auto cold=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
        if(a.force!=expected||adaptive.update(initial,64).force!=expected)throw std::runtime_error("initial parity");
        std::cout<<"INIT,"<<n<<','<<spacing<<','<<d<<','<<cold<<'\n';
        auto p=initial;
        using F=std::function<Points()>;
        std::vector<std::pair<std::string,F>> routes{
            {"classic_sweep",[&]{return manti::physics92::sweep(p,64).force;}},
            {"v99",[&]{return manti::physics99::compute(p,64,{16,12}).force;}},
            {"v105",[&]{return manti::physics105::compute(p,64).force;}},
            {"v111_delta",[&]{return delta.update(p,64,Mode::delta).force;}},
            {"v111_adaptive",[&]{return adaptive.update(p,64).force;}}};
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){
            for(unsigned k=0;k<std::min(d,n);++k){auto i=(rep*13+k)%n;p[i].x+=1;}
            expected=manti::cuda58::cpu_reference(p,64);
            std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){
                auto start=Clock::now();auto out=routes[i].second();
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(out!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<spacing<<','<<d<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }
}

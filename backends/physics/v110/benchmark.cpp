#include "contact.hpp"
#include "../v99/contact.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
using namespace manti::physics110;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1100102),order_rng(1100103);
    std::cout<<"n,unique_target,spacing,route,rep,ns\n";
    for(unsigned n:{512u,4096u})for(unsigned repeat:{1u,4u,16u,64u})for(I spacing:{4,16,64}){
        unsigned u=n/repeat;Points p;p.reserve(n);
        for(unsigned i=0;i<u;++i){
            Point v{I(i%16)*spacing,I((i/16)%16)*spacing,I(i/256)*spacing};
            for(unsigned j=0;j<repeat;++j)p.push_back(v);
        }
        std::shuffle(p.begin(),p.end(),rng);auto expected=manti::cuda58::cpu_reference(p,64);
        using F=std::function<Points()>;
        std::vector<std::pair<std::string,F>> routes{
            {"classic_sweep",[&]{return manti::physics92::sweep(p,64).force;}},
            {"v92_aggregate",[&]{return manti::physics92::aggregate(p,64).force;}},
            {"v99",[&]{return manti::physics99::compute(p,64,{16,12}).force;}},
            {"v105",[&]{return manti::physics105::compute(p,64).force;}},
            {"v110_grouped",[&]{return compute(p,64,Mode::grouped).force;}},
            {"v110_adaptive",[&]{return compute(p,64,Mode::adaptive).force;}}};
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){
            std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto t=Clock::now();auto out=routes[i].second();
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
                if(out!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<u<<','<<spacing<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }
}

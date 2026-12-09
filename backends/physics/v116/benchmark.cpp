#include "session.hpp"
#include "../v99/contact.hpp"
#include "../v115/session.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
using namespace manti::physics116;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1160202);std::cout<<"n,spacing,dirty,motion,route,rep,ns\n";
    for(unsigned n:{512u,4096u})for(I spacing:{4,16,64,256})for(unsigned d:{1u,8u,64u})for(unsigned motion:{0u,1u}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*spacing+2,I((i/16)%16)*spacing+2,I(i/256)*spacing+2});
        Session indexed,adaptive,rebuilt;manti::physics115::Session hash_index,hash_adaptive;manti::physics111::Session prior,prior_adaptive;
        auto expected=manti::cuda58::cpu_reference(p,64);
        auto start=Clock::now();auto initial=indexed.update(p,64,Mode::patched);
        auto cold=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
        if(initial.force!=expected||adaptive.update(p,64).force!=expected||prior.update(p,64).force!=expected||prior_adaptive.update(p,64).force!=expected||rebuilt.update(p,64,Mode::rebuild_index).force!=expected||hash_index.update(p,64,manti::physics115::Mode::indexed).force!=expected||hash_adaptive.update(p,64).force!=expected)throw std::runtime_error("initial parity");
        std::cout<<"INIT,"<<n<<','<<spacing<<','<<d<<','<<motion<<','<<cold<<'\n';
        using F=std::function<Points()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v99",[&]{return manti::physics99::compute(p,64,{16,12}).force;}},
            {"v105",[&]{return manti::physics105::compute(p,64).force;}},
            {"v111_delta",[&]{return prior.update(p,64,manti::physics111::Mode::delta).force;}},
            {"v111_adaptive",[&]{return prior_adaptive.update(p,64).force;}},
            {"v115_indexed",[&]{return hash_index.update(p,64,manti::physics115::Mode::indexed).force;}},
            {"v115_adaptive",[&]{return hash_adaptive.update(p,64).force;}},
            {"v116_patched",[&]{return indexed.update(p,64,Mode::patched).force;}},
            {"v116_adaptive",[&]{return adaptive.update(p,64).force;}},
            {"v116_rebuild_index",[&]{return rebuilt.update(p,64,Mode::rebuild_index).force;}}};
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){
            for(unsigned k=0;k<d;++k)p[(rep*13+k)%n].x+=motion?65:1;
            expected=manti::cuda58::cpu_reference(p,64);
            std::shuffle(order.begin(),order.end(),rng);
            for(auto i:order){auto t=Clock::now();auto out=routes[i].second();auto ns=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
                if(out!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<spacing<<','<<d<<','<<motion<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }
}

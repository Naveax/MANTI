#include "session.hpp"
#include "../v155/session.hpp"
#include "../v154/session.hpp"
#include "../v116/session.hpp"
#include "../v99/contact.hpp"
#include "../v115/session.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
using namespace manti::physics154;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1160202),rng_new(1540102),rng_frame(1550102);std::cout<<"n,spacing,dirty,motion,route,rep,ns\n";
    for(unsigned n:{512u,4096u})for(I spacing:{4,16,64,256})for(unsigned d:{1u,8u,64u})for(unsigned motion:{0u,1u,2u,3u,4u}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*spacing+2,I((i/16)%16)*spacing+2,I(i/256)*spacing+2});
        manti::physics116::Session indexed,adaptive,rebuilt;Session coherent,rigid,matched;manti::physics155::Session frame,fixed;manti::physics157::Session sparse,matched_frame;manti::physics115::Session hash_index,hash_adaptive;manti::physics111::Session prior,prior_adaptive;
        auto expected=manti::cuda58::cpu_reference(p,64);
        auto start=Clock::now();auto initial=indexed.update(p,64,manti::physics116::Mode::patched);
        auto cold=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
        if(initial.force!=expected||adaptive.update(p,64).force!=expected||prior.update(p,64).force!=expected||prior_adaptive.update(p,64).force!=expected||rebuilt.update(p,64,manti::physics116::Mode::rebuild_index).force!=expected||coherent.update(p,64,Mode::coherent).force!=expected||rigid.update(p,64,Mode::rigid).force!=expected||matched.update(p,64,Mode::patched).force!=expected||frame.update(p,64,manti::physics155::Mode::frame).force!=expected||fixed.update(p,64,manti::physics155::Mode::fixed).force!=expected||sparse.update(p,64,manti::physics157::Mode::sparse).force!=expected||matched_frame.update(p,64,manti::physics157::Mode::frame).force!=expected||hash_index.update(p,64,manti::physics115::Mode::indexed).force!=expected||hash_adaptive.update(p,64).force!=expected)throw std::runtime_error("initial parity");
        std::cout<<"INIT,"<<n<<','<<spacing<<','<<d<<','<<motion<<','<<cold<<'\n';
        using F=std::function<Points()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v99",[&]{return manti::physics99::compute(p,64,{16,12}).force;}},
            {"v105",[&]{return manti::physics105::compute(p,64).force;}},
            {"v111_delta",[&]{return prior.update(p,64,manti::physics111::Mode::delta).force;}},
            {"v111_adaptive",[&]{return prior_adaptive.update(p,64).force;}},
            {"v115_indexed",[&]{return hash_index.update(p,64,manti::physics115::Mode::indexed).force;}},
            {"v115_adaptive",[&]{return hash_adaptive.update(p,64).force;}},
            {"v116_patched",[&]{return indexed.update(p,64,manti::physics116::Mode::patched).force;}},
            {"v116_adaptive",[&]{return adaptive.update(p,64).force;}},
            {"v116_rebuild_index",[&]{return rebuilt.update(p,64,manti::physics116::Mode::rebuild_index).force;}},
            {"v154_coherent",[&]{return coherent.update(p,64,Mode::coherent).force;}},
            {"v154_rigid",[&]{return rigid.update(p,64,Mode::rigid).force;}},
            {"v154_matched",[&]{return matched.update(p,64,Mode::patched).force;}},
            {"v155_frame",[&]{return frame.update(p,64,manti::physics155::Mode::frame).force;}},
            {"v155_fixed",[&]{return fixed.update(p,64,manti::physics155::Mode::fixed).force;}},
            {"v157_sparse",[&]{return sparse.update(p,64,manti::physics157::Mode::sparse).force;}},
            {"v157_matched",[&]{return matched_frame.update(p,64,manti::physics157::Mode::frame).force;}}};
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){
            if(motion==4){for(auto& x:p){x.x+=65;x.y-=63;x.z+=1;}for(unsigned k=0;k<d;++k)p[(rep*13+k)%n].x+=2;}
            else if(motion==2){if(rep==5)p[0].x+=1;else for(auto& x:p){x.x+=65;x.y-=63;x.z+=1;}}
            else if(motion==3){for(unsigned k=0;k<d;++k){auto& x=p[(rep*13+k)%n];x.x+=65;x.z+=1;}}
            else for(unsigned k=0;k<d;++k)p[(rep*13+k)%n].x+=motion?65:1;
            expected=manti::cuda58::cpu_reference(p,64);
            std::shuffle(order.begin(),order.end(),motion<2?rng:motion<4?rng_new:rng_frame);
            for(auto i:order){auto t=Clock::now();auto out=routes[i].second();auto ns=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
                if(out!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<spacing<<','<<d<<','<<motion<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}

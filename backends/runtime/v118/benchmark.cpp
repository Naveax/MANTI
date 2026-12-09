#include "contact.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <iomanip>
#include <numeric>
using namespace manti::runtime118;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 data(1180202),order_rng(1180203);
    std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cout<<"n,spacing,dirty,route,rep,cold_ns,warm_ns,total_ns\n";
    auto all=routes();
    for(unsigned n:{512u,2048u})for(I spacing:{4,16,64,128})for(unsigned dirty:{1u,8u,64u}){
        // Independent trajectories, never replay the same input into retained
        // state. Each timed trial starts a fresh route and includes frame zero.
        for(unsigned rep=0;rep<9;++rep){
            Frame frame{Points(n),64};
            for(unsigned i=0;i<n;++i)frame.points[i]={I(i%16)*spacing+I(data()%3),I((i/16)%16)*spacing+I(data()%3),I(i/256)*spacing+I(data()%3)};
            Trace trace{frame};
            for(unsigned k=1;k<8;++k){
                auto start=data()%n;
                for(unsigned j=0;j<dirty;++j)frame.points[(start+j)%n].x+=k%3==0?65:1;
                trace.push_back(frame);
            }
            std::vector<Points> expected;for(auto& f:trace)expected.push_back(manti::cuda58::cpu_reference(f.points,f.radius));
            std::vector<unsigned> order(all.size());std::iota(order.begin(),order.end(),0);std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){
                auto t=Clock::now();auto call=all[i].factory();auto out=call(trace.front());
                double cold=std::chrono::duration<double,std::nano>(Clock::now()-t).count(),warm=0;
                if(out!=expected.front())throw std::runtime_error("cold parity");
                for(std::size_t k=1;k<trace.size();++k){
                    t=Clock::now();out=call(trace[k]);warm+=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
                    if(out!=expected[k])throw std::runtime_error("warm parity");
                }
                std::cout<<n<<','<<spacing<<','<<dirty<<','<<all[i].id<<','<<rep<<','<<cold<<','<<warm<<','<<cold+warm<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}

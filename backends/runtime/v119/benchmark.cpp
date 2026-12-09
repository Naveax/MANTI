#include "policy.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <iomanip>
#include <numeric>
using namespace manti::runtime119;using namespace manti::runtime118;using Clock=std::chrono::steady_clock;
Trace trajectory(unsigned n,I spacing,unsigned dirty,std::mt19937_64& data){
    Frame f{Points(n),64};for(unsigned i=0;i<n;++i)f.points[i]={I(i%16)*spacing+I(data()%3),I((i/16)%16)*spacing+I(data()%3),I(i/256)*spacing+I(data()%3)};
    Trace trace{f};
    for(unsigned k=1;k<8;++k){auto start=data()%n;
        for(unsigned j=0;j<dirty;++j)f.points[(start+j)%n].x+=k%3==0?65:1;
        trace.push_back(f);
    }return trace;
}
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::nano>(Clock::now()-t).count();}
int main(){
    std::mt19937_64 train_rng(1190101),val_rng(1190102),blind_rng(1190103),order_rng(1190104);
    auto all=routes();const std::string baseline="v111_adaptive";
    std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
    for(unsigned n:{512u,2048u})for(I spacing:{4,64,128})for(unsigned dirty:{1u,8u,64u}){
        std::vector<Evidence> ev;for(auto& r:all)ev.push_back({r.id,{},{}});
        auto measure=[&](const char* phase,unsigned rep,const Trace& trace,const std::vector<std::size_t>& indices){
            std::vector<Points> expected;for(auto& f:trace)expected.push_back(manti::cuda58::cpu_reference(f.points,f.radius));
            auto order=indices;std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){
                auto t=Clock::now();auto call=all[i].factory();auto out=call(trace.front());
                double cold=elapsed(t),warm=0;if(out!=expected.front())throw std::runtime_error("cold parity");
                for(std::size_t j=1;j<trace.size();++j){
                    t=Clock::now();out=call(trace[j]);warm+=elapsed(t);
                    if(out!=expected[j])throw std::runtime_error("warm parity");
                }
                auto total=cold+warm;
                if(std::string(phase)=="train")ev[i].train.push_back(total);
                if(std::string(phase)=="validation")ev[i].validation.push_back(total);
                std::cout<<"RAW,"<<n<<','<<spacing<<','<<dirty<<','<<phase<<','<<all[i].id<<','<<rep<<','<<cold<<','<<warm<<','<<total<<'\n';
            }
        };
        std::vector<std::size_t> indices(all.size());std::iota(indices.begin(),indices.end(),0);
        auto start=Clock::now();
        for(unsigned k=0;k<3;++k)measure("train",k,trajectory(n,spacing,dirty,train_rng),indices);
        for(unsigned k=0;k<3;++k)measure("validation",k,trajectory(n,spacing,dirty,val_rng),indices);
        double calibration=elapsed(start);
        auto d=decide(ev,baseline,calibration);
        std::cout<<"DECISION,"<<n<<','<<spacing<<','<<dirty<<','<<d.baseline<<','<<d.winner<<','<<d.selected<<','<<d.accepted<<','<<calibration<<",1000\n";
        // Selection is now frozen. All routes measured for retrospective
        // regret diagnostics only; no blind input enters the policy.
        for(unsigned k=0;k<5;++k)measure("blind",k,trajectory(n,spacing,dirty,blind_rng),indices);
    }
    std::cout<<"ALL_PARITY_PASS\n";
}

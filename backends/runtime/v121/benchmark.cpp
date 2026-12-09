#include "policy.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <iomanip>
#include <numeric>
using namespace manti::runtime118;using namespace manti::runtime120;using Clock=std::chrono::steady_clock;
Trace trajectory(unsigned n,I spacing,unsigned dirty,std::mt19937_64& data){
    Frame f{Points(n),64};for(unsigned i=0;i<n;++i)f.points[i]={I(i%16)*spacing+I(data()%3),I((i/16)%16)*spacing+I(data()%3),I(i/256)*spacing+I(data()%3)};
    Trace trace{f};
    for(unsigned k=1;k<8;++k){auto start=data()%n;
        for(unsigned j=0;j<dirty;++j)f.points[(start+j)%n].x+=k%3==0?65:1;
        trace.push_back(f);
    }return trace;
}
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::nano>(Clock::now()-t).count();}
struct Record{std::string phase,id;unsigned rep;double cold,warm;};
int main(){
    std::mt19937_64 train_rng(1210101),val_rng(1210102),blind_rng(1210103),order_rng(1210104);
    auto all=routes();const std::string baseline="v111_adaptive";
    std::vector<std::size_t> indices(all.size());std::iota(indices.begin(),indices.end(),0);
    const auto base=std::size_t(std::find_if(all.begin(),all.end(),[&](const auto& r){return r.id==baseline;})-all.begin());
    if(base==all.size())throw std::logic_error("baseline");
    std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
    for(unsigned n:{512u,1024u,2048u,3072u})for(I spacing:{16,96})for(unsigned dirty:{4u,16u,64u}){
        std::vector<Trace> train,val;
        for(unsigned k=0;k<3;++k){train.push_back(trajectory(n,spacing,dirty,train_rng));val.push_back(trajectory(n,spacing,dirty,val_rng));}
        auto emit=[&](const std::string& family,const std::vector<Record>& rec){
            for(auto& x:rec)std::cout<<"RAW,"<<n<<','<<spacing<<','<<dirty<<','<<family<<','<<x.phase<<','<<x.id<<','<<x.rep<<','<<x.cold<<','<<x.warm<<','<<x.cold+x.warm<<'\n';
        };
        auto measure=[&](const char* phase,unsigned rep,const Trace& trace,const std::vector<std::size_t>& ids,std::vector<Record>& rec,std::vector<Evidence>* ev){
            std::vector<Points> expected;for(auto& f:trace)expected.push_back(manti::cuda58::cpu_reference(f.points,f.radius));
            auto order=ids;std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){
                auto t=Clock::now();auto call=all[i].factory();auto out=call(trace.front());
                double cold=elapsed(t),warm=0;if(out!=expected.front())throw std::runtime_error("cold parity");
                for(std::size_t j=1;j<trace.size();++j){t=Clock::now();out=call(trace[j]);warm+=elapsed(t);
                    if(out!=expected[j])throw std::runtime_error("warm parity");}
                rec.push_back({phase,all[i].id,rep,cold,warm});
                if(ev){auto& e=(*ev)[i];(std::string(phase)=="train"?e.train:e.validation).push_back(cold+warm);}
            }
        };
        // Matched prebuilt data; independent measured calibration wall times.
        // Oracle and bookkeeping included, CSV printing excluded for both.
        std::array<unsigned,2> families{0,1};std::shuffle(families.begin(),families.end(),order_rng);
        for(auto f:families){
            bool gated=f==1;std::string family=gated?"gated":"staged";
            std::vector<Evidence> ev;for(auto& r:all)ev.push_back({r.id,{},{}});
            std::vector<Record> rec;auto start=Clock::now();
            if(gated&&!manti::runtime121::admit({n,dirty,1000})){
                auto cost=elapsed(start);
                std::cout<<"DECISION,"<<n<<','<<spacing<<','<<dirty<<','<<family<<','<<baseline<<','<<baseline<<",0,"<<cost<<",0\n";
                continue;
            }
            for(unsigned k=0;k<3;++k)measure("train",k,train[k],indices,rec,&ev);
            auto w=training_winner(ev,baseline);
            std::vector<std::size_t> validation=w==base?std::vector<std::size_t>{}:std::vector<std::size_t>{base,w};
            if(!validation.empty())for(unsigned k=0;k<3;++k)measure("validation",k,val[k],validation,rec,&ev);
            auto cost=elapsed(start);
            auto d=manti::runtime120::decide(ev,baseline,cost);
            emit(family,rec);
            std::cout<<"DECISION,"<<n<<','<<spacing<<','<<dirty<<','<<family<<','<<d.winner<<','<<d.selected<<','<<d.accepted<<','<<cost<<','<<rec.size()<<'\n';
        }
        // Both policies frozen. Shared independent blind trace measurements.
        std::vector<Record> blind;
        for(unsigned k=0;k<5;++k)measure("blind",k,trajectory(n,spacing,dirty,blind_rng),indices,blind,nullptr);
        emit("blind",blind);
    }
    std::cout<<"ALL_PARITY_PASS\n";
}

#include "exact_dag.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag66;
using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937 rng(660067);
    std::cout<<"branches,changed,repeat,full_us,delta_us,full_ops,delta_ops\n";
    for(unsigned n:{128u,1024u,4096u}){
        Builder b;std::vector<Id> ids,outs;auto c=b.constant(Q(7,3));
        for(unsigned i=0;i<n;++i){auto x=b.input();ids.push_back(x);auto a=b.binary(Op::add,x,c);auto m=b.binary(Op::mul,a,a);outs.push_back(b.binary(Op::sub,m,x));}
        Engine full(b,outs),inc(b,outs);std::vector<Q> p(n,1);
        for(unsigned changed:{1u,n/8,n}){
            auto run=[&](unsigned repeat,bool record){
                full.reset(p);inc.reset(p);auto next=p;std::vector<Edit> e;
                for(unsigned i=0;i<changed;++i){next[i]+=1;e.push_back({ids[i],next[i]});}
                double ft=0,dt=0;Stats f,d;
                auto fcall=[&]{auto t=Clock::now();f=full.reset(next);ft=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
                auto dcall=[&]{auto t=Clock::now();d=inc.update(e);dt=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
                if(rng()%2){fcall();dcall();}else{dcall();fcall();}
                if(full.outputs()!=inc.outputs())throw std::runtime_error("benchmark parity");
                if(record)std::cout<<n<<','<<changed<<','<<repeat<<','<<ft<<','<<dt<<','<<f.evaluated<<','<<d.evaluated<<'\n';
            };
            run(0,false);for(unsigned k=0;k<9;++k)run(k,true);
        }
    }
}

#include "fixtures.hpp"
#include "generated.hpp"
#include "../v70/batch.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag78;using Clock=std::chrono::steady_clock;
int main(){
    auto f=fixture(1);manti::dag70::Batch baseline(f.graph,f.outputs);std::mt19937 rng(780079);
    std::cout<<"rows,mixed,route,repeat,us\n";
    for(unsigned n:{128u,1024u,4096u})for(bool mixed:{false,true}){
        Rows rows(n);for(unsigned i=0;i<n;++i)rows[i]={mixed&&i%8==0?Q(1,3):Q(static_cast<long>(i%127))};
        auto expected=baseline.evaluate(rows).outputs;
        std::vector<unsigned> routes{0,1,2,3};
        for(unsigned k=0;k<10;++k){std::shuffle(routes.begin(),routes.end(),rng);for(auto route:routes){
            auto t=Clock::now();Rows out;
            if(route==0)out=baseline.evaluate(rows).outputs;
            else if(route==1)out=baseline.evaluate(rows,{manti::dag70::Mode::host_model}).outputs;
            else{out.reserve(n);for(auto& row:rows)out.push_back(route==2?manti::generated78::k1::exact(row):manti::generated78::k1::evaluate(row));}
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(out!=expected)throw std::runtime_error("parity");
            if(k)std::cout<<n<<','<<mixed<<','<<route<<','<<k-1<<','<<us<<'\n';
        }}
    }
}

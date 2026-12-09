#include "batch.hpp"
#include "../v82/batch.hpp"
#include "../v80/persistent.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag86;using Clock=std::chrono::steady_clock;
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    auto f=fixture(1);manti::dag70::Batch ref(f.graph,f.outputs);
    std::mt19937 rng(860083);std::cout<<"rows,mixed,route,repeat,us,payload_bytes,workspace_creations,physical\n";
    for(unsigned n:{128u,1024u,4096u})for(bool mixed:{false,true}){
        Rows rows;for(unsigned i=0;i<n;++i)rows.push_back({mixed&&i%8==0?Q(1,3):Q(i%127)});
        auto expected=ref.evaluate(rows).outputs;
        Batch compiled(1,{gpu?Mode::cuda:Mode::host_model,64u<<20,n});
        manti::dag80::PersistentBatch compact(f.graph,f.outputs,{gpu?manti::dag80::Mode::cuda:manti::dag80::Mode::host_model,64u<<20,n});
        manti::dag82::Batch old(1,{gpu?manti::dag82::Mode::cuda:manti::dag82::Mode::host_model,64u<<20,n});
        std::vector<unsigned> order{0,1,2,3};
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),rng);for(auto r:order){
            auto t=Clock::now();Rows out;std::size_t bytes=0,creations=0;
            if(r==0){auto v=ref.evaluate(rows,{gpu?manti::dag70::Mode::cuda:manti::dag70::Mode::host_model,64u<<20,n});out=std::move(v.outputs);bytes=v.stats.peak_payload_bytes;}
            else if(r==1){auto v=compact.evaluate(rows);out=std::move(v.outputs);bytes=v.stats.payload_bytes;}
            else if(r==3){auto v=old.evaluate(rows);out=std::move(v.outputs);bytes=v.stats.peak_payload_bytes;}
            else {auto v=compiled.evaluate(rows);out=std::move(v.outputs);bytes=v.stats.allocated_bytes;creations=v.stats.workspace_creations;}
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();if(out!=expected)throw std::runtime_error("parity");
            std::cout<<n<<','<<mixed<<','<<r<<','<<k<<','<<us<<','<<bytes<<','<<creations<<','<<(gpu?"EXECUTED":"UNVERIFIED")<<'\n';
        }}
    }
}

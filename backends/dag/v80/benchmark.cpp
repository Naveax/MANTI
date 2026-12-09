#include "persistent.hpp"
#include "../v73/persistent.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag80;using Clock=std::chrono::steady_clock;
int main(int argc,char**){
 bool gpu=argc>1;if(gpu&&!gpu_available())return 77;
 std::mt19937 rng(800081);std::cout<<"nodes,rows,repeat,full_us,compact_us,full_payload,compact_payload,slots\n";
 for(unsigned n:{64u,256u,1024u})for(unsigned count:{128u,1024u}){
    Builder b;auto x=b.input(),one=b.constant(1),v=x;for(unsigned i=0;i<n;++i)v=b.binary(manti::dag66::Op::add,v,one);
    Rows rows(count);for(unsigned i=0;i<count;++i)rows[i]={Q(i)};
    manti::dag73::PersistentBatch full(b,{v},{gpu?manti::dag73::Mode::cuda:manti::dag73::Mode::host_model,64u<<20,count});
    PersistentBatch compact(b,{v},{gpu?Mode::cuda:Mode::host_model,64u<<20,count});
    for(unsigned k=0;k<10;++k){double a=0,d=0;manti::dag73::Result f;Result r;
        auto first=[&]{auto t=Clock::now();f=full.evaluate(rows);a=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
        auto second=[&]{auto t=Clock::now();r=compact.evaluate(rows);d=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
        if(rng()%2){first();second();}else{second();first();}
        if(f.outputs!=r.outputs)throw std::runtime_error("parity");
        if(k)std::cout<<n<<','<<count<<','<<k-1<<','<<a<<','<<d<<','<<f.stats.payload_bytes<<','<<r.stats.payload_bytes<<','<<compact.scratch_slots()<<'\n';
    }
 }
}

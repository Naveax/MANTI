#include "persistent.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag73;using Clock=std::chrono::steady_clock;
int main(){
 if(!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
 Builder b;auto x=b.input(),a=x,c=b.constant(3),two=b.constant(2);
 for(unsigned i=0;i<16;++i){a=b.binary(manti::dag70::Op::add,a,c);a=b.binary(manti::dag70::Op::mul,a,two);a=b.binary(manti::dag70::Op::sub,a,c);}
 manti::dag70::Batch ref(b,{a});std::mt19937 rng(730073);
 std::cout<<"rows,mixed,repeat,oneshot_us,resident_us,oneshot_upload,resident_upload\n";
 for(unsigned n:{128u,4096u,65536u})for(bool mixed:{false,true}){
    PersistentBatch persistent(b,{a},{Mode::cuda,64u*1024u*1024u,n});
    Rows rows(n);for(unsigned i=0;i<n;++i)rows[i]={mixed&&i%8==0?Q(1,3):Q(static_cast<long>(i%127))};
    auto oracle=ref.evaluate(rows).outputs;auto cold=Clock::now();auto initial=persistent.evaluate(rows);auto cold_us=std::chrono::duration<double,std::micro>(Clock::now()-cold).count();
    if(initial.outputs!=oracle)throw std::runtime_error("cold parity");
    std::cout<<"cold,"<<n<<','<<mixed<<','<<cold_us<<','<<initial.stats.program_upload_bytes<<'\n';
    ref.evaluate(rows,{manti::dag70::Mode::cuda,64u*1024u*1024u,n});
    for(unsigned k=0;k<9;++k){double a=0,d=0;manti::dag70::Result f;Result r;
        auto one=[&]{auto t=Clock::now();f=ref.evaluate(rows,{manti::dag70::Mode::cuda,64u*1024u*1024u,n});a=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
        auto res=[&]{auto t=Clock::now();r=persistent.evaluate(rows);d=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
        if(rng()%2){one();res();}else{res();one();}
        if(f.outputs!=oracle||r.outputs!=oracle||r.stats.program_upload_bytes||r.stats.workspace_creations)throw std::runtime_error("benchmark parity");
        std::cout<<n<<','<<mixed<<','<<k<<','<<a<<','<<d<<','<<f.stats.upload_bytes<<','<<r.stats.input_upload_bytes<<'\n';
    }
 }
}

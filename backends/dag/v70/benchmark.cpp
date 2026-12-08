#include "batch.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag70;using Clock=std::chrono::steady_clock;
int main(){
    if(!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Builder b;auto x=b.input(),c=b.constant(3),two=b.constant(2),a=x;
    for(unsigned k=0;k<16;++k){a=b.binary(Op::add,a,c);a=b.binary(Op::mul,a,two);a=b.binary(Op::sub,a,c);}
    Batch batch(b,{a});std::mt19937 rng(700071);
    std::cout<<"rows,mixed,mode,repeat,us,native,gmp,chunks,upload,download\n";
    for(unsigned n:{128u,1024u,4096u,65536u})for(bool mixed:{false,true}){
        Rows rows(n);for(unsigned i=0;i<n;++i)rows[i]={mixed&&i%8==0?Q(1,3):Q(static_cast<long>(i%127))};
        auto ref=batch.evaluate(rows);std::vector<Mode> modes{Mode::gmp,Mode::host_model,Mode::cuda};
        for(auto m:modes)batch.evaluate(rows,{m});
        for(unsigned k=0;k<9;++k){std::shuffle(modes.begin(),modes.end(),rng);for(auto m:modes){
            auto t=Clock::now();auto r=batch.evaluate(rows,{m});auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(r.outputs!=ref.outputs)throw std::runtime_error("benchmark parity");
            std::cout<<n<<','<<mixed<<','<<static_cast<int>(m)<<','<<k<<','<<us<<','<<r.stats.native_rows<<','<<r.stats.gmp_rows<<','<<r.stats.chunks<<','<<r.stats.upload_bytes<<','<<r.stats.download_bytes<<'\n';
        }}
    }
}

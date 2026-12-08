#include "batch.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag69;
using Clock=std::chrono::steady_clock;
int main(){
    Builder b;auto x=b.input(),c=b.constant(3),d=b.constant(2);auto a=x;
    for(unsigned i=0;i<16;++i){a=b.binary(Op::add,a,c);a=b.binary(Op::mul,a,d);a=b.binary(Op::sub,a,c);}
    Batch batch(b,{a});std::mt19937 g(690070);
    std::cout<<"avx2="<<avx2_available()<<" avx512="<<avx512_available()<<'\n';
    std::cout<<"rows,mixed,mode,repeat,us,native_rows,gmp_rows,vector_ops\n";
    for(unsigned n:{128u,1024u,4096u})for(bool mixed:{false,true}){
        Rows rows(n);for(unsigned i=0;i<n;++i)rows[i]={mixed&&i%8==0?Q(1,3):Q(static_cast<long>(i%127))};
        auto ref=batch.evaluate(rows);
        std::vector<Mode> modes{Mode::gmp,Mode::native4,Mode::native8};
        if(avx2_available())modes.push_back(Mode::avx2);if(avx512_available())modes.push_back(Mode::avx512);
        for(auto m:modes)batch.evaluate(rows,m);
        for(unsigned k=0;k<9;++k){std::shuffle(modes.begin(),modes.end(),g);for(auto m:modes){
            auto t=Clock::now();auto r=batch.evaluate(rows,m);auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(r.outputs!=ref.outputs)throw std::runtime_error("benchmark parity");
            std::cout<<n<<','<<mixed<<','<<static_cast<int>(m)<<','<<k<<','<<us<<','<<r.stats.native_rows<<','<<r.stats.gmp_rows<<','<<r.stats.vector_ops<<'\n';
        }}
    }
}

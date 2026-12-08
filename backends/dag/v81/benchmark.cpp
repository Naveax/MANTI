#include "regional.hpp"
#include "../v68/adaptive_dag.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag81;using Clock=std::chrono::steady_clock;
int main(){
    Builder b;auto x=b.input(),y=b.input(),a=x,c=b.constant(3),two=b.constant(2);
    for(unsigned k=0;k<16;++k){a=b.binary(Op::add,a,c);a=b.binary(Op::mul,a,two);a=b.binary(Op::sub,a,c);}
    // The fractional branch can return to integer; the long independent branch remains native.
    auto f=b.binary(Op::div,y,c),r=b.binary(Op::mul,f,c),out=b.binary(Op::add,a,r);
    std::vector<Id> outputs{out};manti::dag69::Batch old(b,outputs);manti::dag68::Engine adaptive(b,outputs);Batch regional(b,outputs);
    Mode simd=manti::dag69::avx512_available()?Mode::avx512:manti::dag69::avx2_available()?Mode::avx2:Mode::native8;
    std::mt19937 rng(810082);std::cout<<"rows,mixed,route,repeat,us,native_ops,extended_ops,slots\n";
    for(unsigned n:{128u,1024u,4096u})for(bool mixed:{false,true}){
        Rows rows;for(unsigned i=0;i<n;++i)rows.push_back({Q(i%127),Q(mixed&&i%2==0?1:3)});
        auto expected=old.evaluate(rows).outputs;std::vector<unsigned> order{0,1,2,3};
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),rng);for(auto route:order){
            auto t=Clock::now();Rows result;Stats s;
            if(route==0)result=old.evaluate(rows).outputs;
            else if(route==1)result=old.evaluate(rows,simd).outputs;
            else if(route==2){result.reserve(n);for(auto& row:rows){adaptive.reset(row);result.push_back(adaptive.outputs());}}
            else{auto r=regional.evaluate(rows,simd);result=std::move(r.outputs);s=r.stats;}
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();if(result!=expected)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<mixed<<','<<route<<','<<k-1<<','<<us<<','<<s.native_ops<<','<<s.extended_ops<<','<<s.slots<<'\n';
        }}
    }
}

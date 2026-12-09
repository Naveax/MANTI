#include "rational.hpp"
#include "../v68/adaptive_dag.hpp"
#include "../v81/regional.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag90;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(900091);std::cout<<"rows,mixed,route,repeat,us,native_ops,gmp_ops\n";
    // Nonlinear rational DAG; direct classic GMP has the same algebra and outputs.
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y),c=b.constant(Q(1,3)),two=b.constant(2);
    for(unsigned k=0;k<12;++k){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}
    std::vector<Id> out{v};Batch e(b,out);manti::dag69::Batch old(b,out);manti::dag68::Engine adaptive(b,out);manti::dag81::Batch regional(b,out);
    auto simd=manti::dag69::avx512_available()?manti::dag69::Mode::avx512:manti::dag69::avx2_available()?manti::dag69::Mode::avx2:manti::dag69::Mode::native8;
    mpz_class huge=1;huge<<=160;
    for(unsigned n:{128u,4096u})for(unsigned mixed:{0u,1u,2u}){
        Rows rows;for(unsigned i=0;i<n;++i){Q x(static_cast<long>(rng()%127)-63,1+rng()%7),y(static_cast<long>(rng()%127)-63,1+rng()%11);
            if(mixed==1&&i%8==0)x+=Q(huge);if(mixed==2&&i%8==0)y=Q(1,static_cast<unsigned long>(limit));rows.push_back({x,y});}
        auto expected=old.evaluate(rows).outputs;std::vector<unsigned> order{0,1,2,3,4};
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),rng);for(auto route:order){
            auto t=Clock::now();Rows result;Counters s;
            if(route==0){result.reserve(n);for(auto& row:rows){auto x=manti::dag66::canonical(row[0]),y=manti::dag66::canonical(row[1]);Q v=x*y;for(unsigned j=0;j<12;++j){v+=Q(1,3);v/=2;v-=y;}result.push_back({std::move(v)});}}
            else if(route==1)result=old.evaluate(rows,simd).outputs;
            else if(route==2){result.reserve(n);for(auto& row:rows){adaptive.reset(row);result.push_back(adaptive.outputs());}}
            else if(route==3)result=regional.evaluate(rows,simd).outputs;
            else{auto r=e.evaluate(rows);result=std::move(r.outputs);s=r.stats;}
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(result!=expected)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<mixed<<','<<route<<','<<k-1<<','<<us<<','<<s.native_ops<<','<<s.gmp_ops<<'\n';
        }}
    }
}

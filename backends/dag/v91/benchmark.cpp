#include "integer.hpp"
#include "../v68/adaptive_dag.hpp"
#include <chrono>
#include <random>
#include <iostream>
using namespace manti::dag91;using Clock=std::chrono::steady_clock;
int main(){
    Builder b;auto x=b.input(),y=b.input(),c=b.input(),v=b.binary(Op::mul,x,y);
    for(unsigned k=0;k<8;++k){v=b.binary(Op::add,v,c);v=b.binary(Op::mul,v,b.constant(3));v=b.binary(Op::sub,v,y);}
    std::vector<Id> out{v};Batch e(b,out);manti::dag69::Batch ref(b,out);manti::dag68::Engine old(b,out);
    std::mt19937_64 rng(910092);
    std::cout<<"rows,bits,route,repeat,us,native64,native128,native256,gmp\n";
    for(unsigned n:{128u,4096u})for(unsigned bits:{32u,80u,120u,160u,240u}){
        Rows rows;
        for(unsigned i=0;i<n;++i){mpz_class x=1,y=1;x<<=bits;y<<=(bits/2);x+=static_cast<unsigned long>(rng()%1000);y+=static_cast<unsigned long>(rng()%1000);
            if(i%2)x=-x;rows.push_back({Q(x),Q(y),Q(static_cast<long>(rng()%1000))});}
        auto expected=ref.evaluate(rows).outputs;std::vector<unsigned> order{0,1,2,3};
        for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),rng);for(auto route:order){
            auto t=Clock::now();Rows result;Stats s;
            if(route==0){result.reserve(n);for(auto& row:rows){Q v=row[0]*row[1];for(unsigned j=0;j<8;++j){v+=row[2];v*=3;v-=row[1];}result.push_back({std::move(v)});}}
            else if(route==1)result=ref.evaluate(rows).outputs;
            else if(route==2){result.reserve(n);for(auto& row:rows){old.reset(row);result.push_back(old.outputs());}}
            else{auto r=e.evaluate(rows);result=std::move(r.outputs);s=r.stats;}
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();if(result!=expected)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<bits<<','<<route<<','<<k-1<<','<<us<<','<<s.native64<<','<<s.native128<<','<<s.native256<<','<<s.gmp<<'\n';
        }}
    }
}

#include "workspace.hpp"
#include "../v91/integer.hpp"
#include <random>
#include <chrono>
#include <iostream>
using namespace manti::dag97;using Clock=std::chrono::steady_clock;
int main(){
    Builder b;auto x=b.input(),y=b.input(),c=b.input(),v=x;
    // A variable nonzero divisor prevents polynomial reduction.
    auto one=b.constant(1),den=b.binary(Op::add,b.binary(Op::mul,y,y),one);
    for(unsigned k=0;k<8;++k){v=b.binary(Op::mul,v,den);v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,den);v=b.binary(Op::sub,v,y);}
    std::vector<Id> out{v};Batch modern(b,out);manti::dag77::Workspace old(b,out);manti::dag91::Batch fixed(b,out);manti::dag66::Engine ref(b,out);
    std::mt19937_64 rng(970098);std::cout<<"rows,bits,profile,route,repeat,us,integer_ops,rational_ops\n";
    for(unsigned n:{128u,4096u})for(unsigned bits:{64u,256u,512u})for(unsigned mixed:{0u,1u}){
        Rows rows,expected;
        for(unsigned i=0;i<n;++i){
            mpz_class a=1;a<<=bits;a+=static_cast<unsigned long>(rng()%1000);Q y(long(1+rng()%31)),d=y*y+1,c=d*Q(long(rng()%127)-63);
            if(mixed&&i%8==0)c+=Q(1,7);
            rows.push_back({Q(a),y,c});ref.reset(rows.back());expected.push_back(ref.outputs());
        }
        std::vector<unsigned> order{0,1,2,3,4};
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),rng);for(auto route:order){
            auto t=Clock::now();Rows result;Stats s;
            if(route==0){result.reserve(n);for(auto& row:rows){Q v=row[0],den=row[1]*row[1]+1;for(unsigned k=0;k<8;++k){v*=den;v+=row[2];v/=den;v-=row[1];}result.push_back({std::move(v)});}}
            else if(route==1){result.reserve(n);for(auto& row:rows){ref.reset(row);result.push_back(ref.outputs());}}
            else if(route==2){result.reserve(n);for(auto& row:rows)result.push_back(old.evaluate(row).outputs);}
            else if(route==3)result=fixed.evaluate(rows).outputs;
            else{auto r=modern.evaluate(rows);result=std::move(r.outputs);s=r.stats;}
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if(result!=expected)throw std::runtime_error("benchmark parity");
            if(rep)std::cout<<n<<','<<bits<<','<<mixed<<','<<route<<','<<rep-1<<','<<us<<','<<s.integer_ops<<','<<s.rational_ops<<'\n';
        }}
    }
}

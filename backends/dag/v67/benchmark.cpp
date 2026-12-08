#include "algebra.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag67;
using Clock=std::chrono::steady_clock;
int main(){
 std::mt19937 rng(670068);std::cout<<"branches,repeat,reference_us,optimized_us,reference_ops,optimized_ops\n";
 for(unsigned n:{128u,1024u,4096u}){
    Builder b;auto z=b.constant(0),one=b.constant(1),two=b.constant(2);std::vector<Id> out;std::vector<Q> p(n,3);
    for(unsigned i=0;i<n;++i){auto x=b.input();auto a=b.binary(Op::add,x,z);auto m=b.binary(Op::mul,a,one);auto t=b.binary(Op::add,m,two);
        auto dead=b.binary(Op::sub,t,t);auto zero=b.binary(Op::mul,t,z);auto u=b.binary(Op::add,dead,zero);out.push_back(b.binary(Op::add,t,u));}
    manti::dag66::Engine ref(b,out);Optimized opt(b,out);
    for(unsigned k=0;k<10;++k){double a=0,c=0;Stats x,y;auto run=[&](auto& engine,Stats& s,double& time){auto start=Clock::now();s=engine.reset(p);time=std::chrono::duration<double,std::micro>(Clock::now()-start).count();};
        if(rng()%2){run(ref,x,a);run(opt,y,c);}else{run(opt,y,c);run(ref,x,a);}
        if(ref.outputs()!=opt.outputs())throw std::runtime_error("parity");
        if(k)std::cout<<n<<','<<k-1<<','<<a<<','<<c<<','<<x.evaluated<<','<<y.evaluated<<'\n';
    }
 }
}

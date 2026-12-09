#include "factor.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag76;using Clock=std::chrono::steady_clock;
int main(){
 std::mt19937 rng(760077);std::cout<<"degree,repeat,reference_us,optimized_us,reference_ops,optimized_ops\n";
 for(unsigned degree:{4u,8u,16u,32u}){
    Builder b;auto x=b.input(),power=x,out=b.constant(1);
    for(unsigned k=1;k<=degree;++k){out=b.binary(Op::add,out,b.binary(Op::mul,power,b.constant(Q(k+1))));if(k<degree)power=b.binary(Op::mul,power,x);}
    manti::dag66::Engine ref(b,{out});Optimized opt(b,{out},{false,true,32});
    for(unsigned k=0;k<10;++k){
        double a=0,c=0;auto run=[&](auto& e,double& time){auto t=Clock::now();for(long i=1;i<=1024;++i){e.reset({Q(i,1025)});auto v=e.outputs();if(v.empty())throw std::runtime_error("output");}time=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
        if(rng()%2){run(ref,a);run(opt,c);}else{run(opt,c);run(ref,a);}
        for(long i=1;i<=1024;++i){ref.reset({Q(i,1025)});opt.reset({Q(i,1025)});if(ref.outputs()!=opt.outputs())throw std::runtime_error("parity");}
        if(k)std::cout<<degree<<','<<k-1<<','<<a<<','<<c<<','<<opt.rewrite_stats().before<<','<<opt.rewrite_stats().after<<'\n';
    }
 }
}

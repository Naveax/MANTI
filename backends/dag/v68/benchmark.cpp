#include "adaptive_dag.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag68;
using Clock=std::chrono::steady_clock;
int main(){
 std::mt19937 g(680069);std::cout<<"branches,bits,repeat,gmp_us,adaptive_us,operations\n";
 for(unsigned n:{128u,1024u,4096u})for(unsigned bits:{8u,32u,64u,128u,256u}){
    Builder b;auto c=b.constant(3);std::vector<Id> outputs;std::vector<Q> p(n);
    for(unsigned i=0;i<n;++i){auto x=b.input();auto a=b.binary(Op::add,x,c);auto m=b.binary(Op::mul,a,a);outputs.push_back(b.binary(Op::sub,m,x));mpz_class z=1;z<<=(bits-2);z+=i%31;p[i]=Q(z);}
    manti::dag66::Engine ref(b,outputs);Engine opt(b,outputs);
    for(unsigned k=0;k<10;++k){double a=0,d=0;Stats s,t;
        auto run=[&](auto& e,Stats& st,double& ms){auto start=Clock::now();st=e.reset(p);ms=std::chrono::duration<double,std::micro>(Clock::now()-start).count();};
        if(g()%2){run(ref,s,a);run(opt,t,d);}else{run(opt,t,d);run(ref,s,a);}
        if(ref.outputs()!=opt.outputs()||s.evaluated!=t.evaluated)throw std::runtime_error("benchmark parity");
        if(k)std::cout<<n<<','<<bits<<','<<k-1<<','<<a<<','<<d<<','<<s.evaluated<<'\n';
    }
 }
}

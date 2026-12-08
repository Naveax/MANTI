#include "liveness.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag77;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937 rng(770078);std::cout<<"nodes,shape,repeat,reference_us,reuse_us,reference_slots,reuse_slots\n";
    for(unsigned n:{128u,1024u,8192u})for(unsigned shape:{0u,1u}){
        Builder b;auto x=b.input(),c=b.constant(1),v=x;std::vector<Id> outputs;
        for(unsigned i=0;i<n;++i){v=b.binary(Op::add,v,c);if(shape&&i%16==15)outputs.push_back(v);}
        if(outputs.empty()||outputs.back()!=v)outputs.push_back(v);
        manti::dag66::Engine ref(b,outputs);Workspace w(b,outputs);
        for(unsigned k=0;k<10;++k){double a=0,d=0;std::vector<Q> rv,wv;
            auto full=[&]{auto t=Clock::now();ref.reset({Q(1+k)});rv=ref.outputs();a=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
            auto reuse=[&]{auto t=Clock::now();wv=w.evaluate({Q(1+k)}).outputs;d=std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
            if(rng()%2){full();reuse();}else{reuse();full();}
            if(rv!=wv)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<shape<<','<<k-1<<','<<a<<','<<d<<','<<ref.node_count()<<','<<w.plan().stats().slots<<'\n';
        }
    }
}

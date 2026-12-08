#include "geometry.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
using namespace manti::geometry71;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(710072);
    std::cout<<"cases,mixed,repeat,gmp_us,adaptive_us,native_calls,gmp_calls\n";
    for(unsigned n:{1024u,16384u,65536u})for(bool mixed:{false,true}){
        std::vector<std::array<P3<I>,4>> cases(n);
        for(unsigned i=0;i<n;++i)for(auto& p:cases[i])for(auto& x:p)x=mixed&&i%8==0?(rng()%2?INT64_MIN:INT64_MAX):static_cast<I>(rng()%2000001)-1000000;
        for(unsigned k=0;k<10;++k){
            std::vector<int> a(n),b(n);double t0=0,t1=0;Stats s;
            auto run=[&](Mode m,std::vector<int>& out,double& ms,Stats* st){
                auto t=Clock::now();for(unsigned i=0;i<n;++i){auto& c=cases[i];out[i]=orientation3(c[0],c[1],c[2],c[3],m,st);}
                ms=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            };
            if(rng()%2){run(Mode::gmp,a,t0,nullptr);run(Mode::adaptive,b,t1,&s);}else{run(Mode::adaptive,b,t1,&s);run(Mode::gmp,a,t0,nullptr);}
            if(a!=b)throw std::runtime_error("benchmark parity");
            if(k)std::cout<<n<<','<<mixed<<','<<k-1<<','<<t0<<','<<t1<<','<<s.native<<','<<s.gmp<<'\n';
        }
    }
}

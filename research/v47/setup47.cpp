#include "incremental47.hpp"
#include <chrono>
#include <random>
#include <iostream>
using namespace u47;
int main(){using C=std::chrono::steady_clock;std::cout<<"scene,seed,reset_us,full_us\n";for(int scene:{0,1})for(unsigned seed:{4702,4703,4704}){std::mt19937_64 rng(seed);V p(3072);long l=scene?40:320;for(auto&x:p){x=Q(long(rng()%(2*l+1))-l,8);x.canonicalize();}std::vector<double>a,b;for(int i=0;i<3;i++){Contact c(Q(2),Q(3,5));auto s=C::now();c.reset(p);auto m=C::now();auto v=run(p,Q(2),Q(3,5),Mode::Grid);auto e=C::now();if(c.force()!=v.force)throw std::runtime_error("setup");a.push_back(std::chrono::duration<double,std::micro>(m-s).count());b.push_back(std::chrono::duration<double,std::micro>(e-m).count());}std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());std::cout<<scene<<','<<seed<<','<<a[1]<<','<<b[1]<<'\n';}}

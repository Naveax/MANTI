#include <array>
#include "adaptive32.hpp"
#include <iostream>
#include <chrono>
#include <random>
#include <numeric>
using clock32=std::chrono::steady_clock;
int main(){try{S n,ni,reps;int base,chosen;std::cin>>n>>ni>>reps>>base>>chosen;std::vector<Node>ns(n);for(auto&x:ns)std::cin>>x.op>>x.a>>x.b;std::vector<std::vector<Z>>inputs(reps,std::vector<Z>(ni));for(auto&v:inputs)for(auto&x:v){std::string s;std::cin>>s;if(x.set_str(s,16))throw std::runtime_error("parse");}if(!std::cin)throw std::runtime_error("read");auto t=clock32::now();Adaptive32 a(ns,base);auto e=clock32::now();Adaptive32 b(ns,chosen);auto f=clock32::now();std::cout<<"setup "<<std::chrono::duration<double,std::nano>(e-t).count()<<' '<<std::chrono::duration<double,std::nano>(f-e).count()<<'\n';std::array<Adaptive32*,2>eng{&a,&b};std::array<std::vector<Z>,2>out{std::vector<Z>(n),std::vector<Z>(n)};std::mt19937 rng(322);for(S r=0;r<reps;r++){double upd[2],full[2];int first=rng()%2;for(int j=0;j<2;j++){int k=(first+j)%2;auto s=clock32::now();eng[k]->update(inputs[r]);auto m=clock32::now();for(S i=0;i<n;i++)out[k][i]=eng[k]->value(i);auto z=clock32::now();upd[k]=std::chrono::duration<double,std::nano>(m-s).count();full[k]=std::chrono::duration<double,std::nano>(z-s).count();}if(out[0]!=out[1])throw std::runtime_error("mismatch");std::cout<<upd[0]<<' '<<upd[1]<<' '<<full[0]<<' '<<full[1]<<'\n';}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

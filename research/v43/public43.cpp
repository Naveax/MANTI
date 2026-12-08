#include "auto43.hpp"
#include <random>
#include <chrono>
#include <cassert>
#include <iostream>
#include <array>
using namespace u43;
V randomv(size_t n,unsigned b,std::mt19937_64&r){V v(n);for(auto&x:v)for(unsigned j=0;j<b;j+=64){x<<=std::min(64u,b-j);x+=r()&u42::mask(std::min(64u,b-j));}return v;}
int main(int argc,char**argv){std::mt19937_64 r(argc>1?std::stoul(argv[1]):4311);size_t checks=0;std::cout<<"bits,n,depth,pattern,selected,reference_us,auto_us\n";for(auto p:accepted43){TwoBranchPlan a(p.b,p.n,p.d,true),g(p.b,p.n,p.d,false);std::vector<V> in(4);for(auto&v:in)v=randomv(p.n,p.b,r);a.run(in);g.run(in);for(int pat:{1,2}){std::array<std::vector<double>,2> ts;for(int j=0;j<9;j++){if(pat==1)in[0]=randomv(p.n,p.b,r);else for(auto&v:in)v=randomv(p.n,p.b,r);std::array<TwoBranchPlan*,2> plans{&g,&a};int first=r()%2;for(int z:{first,1-first}){auto t=std::chrono::steady_clock::now();plans[z]->run(in);ts[z].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());}for(int k=0;k<3;k++){assert(a.output(k)==g.output(k));checks+=p.n;}}for(auto&v:ts)std::sort(v.begin(),v.end());std::cout<<p.b<<','<<p.n<<','<<p.d<<','<<pat<<','<<a.v42_selected()<<','<<ts[0][4]<<','<<ts[1][4]<<'\n';}}std::cerr<<"comparisons="<<checks<<'\n';}

#include "dag43.hpp"
#include <random>
#include <iostream>
#include <chrono>
#include <array>
#include <cassert>
using namespace u43;
using C=std::chrono::steady_clock;
V randomv(size_t n,unsigned b,std::mt19937_64&r){V v(n);for(auto&x:v){for(unsigned j=0;j<b;j+=64){x<<=std::min(64u,b-j);x+=r()&u42::mask(std::min(64u,b-j));}}return v;}
int main(int argc,char**argv){unsigned seed=argc>1?std::stoul(argv[1]):43;std::mt19937_64 rng(seed);size_t checks=0;std::cout<<"bits,n,depth,pattern,baseline_us,fused_gmp_us,v42_full_us,v42_incremental_us,packed,wide,native\n";for(unsigned b:{3u,9u,31u,65u,129u,513u})for(size_t n:{1027u,4099u})for(unsigned d:{1u,8u,32u}){std::vector<Node> ns(4,{Op::Input});std::vector<size_t> out;for(size_t branch=0;branch<2;branch++){size_t a=branch*2;for(unsigned j=0;j<d;j++){ns.push_back({Op::Chain,a,branch*2+1});a=ns.size()-1;}out.push_back(a);}ns.push_back({Op::Add,out[0],out[1]});out.push_back(ns.size()-1);std::vector<V> in;for(int j=0;j<4;j++)in.push_back(randomv(n,b,rng));Graph base(ns,out,4,n,false,false),gmp(ns,out,4,n,true,false),full(ns,out,4,n,true,true,true),inc(ns,out,4,n,true,true,true);std::array<Graph*,4> gs{&base,&gmp,&full,&inc};for(auto g:gs)g->run(in,false);for(int pattern=0;pattern<3;pattern++){std::array<std::vector<double>,4> ts;Stats s;for(int rep=0;rep<7;rep++){if(pattern==1)in[0]=randomv(n,b,rng);if(pattern==2)for(auto&v:in)v=randomv(n,b,rng);std::array<int,4> order{0,1,2,3};std::shuffle(order.begin(),order.end(),rng);for(int id:order){auto t=C::now();auto st=gs[id]->run(in,id==3);auto end=C::now();ts[id].push_back(std::chrono::duration<double,std::micro>(end-t).count());if(id==2)s=st;}for(int id=1;id<4;id++)for(size_t j=0;j<3;j++){assert(gs[id]->output(j)==base.output(j));checks+=n;}}std::cout<<b<<','<<n<<','<<d<<','<<pattern;for(auto&v:ts){std::sort(v.begin(),v.end());std::cout<<','<<v[3];}std::cout<<','<<s.packed<<','<<s.wide_packed<<','<<s.native<<'\n';}}std::cerr<<"comparisons="<<checks<<'\n';}

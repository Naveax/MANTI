#include "auto46.hpp"
#include <random>
#include <iostream>
using namespace u46;
int main(){std::mt19937_64 rng(4610);S checks=0,scenes=0;for(unsigned p=0;p<4;p++)for(S n:{256,1024}){V x(3*n);for(S i=0;i<n;i++)for(S a=0;a<3;a++){long lim=p==0?320:p==1?40:p==2?(a==0?1600:10):160;long v=long(rng()%(2*lim+1))-lim;if(p==3)v+=long(i%4)*800;x[3*i+a]=Q(v,8);x[3*i+a].canonicalize();}Graph<Q> g({{Op::Input},{Op::Input},contact_node(0,1,p,n,true)},{2},{3*n,2});for(int f=0;f<2;f++){x[rng()%x.size()]+=Q(1,8);g.run({x,{Q(2),Q(3,5)}});auto ref=contact46::run(x,Q(2),Q(3,5),contact46::Mode::Brute);if(g.output(0)!=ref.force)throw std::runtime_error("selector mismatch");checks+=x.size();scenes++;}}if(contact_node(0,1,99,17,true).contact_mode!=contact46::Mode::SweepX)throw std::runtime_error("default");std::cout<<"scenes="<<scenes<<" comparisons="<<checks<<"\n";}

#include "bridge50.hpp"
#include "profiles50.hpp"
#include <iostream>
using namespace u50;
void ck(bool b){if(!b)throw std::runtime_error("edge");}
int main(){size_t checks=0,tests=0,reject=0;for(unsigned t=1;t<=4;t++)for(unsigned threshold:{0,25,50,101}){Bridge b(8,16,canonical(Q(3,5)),{t,1,threshold,1});V p={0,0,0,1,0,0,-1,0,0};b.reset(p);ck(b.native());for(Q x:{canonical(Q(1,8)),canonical(Q(1,17)),Q(Z(1)<<130),Q(0)}){b.update({{0,{x,0,0}}});p[0]=x;ck(b.force()==run(p,Q(2),canonical(Q(3,5)),Mode::Brute).force);ck(b.positions()==p);checks+=2*p.size();++tests;if(x==canonical(Q(1,8)))ck(b.native());else ck(!b.native());}b.reset(p);ck(b.native());auto v=b.force();try{b.update({{0,{canonical(Q(1,17)),0,0}},{0,{0,0,0}}});throw std::logic_error("accepted");}catch(const std::invalid_argument&){++reject;}ck(b.native()&&b.force()==v);checks+=v.size();}size_t profiles=0;for(int s=0;s<4;++s)for(S n:{256,1024})for(int m=1;m<=3;++m)profiles+=bool(measured(s,n,m));ck(profiles==18);std::cout<<"edge cases="<<tests<<" comparisons="<<checks<<" rejects="<<reject<<" profiles="<<profiles<<"\n";}

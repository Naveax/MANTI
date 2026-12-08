#include "auto43.hpp"
#include <cassert>
#include <random>
#include <iostream>
using namespace u43;
int main(){std::mt19937_64 r(4310);size_t cases=0,values=0,selected=0;for(unsigned b:{3u,9u,31u,65u,129u,513u})for(size_t n:{1027u,4099u})for(unsigned d:{1u,8u,32u}){TwoBranchPlan a(b,n,d,true),g(b,n,d,false);selected+=a.v42_selected();std::vector<V> in(4,V(n));for(auto&v:in)for(auto&x:v){for(unsigned j=0;j<b;j+=64){x<<=std::min(64u,b-j);x+=r()&u42::mask(std::min(64u,b-j));}}for(int k=0;k<3;k++){if(k==1)in[0][0]=0;if(k==2)in[2][0]=1;a.run(in);g.run(in);for(int j=0;j<3;j++){assert(a.output(j)==g.output(j));values+=n;}cases++;}auto old=a.output(0);in[0][0]=-1;try{a.run(in);assert(false);}catch(const std::overflow_error&){}assert(a.output(0)==old);}std::cout<<"{\"cases\":"<<cases<<",\"values\":"<<values<<",\"selected\":"<<selected<<",\"invalid\":36}\n";}

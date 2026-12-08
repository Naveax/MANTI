#include "fixtures.hpp"
#include <iostream>
using namespace manti::cuda61;
using namespace manti::cuda61::test;
int main(){
 std::mt19937_64 g(610061);std::size_t frames=0,checks=0;
 for(unsigned n:{0u,1u,7u,127u,128u,129u,257u})for(I r:{1,8,32})for(I spacing:{1,64}){
    auto p=scene(n,spacing,g);auto f=manti::cuda58::cpu_reference(p,r);
    for(unsigned k=0;k<40;++k){
        auto e=changes(p,k,g);host_delta(p,f,r,e);ck(f==manti::cuda58::cpu_reference(p,r));++frames;checks+=3*n;
    }
 }
 std::vector<Point> p{{0,0,0},{1,0,0}};auto f=manti::cuda58::cpu_reference(p,2);auto before=p,old=f;
 unsigned rejects=0;
 try{host_delta(p,f,2,{{0,{0,0,0}},{0,{2,0,0}}});throw std::logic_error("duplicate accepted");}catch(const std::invalid_argument&){++rejects;}
 try{host_delta(p,f,2,{{2,{0,0,0}}});throw std::logic_error("index accepted");}catch(const std::invalid_argument&){++rejects;}
 try{host_delta(p,f,2,{{0,{manti::cuda58::coordinate_limit+1,0,0}}});throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
 ck(p==before&&f==old);
 std::cout<<"frames="<<frames<<" force_components="<<checks<<" rejects="<<rejects<<'\n';
}

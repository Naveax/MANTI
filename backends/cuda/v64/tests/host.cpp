#include "../device_index.hpp"
#include "../../v61/tests/fixtures.hpp"
#include <iostream>
using namespace manti::cuda64;
using manti::cuda61::test::ck;
int main(){
 std::mt19937_64 g(640064);std::size_t frames=0,checks=0;
 for(unsigned n:{0u,1u,7u,127u,128u,129u,257u})for(I r:{1,8,32})for(I spacing:{1,64}){
    auto p=manti::cuda61::test::scene(n,spacing,g);auto f=manti::cuda58::cpu_reference(p,r);auto idx=host_index(p,r);
    for(std::size_t i=0;i<p.size();++i)ck(force(p.data(),idx.data(),idx.size(),i,r)==f[i]);
    for(unsigned k=0;k<40;++k){auto e=manti::cuda61::test::changes(p,k,g);bool full=k%3==0;auto count=host_update(p,f,r,e,full);
        ck(count<=n&&(!e.empty()||count==0));if(full&&!e.empty())ck(count==n);
        ck(f==manti::cuda58::cpu_reference(p,r));++frames;checks+=3*n;}
 }
 std::vector<Point> p{{0,0,0},{1,0,0},{100,0,0},{101,0,0},{1000,0,0}};
 auto f=manti::cuda58::cpu_reference(p,8);ck(host_update(p,f,8,{{0,{102,0,0}}})==4);ck(f==manti::cuda58::cpu_reference(p,8));
 auto before=p,old=f;unsigned rejects=0;
 try{host_update(p,f,8,{{0,{0,0,0}},{0,{1,2,3}}});throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}
 try{host_update(p,f,8,{{5,{0,0,0}}});throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}
 try{host_update(p,f,8,{{0,{manti::cuda58::coordinate_limit+1,0,0}}});throw std::logic_error("accepted");}catch(const std::range_error&){++rejects;}
 ck(p==before&&f==old);
 std::cout<<"frames="<<frames<<" force_components="<<checks<<" rejects="<<rejects<<'\n';
}

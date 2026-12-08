#include "../affected_grid.hpp"
#include "../../v61/tests/fixtures.hpp"
#include <iostream>
using namespace manti::cuda62;
using manti::cuda61::test::ck;
int main(){
 std::mt19937_64 g(620062);std::size_t frames=0,checks=0;
 for(unsigned n:{0u,1u,7u,127u,128u,129u,257u})for(I r:{1,8,32})for(I spacing:{1,64}){
    auto p=manti::cuda61::test::scene(n,spacing,g);HostContact engine;engine.reset(p,r);
    ck(engine.force()==manti::cuda58::cpu_reference(p,r));
    for(unsigned k=0;k<40;++k){
        auto e=manti::cuda61::test::changes(p,k,g);auto before=engine.force();
        std::size_t moved=0;for(auto x:e){moved+=p[x.id]!=x.point;p[x.id]=x.point;}
        auto s=engine.update(e,k%3==0);ck(s.moved==moved&&s.recomputed<=n&&s.recomputed>=moved);
        if(!moved)ck(s.recomputed==0&&engine.force()==before);
        ck(engine.force()==manti::cuda58::cpu_reference(p,r));++frames;checks+=3*n;
    }
 }
 // Movement out of an old contact and into a new contact, no other movement.
 HostContact e;std::vector<Point> p{{0,0,0},{1,0,0},{100,0,0},{101,0,0},{1000,0,0}};
 e.reset(p,8);auto s=e.update({{0,{102,0,0}}});p[0]={102,0,0};ck(e.force()==manti::cuda58::cpu_reference(p,8));ck(s.recomputed==4);
 auto before=e.force();unsigned rejects=0;
 try{e.update({{0,{0,0,0}},{0,{1,2,3}}});throw std::logic_error("duplicate accepted");}catch(const std::invalid_argument&){++rejects;}
 try{e.update({{5,{0,0,0}}});throw std::logic_error("index accepted");}catch(const std::invalid_argument&){++rejects;}
 try{e.update({{0,{manti::cuda58::coordinate_limit+1,0,0}}});throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
 ck(e.force()==before);
 std::cout<<"frames="<<frames<<" force_components="<<checks<<" rejects="<<rejects<<'\n';
 std::cout<<"n,spacing,moved,recomputed,full_candidates,incremental_candidates\n";
 for(unsigned n:{1024u,4096u})for(I spacing:{8,16,32,128})for(unsigned m:{1u,16u,256u}){
    std::vector<Point> p(n);for(unsigned i=0;i<n;++i)p[i]={static_cast<I>(i%32)*spacing,static_cast<I>((i/32)%32)*spacing,static_cast<I>(i/1024)*spacing};
    HostContact c;c.reset(p,32);std::vector<Edit> edits;
    for(unsigned i=0;i<m;++i){p[i].x+=1;edits.push_back({i,p[i]});}
    auto d=c.update(edits);auto full=manti::cuda60::host_grid_force(p,32);ck(c.force()==full.force&&d.candidate_visits<=full.candidate_visits);
    std::cout<<n<<','<<spacing<<','<<m<<','<<d.recomputed<<','<<full.candidate_visits<<','<<d.candidate_visits<<'\n';
 }
}

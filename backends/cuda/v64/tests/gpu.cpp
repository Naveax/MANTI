#include "../device_grid.hpp"
#include "../../v61/tests/fixtures.hpp"
#include "../../v58/cuda_contact.hpp"
#include <iostream>
using namespace manti::cuda64;
using manti::cuda61::test::ck;
int main(){
 if(!manti::cuda58::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
 std::mt19937_64 g(640065);std::size_t frames=0,checks=0;DeviceGrid grid;
 for(unsigned n:{0u,1u,127u,128u,129u,257u})for(I r:{1,8,32})for(I spacing:{1,64}){
    auto p=manti::cuda61::test::scene(n,spacing,g);grid.reset(p,r);ck(grid.download()==manti::cuda58::cpu_reference(p,r));
    for(unsigned k=0;k<25;++k){auto e=manti::cuda61::test::changes(p,k,g);auto prev=grid.stats();bool full=k%3==0;
        grid.update(e,full);for(auto x:e)p[x.id]=x.point;auto s=grid.stats();
        ck(s.last_upload_bytes==e.size()*32&&s.sorts==prev.sorts+!e.empty());
        ck(s.full_steps==prev.full_steps+(!e.empty()&&full)&&s.marked_steps==prev.marked_steps+(!e.empty()&&!full));
        auto f=grid.download();ck(f==manti::cuda58::cpu_reference(p,r));ck(grid.stats().last_download_bytes==n*24);
        try{grid.update({{n,{0,0,0}}});throw std::runtime_error("invalid accepted");}catch(const std::invalid_argument&){}
        ck(grid.download()==f);++frames;checks+=3*n;}
 }
 std::cout<<"physical_gpu_frames="<<frames<<" force_components="<<checks<<'\n';
}

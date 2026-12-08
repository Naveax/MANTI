#include "../spatial_contact.hpp"
#include "../../v61/tests/fixtures.hpp"
#include "../../v58/cuda_contact.hpp"
#include <iostream>
using namespace manti::cuda62;
using manti::cuda61::test::ck;
int main(){
 if(!manti::cuda58::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
 std::mt19937_64 g(620063);std::size_t frames=0,checks=0;SpatialContact c;
 for(unsigned n:{0u,1u,127u,128u,129u,257u})for(I r:{1,8,32})for(I spacing:{1,64}){
    auto p=manti::cuda61::test::scene(n,spacing,g);c.reset(p,r);ck(c.download()==manti::cuda58::cpu_reference(p,r));
    for(unsigned k=0;k<25;++k){
        auto edits=manti::cuda61::test::changes(p,k,g);auto prev=c.stats();std::size_t moved=0;
        for(auto x:edits){moved+=p[x.id]!=x.point;p[x.id]=x.point;}
        c.update(edits,k%3==0);auto s=c.stats();ck(s.moved==moved&&s.recomputed>=moved&&s.recomputed<=n);
        if(!moved)ck(s.last_upload_bytes==0&&s.kernels==prev.kernels&&s.recomputed==0);
        else ck(s.kernels==prev.kernels+1);
        auto out=c.download();ck(out==manti::cuda58::cpu_reference(p,r));
        try{c.update({{n,{0,0,0}}});throw std::runtime_error("invalid accepted");}catch(const std::invalid_argument&){}
        ck(c.download()==out);++frames;checks+=3*n;
    }
 }
 std::cout<<"physical_gpu_frames="<<frames<<" force_components="<<checks<<'\n';
}

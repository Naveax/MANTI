#include "fixtures.hpp"
#include "../incremental_contact.hpp"
#include "../../v58/cuda_contact.hpp"
#include <iostream>
using namespace manti::cuda61;
using namespace manti::cuda61::test;
int main(){
 if(!manti::cuda58::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
 std::mt19937_64 g(610062);IncrementalContact e;std::size_t frames=0,checks=0;
 for(unsigned n:{0u,1u,127u,128u,129u,257u})for(I r:{1,8,32})for(I spacing:{1,64}){
    auto p=scene(n,spacing,g);e.reset(p,r);ck(e.force_ready());ck(e.download()==manti::cuda58::cpu_reference(p,r));
    for(unsigned k=0;k<25;++k){
        auto edits=changes(p,k,g);auto previous=e.stats();bool full=k%3==0;
        e.update(edits,full);for(auto x:edits)p[x.id]=x.point;
        auto s=e.stats();ck(s.last_upload_bytes==edits.size()*32);ck(e.force_ready());
        ck(s.full_steps==previous.full_steps+(!edits.empty()&&full));ck(s.delta_steps==previous.delta_steps+(!edits.empty()&&!full));
        auto f=e.download();ck(f==manti::cuda58::cpu_reference(p,r));ck(e.stats().last_download_bytes==n*24);
        try{e.update({{n,{0,0,0}}});throw std::runtime_error("bad index accepted");}catch(const std::invalid_argument&){}
        ck(e.force_ready()&&e.download()==f);++frames;checks+=3*n;
    }
 }
 std::cout<<"physical_gpu_frames="<<frames<<" force_components="<<checks<<'\n';
}

#include "resident_contact.hpp"
#include "../v58/cuda_contact.hpp"
#include <iostream>
#include <random>
using namespace manti::cuda59;
void ck(bool v){if(!v)throw std::runtime_error("resident parity");}
int main(){
 if(!manti::cuda58::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
 ResidentContact r;std::mt19937_64 g(590059);std::size_t frames=0,checks=0;
 for(unsigned n:{0u,1u,127u,128u,129u,257u})for(I radius:{1,8,32}){
    std::vector<Point> p(n);for(auto& a:p)a={static_cast<I>(g()%65)-32,static_cast<I>(g()%65)-32,static_cast<I>(g()%65)-32};
    r.reset(p,radius);ck(!r.force_ready());ck(r.stats().last_upload_bytes==n*24);
    try{r.download();throw std::runtime_error("dirty download accepted");}catch(const std::logic_error&){}
    for(unsigned f=0;f<24;++f){
        std::vector<Edit> edits;unsigned count=n?f%4==0?n:f%4==1?1:f%4==2?n/4:0:0;
        for(unsigned i=0;i<count;++i){p[i].x+=static_cast<I>(g()%5)-2;edits.push_back({i,p[i]});}
        r.update(edits);ck(r.stats().last_upload_bytes==count*32);if(count)ck(!r.force_ready());
        r.compute();auto s=r.stats();ck(r.force_ready());r.compute();ck(r.stats().completed_kernels==s.completed_kernels);
        auto out=r.download();ck(out==manti::cuda58::cpu_reference(p,radius));ck(r.stats().last_download_bytes==n*24);
        try{r.update({{n,{0,0,0}}});throw std::runtime_error("bad edit accepted");}catch(const std::invalid_argument&){}
        ck(r.force_ready()&&r.download()==out);
        if(n>=2){try{r.update({{0,{0,0,0}},{0,{1,2,3}}});throw std::runtime_error("duplicate accepted");}catch(const std::invalid_argument&){}ck(r.force_ready()&&r.download()==out);}
        ++frames;checks+=3*n;
    }
 }
 std::cout<<"physical_gpu_frames="<<frames<<" force_components="<<checks<<'\n';
}

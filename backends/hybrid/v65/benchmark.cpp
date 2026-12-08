#include "hybrid.hpp"
#include <iostream>
#include <random>
using namespace manti::hybrid65;
int main(){
    if(!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    std::mt19937 rng(650065);std::cout<<"n,spacing,share,cpu_count,gpu_count,total_ms,cpu_ms,gpu_ms,next_share\n";
    for(unsigned n:{1024u,4096u})for(I spacing:{8,32,128}){
        std::vector<Point> p(n);for(unsigned i=0;i<n;++i)p[i]={static_cast<I>(i%32)*spacing,static_cast<I>((i/32)%32)*spacing,static_cast<I>(i/1024)*spacing};
        auto ref=manti::cuda58::cpu_reference(p,32);std::vector<unsigned> shares{0,250,500,750,1000};
        for(auto s:shares)compute(p,32,s,4,true);
        for(unsigned k=0;k<7;++k){std::shuffle(shares.begin(),shares.end(),rng);for(auto s:shares){auto x=compute(p,32,s,4,true);
            if(x.forces!=ref)throw std::runtime_error("benchmark parity");
            std::cout<<n<<','<<spacing<<','<<s<<','<<x.work.cpu_count<<','<<x.work.gpu_count<<','<<x.total_ms<<','<<x.cpu_ms<<','<<x.gpu_ms<<','<<x.next_gpu_permille<<'\n';}}
    }
}

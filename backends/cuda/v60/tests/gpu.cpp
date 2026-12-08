#include "fixtures.hpp"
#include "../cuda_grid.hpp"
#include "../../v58/cuda_contact.hpp"
#include <iostream>
using namespace manti::cuda60;
using namespace manti::cuda60::test;
int main(){
    if(!manti::cuda58::gpu_available()){std::cout<<"SKIP: no CUDA device or compatible driver\n";return 77;}
    auto all=cases();std::uint64_t checks=0;
    for(const auto& c:all){
        auto out=gpu_grid_force(c.first,c.second);
        ck(out==manti::cuda58::cpu_reference(c.first,c.second));
        ck(out==manti::cuda58::gpu_force(c.first,c.second));
        checks+=3*out.size();
    }
    for(I spacing:{8,32,128}){auto p=lattice(4096,spacing);auto out=gpu_grid_force(p,32);ck(out==manti::cuda58::cpu_reference(p,32));checks+=3*out.size();}
    std::cout<<"physical_gpu_cases="<<all.size()+3<<" force_components="<<checks<<'\n';
}

#include "fixtures.hpp"
#include "cuda_contact.hpp"
#include <iostream>
using namespace manti::cuda58;
using namespace manti::cuda58::test;
int main(){
    if(!gpu_available()){std::cout<<"SKIP: no CUDA device or compatible driver\n";return 77;}
    auto cases=fixtures();std::size_t checks=0;
    for(auto& c:cases){auto gpu=gpu_force(c.first,c.second);require(gpu==cpu_reference(c.first,c.second));conservation(gpu);checks+=3*gpu.size();}
    std::cout<<"physical_gpu_cases="<<cases.size()<<" force_components="<<checks<<'\n';
}

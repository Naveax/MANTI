#include "hybrid.hpp"
#include "../../cuda/v58/tests/fixtures.hpp"
#include <iostream>
#include <limits>
using namespace manti::hybrid65;
void ck(bool b){if(!b)throw std::runtime_error("V65 partition parity");}
int main(int argc,char**){
    bool physical=argc>1;if(physical&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    auto cases=manti::cuda58::test::fixtures();std::size_t checks=0,profiles=0;
    for(auto& c:cases){
        auto expected=manti::cuda58::cpu_reference(c.first,c.second);auto g=manti::cuda60::build_grid(c.first,c.second);
        for(unsigned share:{0u,1u,250u,500u,750u,999u,1000u}){
            auto p=partition(g,share);ck(p.cpu_count+p.gpu_count==c.first.size());
            if(!share)ck(!p.gpu_count);if(share==1000)ck(!p.cpu_count);
            auto a=host_range(g,c.second,0,p.cpu_count,1),b=host_range(g,c.second,p.cpu_count,c.first.size(),1);
            ck(merge(g,p,a,b)==expected);
            if(physical||!share){auto result=compute(c.first,c.second,share,2,true);ck(result.forces==expected);ck(result.total_ms>=0);ck(result.work.cpu_count==p.cpu_count);}
            checks+=3*c.first.size();++profiles;
        }
    }
    ck(adjust(500,10,2)==600);ck(adjust(500,2,10)==400);ck(adjust(500,10,9.5)==500);ck(adjust(100,1,10)==100);ck(adjust(900,10,1)==900);
    ck(adjust(0,10,1)==0);ck(adjust(500,0,1)==500);ck(adjust(500,std::numeric_limits<double>::quiet_NaN(),1)==500);
    if(!gpu_available())try{compute({{0,0,0}},1,500);throw std::logic_error("unavailable GPU accepted");}catch(const std::runtime_error&){}
    try{compute({},1,1001);throw std::logic_error("share accepted");}catch(const std::invalid_argument&){}
    std::cout<<"profiles="<<profiles<<" force_components="<<checks<<" physical="<<physical<<'\n';
}

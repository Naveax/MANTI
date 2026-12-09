#include "contact.hpp"
#include <iostream>
#include <random>
#include <set>
using namespace manti::runtime118;
void ck(bool b){if(!b)throw std::runtime_error("V118 stateful parity");}
int main(){
    std::mt19937_64 rng(1180101);std::size_t checks=0,rejects=0;
    std::set<std::string> ids;for(auto& route:routes())ck(ids.insert(route.id).second);
    ck(ids.size()==10&&ids.count("v115_indexed")&&ids.count("v115_adaptive")&&ids.count("v116_patched")&&ids.count("v116_adaptive"));
    for(unsigned n:{0u,1u,17u,257u}){
        Frame f{Points(n),64};for(auto& p:f.points)p={I(rng()%256)-128,I(rng()%256)-128,I(rng()%256)-128};
        std::vector<Call> calls;for(auto& route:routes())calls.push_back(route.factory());
        auto verify=[&](){auto expected=manti::cuda58::cpu_reference(f.points,f.radius);
            for(auto& call:calls){auto out=call(f);ck(out==expected);checks+=3*out.size();if(!out.empty())out[0]={1,2,3};}};
        verify();
        for(unsigned step=0;step<48;++step){
            if(n&&step%5)for(unsigned j=0;j<(step%7?1:n);++j)f.points[(step+j)%n].x=I(rng()%512)-256;
            if(step%13==0)f.radius=32+I(step);
            verify();
            if(step%11==0){auto bad=f;bad.radius=0;for(auto& call:calls){
                try{call(bad);throw std::logic_error("bad radius accepted");}catch(const std::invalid_argument&){++rejects;}
            }verify();}
        }
        f.points.push_back({0,0,0});verify();
    }
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<" routes="<<ids.size()<<"\n";
}

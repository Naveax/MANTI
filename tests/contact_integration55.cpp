#include "manti/manti.hpp"
#include <random>
#include <stdexcept>
#include <iostream>
void require(bool b){if(!b)throw std::runtime_error("compact integration");}
int main(){
 std::mt19937_64 g(551);unsigned frames=0;
 for(unsigned mode:{0u,1u,2u,3u})for(unsigned threads:{1u,4u})for(unsigned threshold:{0u,50u,101u}){
    manti::Config a{threads,1,threshold,8},b=a;b.use_avx2=mode&1;b.use_avx512=mode&2;b.use_compact=true;b.use_soa=true;
    manti::NativeContact ref(1,32,manti::Rational(1),a),candidate(1,32,manti::Rational(1),b);
    std::vector<manti::Point> p(96);for(auto& v:p)for(auto& x:v)x=static_cast<std::int64_t>(g()%65)-32;
    ref.reset(p);candidate.reset(p);require(candidate.coordinate_mirror_bits()==std::array<unsigned,3>{8,8,8});
    require(candidate.coordinate_mirror_bytes()==288);require(ref.native_force()==candidate.native_force());
    for(unsigned f=0;f<48;++f){
        std::vector<manti::NativeEdit> edits;unsigned count=f%3==0?96:f%3==1?1:24;
        for(unsigned i=0;i<count;++i){for(auto& x:p[i])x+=static_cast<std::int64_t>(g()%9)-4;edits.push_back({i,p[i]});}
        if(f==3||f==9||f==15){p[0][0]=f==3?128:f==9?32768:(std::int64_t(1)<<39);edits[0].p=p[0];}
        auto x=ref.update(edits),y=candidate.update(edits);
        require(x.candidates==y.candidates&&x.contacts==y.contacts&&x.moved==y.moved&&x.rebuilt==y.rebuilt);
        require(ref.native_force()==candidate.native_force()&&candidate.native_positions()==p);
        if(f==3)require(candidate.coordinate_mirror_bits()[0]==16);
        if(f==9)require(candidate.coordinate_mirror_bits()[0]==32);
        if(f==15)require(candidate.coordinate_mirror_bits()[0]==64);
        auto old=candidate.native_force();try{candidate.update({{0,{0,0,0}},{0,{1,2,3}}});throw std::runtime_error("duplicate accepted");}catch(const std::invalid_argument&){}require(candidate.native_force()==old);++frames;
    }
    candidate.reset(std::vector<manti::Point>(96));require(candidate.coordinate_mirror_bits()==std::array<unsigned,3>{8,8,8});
 }
 std::cout<<"frames="<<frames<<'\n';
}

#include "fixtures.hpp"
#include "manti/manti.hpp"
#include <iostream>
int main(){
    using namespace manti::cuda58;
    auto cases=test::fixtures();std::size_t checks=0;
    for(auto& c:cases){
        std::vector<manti::Point> p;for(auto v:c.first)p.push_back({v.x,v.y,v.z});
        manti::NativeContact e(1,c.second,manti::Rational(1));e.reset(p);
        auto expected=cpu_reference(c.first,c.second);const auto& f=e.native_force();
        test::require(f.size()==3*expected.size());
        for(std::size_t i=0;i<expected.size();++i){test::require(f[3*i]==expected[i].x&&f[3*i+1]==expected[i].y&&f[3*i+2]==expected[i].z);checks+=3;}
    }
    std::cout<<"native_grid_force_components="<<checks<<'\n';
}

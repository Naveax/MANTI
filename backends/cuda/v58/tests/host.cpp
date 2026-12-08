#include "fixtures.hpp"
#include <iostream>
using namespace manti::cuda58;
using namespace manti::cuda58::test;
// Directed oracle with different traversal and unsigned distance computation.
std::vector<Point> directed(const std::vector<Point>& p,I r){
    std::vector<Point> out(p.size());
    for(std::size_t i=0;i<p.size();++i)for(std::size_t j=0;j<p.size();++j){
        I d[3]{p[i].x-p[j].x,p[i].y-p[j].y,p[i].z-p[j].z};
        std::uint64_t sum=0;bool near=true;
        for(I x:d){auto a=static_cast<std::uint64_t>(x<0?-x:x);if(a>=static_cast<std::uint64_t>(r)){near=false;break;}sum+=a*a;}
        if(near&&sum<static_cast<std::uint64_t>(r*r)){I m=r*r-static_cast<I>(sum);add(out[i],{m*d[0],m*d[1],m*d[2]});}
    }
    return out;
}
int main(){
    auto cases=fixtures();std::size_t checks=0;
    for(auto& c:cases){auto out=cpu_reference(c.first,c.second);require(out==directed(c.first,c.second));conservation(out);checks+=3*out.size();}
    auto f=cpu_reference({{0,0,0},{1,0,0}},2);require(f==std::vector<Point>{{-3,0,0},{3,0,0}});
    unsigned rejects=0;for(I r:{I(0),I(-1),radius_limit+1})try{cpu_reference({},r);throw std::logic_error("radius accepted");}catch(const std::invalid_argument&){++rejects;}
    try{cpu_reference({{coordinate_limit+1,0,0}},1);throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
    try{cpu_reference({{0,0,0},{0,0,0}},radius_limit);throw std::logic_error("force bound accepted");}catch(const std::range_error&){++rejects;}
    std::cout<<"cases="<<cases.size()<<" force_components="<<checks<<" rejects="<<rejects<<'\n';
}

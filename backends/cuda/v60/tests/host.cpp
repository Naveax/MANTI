#include "fixtures.hpp"
#include <iostream>
using namespace manti::cuda60;
using namespace manti::cuda60::test;
int main(){
    ck(floor_div(-33,32)==-2&&floor_div(-32,32)==-1&&floor_div(-1,32)==-1&&floor_div(0,32)==0&&floor_div(32,32)==1);
    auto all=cases();std::uint64_t checks=0;
    for(const auto& c:all){
        auto out=host_grid_force(c.first,c.second);ck(out.force==manti::cuda58::cpu_reference(c.first,c.second));
        manti::cuda58::test::conservation(out.force);checks+=3*out.force.size();
        std::uint64_t exact_candidates=0;
        for(std::size_t i=0;i<c.first.size();++i)for(std::size_t j=0;j<c.first.size();++j)if(i!=j){
            auto a=key_of(c.first[i],c.second),b=key_of(c.first[j],c.second);
            if(a.x-b.x>=-1&&a.x-b.x<=1&&a.y-b.y>=-1&&a.y-b.y<=1&&a.z-b.z>=-1&&a.z-b.z<=1)++exact_candidates;
        }
        ck(out.candidate_visits==exact_candidates);
    }
    unsigned rejects=0;
    try{host_grid_force({},0);throw std::logic_error("radius accepted");}catch(const std::invalid_argument&){++rejects;}
    try{host_grid_force({{manti::cuda58::coordinate_limit+1,0,0}},1);throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
    try{host_grid_force({{0,0,0},{0,0,0}},manti::cuda58::radius_limit);throw std::logic_error("force bound accepted");}catch(const std::range_error&){++rejects;}
    std::cout<<"cases="<<all.size()<<" force_components="<<checks<<" rejects="<<rejects<<'\n';
    std::cout<<"n,spacing,cells,all_pairs_directed,grid_candidates\n";
    for(unsigned n:{1024u,4096u})for(I spacing:{8,16,32,128}){
        auto p=lattice(n,spacing);auto r=host_grid_force(p,32);
        ck(r.force==manti::cuda58::cpu_reference(p,32));
        ck(r.candidate_visits<=static_cast<std::uint64_t>(n)*(n-1));
        if(spacing==128)ck(r.candidate_visits==0);
        std::cout<<n<<','<<spacing<<','<<r.occupied_cells<<','<<static_cast<std::uint64_t>(n)*(n-1)<<','<<r.candidate_visits<<'\n';
    }
}

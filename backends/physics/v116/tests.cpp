#include "session.hpp"
#include <random>
#include <iostream>
using namespace manti::physics116;
void ck(bool b){if(!b)throw std::runtime_error("V116 parity");}
int main(){
    std::mt19937_64 rng(1150101);std::size_t checks=0,rejects=0,reused=0,reindexed=0;
    for(auto mode:{Mode::patched,Mode::rebuild_index,Mode::adaptive})for(unsigned n:{0u,1u,2u,17u,129u,513u}){
        Session s;Points p(n);I r=64;
        for(auto& x:p)x={I(rng()%512)-256,I(rng()%512)-256,I(rng()%512)-256};
        auto verify=[&](){auto v=s.update(p,r,mode);ck(v.force==manti::cuda58::cpu_reference(p,r));
            if(v.stats.dirty&&!v.stats.rebuilt){reused+=!v.stats.index_rebuilt;reindexed+=v.stats.index_rebuilt||v.stats.touched_cells>0;
                ck(v.stats.touched_cells<=2*v.stats.crossings);}
            ck(v.stats.old_visits<=std::uint64_t(p.size())*(p.size()?p.size()-1:0)/2);
            ck(v.stats.new_visits<=std::uint64_t(p.size())*(p.size()?p.size()-1:0)/2);
            checks+=3*p.size();return v;};
        ck(verify().stats.rebuilt);
        for(unsigned k=0;k<80;++k){
            if(n&&k%5!=0){unsigned d=k%11==0?n:1+unsigned(rng()%std::min(n,8u));
                for(unsigned j=0;j<d;++j){auto i=(k+j)%n;
                    if(k%3==0)p[i].x=I(rng()%2048)-1024;
                    else p[i].x+=1;
                }
            }
            auto v=verify();if(!v.force.empty())v.force[0]={1,2,3};
            auto same=verify();ck(same.stats.dirty==0&&!same.stats.index_rebuilt&&same.stats.old_visits==0&&same.stats.new_visits==0);
        }
        if(n){auto bad=p;bad[0].x=INT64_MAX;try{s.update(bad,r,mode);throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}}
        try{s.update(p,0,mode);throw std::logic_error("radius accepted");}catch(const std::invalid_argument&){++rejects;}
        ck(verify().stats.dirty==0);r=65;ck(verify().stats.rebuilt);
        p.push_back({0,0,0});ck(verify().stats.rebuilt);
    }
    Session boundary;Points p{{-65,0,0},{-64,0,0},{-1,0,0},{0,0,0},{63,0,0},{64,0,0}};
    ck(boundary.update(p,64).force==manti::cuda58::cpu_reference(p,64));
    p[0].x=-64;p[2].x=0;p[4].x=64;
    auto v=boundary.update(p,64,Mode::patched);ck(!v.stats.index_rebuilt&&v.stats.touched_cells>0&&v.force==manti::cuda58::cpu_reference(p,64));
    p[0].x=-63;v=boundary.update(p,64,Mode::patched);ck(!v.stats.index_rebuilt&&v.force==manti::cuda58::cpu_reference(p,64));
    // Simultaneous cell swaps, empty-bucket erasure and new-bucket creation.
    std::swap(p[0],p[5]);p[1].x=1024;p[2].x=-1024;
    v=boundary.update(p,64,Mode::patched);ck(v.force==manti::cuda58::cpu_reference(p,64)&&v.stats.touched_cells<=2*v.stats.crossings);
    p[1].x=0;p[2].x=0;
    ck(boundary.update(p,64,Mode::patched).force==manti::cuda58::cpu_reference(p,64));
    try{boundary.update(p,64,static_cast<Mode>(99));throw std::logic_error("mode accepted");}catch(const std::invalid_argument&){++rejects;}
    ck(reused>0&&reindexed>0);std::cout<<"checks="<<checks<<" rejects="<<rejects<<" reused="<<reused<<" reindexed="<<reindexed<<"\n";
}

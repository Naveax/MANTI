#include "session.hpp"
#include <random>
#include <iostream>
#include <gmpxx.h>
#include <string>
#include <array>
using namespace manti::physics154;
void ck(bool b){if(!b)throw std::runtime_error("V154 parity");}
// Independent arbitrary precision force oracle; not the production pair function.
Points oracle(const Points& p,I r){
    std::vector<std::array<mpz_class,3>> sums(p.size());
    auto z=[](I x){return mpz_class(std::to_string(x));};
    mpz_class rr=z(r)*z(r);
    for(std::size_t i=0;i<p.size();++i)for(std::size_t j=i+1;j<p.size();++j){
        std::array<mpz_class,3> d{z(p[i].x)-z(p[j].x),z(p[i].y)-z(p[j].y),z(p[i].z)-z(p[j].z)};
        mpz_class d2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
        if(d2>=rr)continue;
        for(unsigned a=0;a<3;++a){mpz_class v=(rr-d2)*d[a];sums[i][a]+=v;sums[j][a]-=v;}
    }
    Points out;for(auto& s:sums)out.push_back({std::stoll(s[0].get_str()),std::stoll(s[1].get_str()),std::stoll(s[2].get_str())});
    return out;
}
int main(){
    std::mt19937_64 rng(1150101);std::size_t checks=0,rejects=0,reused=0,reindexed=0;
    for(auto mode:{Mode::patched,Mode::rebuild_index,Mode::adaptive,Mode::rigid,Mode::coherent})for(unsigned n:{0u,1u,2u,17u,129u,513u}){
        Session s;Points p(n);I r=64;
        for(auto& x:p)x={I(rng()%512)-256,I(rng()%512)-256,I(rng()%512)-256};
        auto verify=[&](){auto v=s.update(p,r,mode);ck(v.force==manti::cuda58::cpu_reference(p,r));
            if(v.stats.dirty&&!v.stats.rebuilt){reused+=!v.stats.index_rebuilt;reindexed+=v.stats.index_rebuilt||v.stats.touched_cells>0;
                ck(v.stats.touched_cells<=2*v.stats.crossings);}
            ck(v.stats.old_visits+v.stats.old_cancelled<=std::uint64_t(p.size())*(p.size()?p.size()-1:0)/2);
            ck(v.stats.new_visits+v.stats.new_cancelled<=std::uint64_t(p.size())*(p.size()?p.size()-1:0)/2);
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
    std::uint64_t cancelled=0,rigid=0;
    for(I origin:{I(0),-(I(1)<<40)+4096,(I(1)<<40)-4096}){
        Points q;for(unsigned j=0;j<48;++j)q.push_back({origin+I(j%8)*7,origin+I(j/8)*7,origin});
        Session coherent,rigid_only,control;
        for(unsigned step=0;step<24;++step){
            if(step>0){
                for(unsigned j=0;j<q.size();++j){
                    if(step%6==1||step%6==2){q[j].x+=65;q[j].y-=63;q[j].z+=1;}
                    else if(step%6==3){if(j==0)q[j].x+=2;}
                    else if(step%6==4){if(j<24){q[j].x-=65;q[j].z+=1;}}
                    else if(step%6==5){if(j<24)q[j].y+=1;else q[j].y-=1;}
                }
            }
            const auto expected=oracle(q,64);
            auto a=coherent.update(q,64,Mode::coherent),b=rigid_only.update(q,64,Mode::rigid),c=control.update(q,64,Mode::patched);
            ck(a.force==expected&&b.force==expected&&c.force==expected);checks+=9*q.size();
            if(step%6==1||step%6==2){ck(a.stats.rigid_reused&&b.stats.rigid_reused&&!a.stats.rebuilt&&a.stats.old_visits==0&&a.stats.new_visits==0);++rigid;}
            if(step%6==3){ck(a.stats.rebuilt&&b.stats.rebuilt);}
            if(step%6==4||step%6==5){ck(a.stats.old_cancelled+a.stats.new_cancelled>0);cancelled+=a.stats.old_cancelled+a.stats.new_cancelled;}
            auto same=coherent.update(q,64,Mode::coherent);ck(same.force==expected&&same.stats.dirty==0);
            if(step%6==2){auto bad=q;bad[0].x=INT64_MAX;try{coherent.update(bad,64,Mode::coherent);throw std::logic_error("invalid coordinate accepted");}catch(const std::range_error&){++rejects;}}
        }
        ck(coherent.update(q,65,Mode::coherent).force==oracle(q,65));
        q.push_back({origin,origin,origin});ck(coherent.update(q,65,Mode::coherent).force==oracle(q,65));
    }
    ck(rigid>0&&cancelled>0);std::cout<<"rigid="<<rigid<<" cancelled="<<cancelled<<"\n";
    ck(reused>0&&reindexed>0);std::cout<<"checks="<<checks<<" rejects="<<rejects<<" reused="<<reused<<" reindexed="<<reindexed<<"\n";
}

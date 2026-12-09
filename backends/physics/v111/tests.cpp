#include "session.hpp"
#include <random>
#include <iostream>
using namespace manti::physics111;
void ck(bool x){if(!x)throw std::runtime_error("V111 parity");}
int main(){
    std::mt19937_64 rng(1110101);std::size_t checks=0,rejects=0;std::uint64_t pairs=0;
    for(auto mode:{Mode::delta,Mode::adaptive})for(unsigned n:{0u,1u,2u,17u,129u,513u}){
        Session s;Points p(n);I r=64;
        for(auto& x:p)x={I(rng()%512)-256,I(rng()%512)-256,I(rng()%512)-256};
        auto verify=[&](std::size_t d,bool same){
            auto v=s.update(p,r,mode);ck(v.force==manti::cuda58::cpu_reference(p,r));
            if(same){ck(v.stats.dirty==d);if(!v.stats.rebuilt)ck(v.stats.pairs==std::uint64_t(d)*(n-d)+std::uint64_t(d)*(d?d-1:0)/2);}
            checks+=3*p.size();pairs+=v.stats.pairs;
            return v;
        };
        ck(verify(n,false).stats.rebuilt);
        for(unsigned step=0;step<80;++step){
            auto before=p;
            unsigned d=n?step%7==0?n:step%7==1?0:1+rng()%std::min(n,8u):0;
            for(unsigned k=0;k<d;++k){auto i=(step+k)%n;p[i].x=I(rng()%1024)-512;p[i].y=I(rng()%1024)-512;}
            std::size_t actual=0;for(unsigned i=0;i<n;++i)actual+=before[i]!=p[i];
            auto out=verify(actual,true);
            if(!out.force.empty())out.force[0]={999,999,999};
            ck(verify(0,true).stats.pairs==0);
        }
        if(n){auto invalid=p;invalid[0].x=INT64_MAX;
            try{s.update(invalid,r,mode);throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
            ck(verify(0,true).stats.pairs==0);
        }
        try{s.update(p,0,mode);throw std::logic_error("radius accepted");}catch(const std::invalid_argument&){++rejects;}
        ck(verify(0,true).stats.pairs==0);
        r=65;ck(verify(n,false).stats.rebuilt);
        p.push_back({1,2,3});ck(verify(n+1,false).stats.rebuilt);
    }
    Session edge;Points p{{-(I(1)<<40),0,0},{(I(1)<<40),0,0},{(I(1)<<40)-1,0,0}};
    ck(edge.update(p,64).force==manti::cuda58::cpu_reference(p,64));p[0]=p[1];
    ck(edge.update(p,64,Mode::delta).force==manti::cuda58::cpu_reference(p,64));
    try{edge.update(p,64,static_cast<Mode>(99));throw std::logic_error("mode accepted");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<" delta_pairs="<<pairs<<"\n";
}

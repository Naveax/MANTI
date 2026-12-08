#pragma once
#include "../delta_force.hpp"
#include <random>
namespace manti::cuda61::test {
inline void ck(bool x){if(!x)throw std::runtime_error("incremental parity");}
inline std::vector<Point> scene(unsigned n,I spacing,std::mt19937_64& g){
    std::vector<Point> p(n);for(auto& x:p)x={(static_cast<I>(g()%65)-32)*spacing,(static_cast<I>(g()%65)-32)*spacing,(static_cast<I>(g()%65)-32)*spacing};return p;
}
inline std::vector<Edit> changes(const std::vector<Point>& p,unsigned frame,std::mt19937_64& g){
    auto n=p.size();std::size_t m=n?(frame%5==0?0:frame%5==1?1:frame%5==2?n/4:frame%5==3?n:n/2):0;
    std::vector<std::size_t> ids(n);for(std::size_t i=0;i<n;++i)ids[i]=i;std::shuffle(ids.begin(),ids.end(),g);
    std::vector<Edit> e;for(std::size_t i=0;i<m;++i){auto q=p[ids[i]];
        if(frame%7==0)q={-q.x,-q.y,-q.z};else if(frame%7==1)q={cuda58::coordinate_limit,0,0};else if(frame%7!=2){
            // Stay in the validated lattice even after an extreme-coordinate edit.
            q.x=std::max(-cuda58::coordinate_limit,std::min(cuda58::coordinate_limit,q.x+static_cast<I>(g()%65)-32));
        }
        e.push_back({ids[i],q});
    }return e;
}
}

#pragma once
#include "../v59/edits.hpp"
namespace manti::cuda61 {
using cuda58::I;using cuda58::Point;using cuda59::Edit;
#if defined(__CUDACC__)
#define MANTI_DELTA_HD __host__ __device__
#else
#define MANTI_DELTA_HD
#endif
MANTI_DELTA_HD inline bool edited(const Edit* edits,std::size_t m,std::size_t i) noexcept {
    std::size_t lo=0,hi=m;while(lo<hi){auto mid=lo+(hi-lo)/2;if(edits[mid].id<i)lo=mid+1;else hi=mid;}
    return lo<m&&edits[lo].id==i;
}
// All arrays satisfy the validated V58 lattice bound. Edits are unique and sorted.
// positions contains NEW coordinates; old[k] contains the previous edited coordinate.
MANTI_DELTA_HD inline Point delta_force(const Point* positions,std::size_t n,std::size_t i,
    Point previous,const Edit* edits,const Point* old,std::size_t m,I r) noexcept {
    const Point own=positions[i];
    if(edited(edits,m,i)){
        Point sum{};for(std::size_t j=0;j<n;++j)if(i!=j)cuda58::add(sum,cuda58::contribution(own,positions[j],r));
        return sum;
    }
    Point sum=previous;
    for(std::size_t k=0;k<m;++k){
        const auto before=cuda58::contribution(own,old[k],r);
        const auto after=cuda58::contribution(own,edits[k].point,r);
        cuda58::add(sum,{-before.x,-before.y,-before.z});
        cuda58::add(sum,after);
    }
    return sum;
}
#undef MANTI_DELTA_HD
// Model mirrors device sequence; input state assumed previously validated and exact.
inline void host_delta(std::vector<Point>& positions,std::vector<Point>& forces,I r,const std::vector<Edit>& changes){
    cuda58::validate(positions,r);if(forces.size()!=positions.size())throw std::invalid_argument("force size");
    auto edits=cuda59::validated_edits(positions.size(),changes);
    std::vector<Point> old;old.reserve(edits.size());
    for(auto e:edits)old.push_back(positions[e.id]);
    for(auto e:edits)positions[e.id]=e.point;
    for(std::size_t i=0;i<positions.size();++i)forces[i]=delta_force(positions.data(),positions.size(),i,forces[i],edits.data(),old.data(),edits.size(),r);
}
}

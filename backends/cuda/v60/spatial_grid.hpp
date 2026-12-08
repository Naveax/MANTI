#pragma once
#include "../v58/exact_contact.hpp"
#include <algorithm>
#include <type_traits>
namespace manti::cuda60 {
using cuda58::I;using cuda58::Point;
struct Key {I x,y,z;};
struct Entry {Point point;std::uint64_t id;};
struct Cell {Key key;std::uint64_t begin,end;};
static_assert(std::is_trivially_copyable<Entry>::value&&std::is_trivially_copyable<Cell>::value,"device transfer layout");
struct Grid {std::vector<Entry> entries;std::vector<Cell> cells;};
#if defined(__CUDACC__)
#define MANTI_GRID_HD __host__ __device__
#else
#define MANTI_GRID_HD
#endif
MANTI_GRID_HD inline I floor_div(I x,I r) noexcept {return x/r-(x%r<0);}
MANTI_GRID_HD inline Key key_of(Point p,I r) noexcept{return {floor_div(p.x,r),floor_div(p.y,r),floor_div(p.z,r)};}
MANTI_GRID_HD inline bool less(Key a,Key b) noexcept{
    return a.x!=b.x?a.x<b.x:a.y!=b.y?a.y<b.y:a.z<b.z;
}
MANTI_GRID_HD inline bool equal(Key a,Key b) noexcept{return a.x==b.x&&a.y==b.y&&a.z==b.z;}
MANTI_GRID_HD inline std::uint64_t lookup(const Cell* cells,std::uint64_t count,Key target) noexcept{
    std::uint64_t lo=0,hi=count;
    while(lo<hi){auto mid=lo+(hi-lo)/2;if(less(cells[mid].key,target))lo=mid+1;else hi=mid;}
    return lo<count&&equal(cells[lo].key,target)?lo:count;
}
MANTI_GRID_HD inline Point force_at(const Entry* entries,const Cell* cells,std::uint64_t count,std::uint64_t i,I r,std::uint64_t* visits=nullptr) noexcept{
    const auto own=entries[i];const auto k=key_of(own.point,r);Point sum{};std::uint64_t n=0;
    for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
        auto pos=lookup(cells,count,{k.x+x,k.y+y,k.z+z});
        if(pos==count)continue;
        for(auto j=cells[pos].begin;j<cells[pos].end;++j){
            if(j==i)continue;
            ++n;cuda58::add(sum,cuda58::contribution(own.point,entries[j].point,r));
        }
    }
    if(visits)*visits=n;
    return sum;
}
#undef MANTI_GRID_HD
// Host sorting is O(N log N); no pair list is materialized. Cell ranges are immutable.
inline Grid build_grid(const std::vector<Point>& points,I r){
    cuda58::validate(points,r);
    Grid g;g.entries.reserve(points.size());
    for(std::size_t i=0;i<points.size();++i)g.entries.push_back({points[i],static_cast<std::uint64_t>(i)});
    std::sort(g.entries.begin(),g.entries.end(),[r](const Entry& a,const Entry& b){
        auto x=key_of(a.point,r),y=key_of(b.point,r);return equal(x,y)?a.id<b.id:less(x,y);
    });
    for(std::size_t i=0;i<g.entries.size();){
        auto k=key_of(g.entries[i].point,r);auto end=i+1;
        while(end<g.entries.size()&&equal(k,key_of(g.entries[end].point,r)))++end;
        g.cells.push_back({k,static_cast<std::uint64_t>(i),static_cast<std::uint64_t>(end)});i=end;
    }
    return g;
}
struct HostResult {std::vector<Point> force;std::uint64_t candidate_visits=0;std::size_t occupied_cells=0;};
inline HostResult host_grid_force(const std::vector<Point>& points,I r){
    auto g=build_grid(points,r);HostResult out;out.force.resize(points.size());out.occupied_cells=g.cells.size();
    for(std::size_t i=0;i<g.entries.size();++i){
        std::uint64_t visits=0;out.force[g.entries[i].id]=force_at(g.entries.data(),g.cells.data(),g.cells.size(),i,r,&visits);
        if(visits>std::numeric_limits<std::uint64_t>::max()-out.candidate_visits)throw std::overflow_error("candidate count");
        out.candidate_visits+=visits;
    }
    return out;
}
}

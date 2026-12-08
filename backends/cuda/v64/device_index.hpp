#pragma once
#include "../v60/spatial_grid.hpp"
#include "../v59/edits.hpp"
namespace manti::cuda64 {
using cuda58::I;using cuda58::Point;using cuda59::Edit;using cuda60::Key;
struct Index {Key key;std::uint64_t id;};
static_assert(std::is_trivially_copyable<Index>::value,"index layout");
#if defined(__CUDACC__)
#define MANTI64_HD __host__ __device__
#else
#define MANTI64_HD
#endif
struct Order {
    MANTI64_HD bool operator()(Index a,Index b)const noexcept {
        return cuda60::equal(a.key,b.key)?a.id<b.id:cuda60::less(a.key,b.key);
    }
};
MANTI64_HD inline std::uint64_t lower(const Index* index,std::uint64_t n,Key key)noexcept{
    std::uint64_t lo=0,hi=n;while(lo<hi){auto mid=lo+(hi-lo)/2;if(cuda60::less(index[mid].key,key))lo=mid+1;else hi=mid;}return lo;
}
MANTI64_HD inline std::uint64_t upper(const Index* index,std::uint64_t n,Key key)noexcept{
    std::uint64_t lo=0,hi=n;while(lo<hi){auto mid=lo+(hi-lo)/2;if(!cuda60::less(key,index[mid].key))lo=mid+1;else hi=mid;}return lo;
}
MANTI64_HD inline Point force(const Point* p,const Index* index,std::uint64_t n,std::uint64_t i,I r)noexcept{
    auto own=p[i];auto k=cuda60::key_of(own,r);Point sum{};
    for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
        Key target{k.x+x,k.y+y,k.z+z};auto a=lower(index,n,target),b=upper(index,n,target);
        for(auto j=a;j<b;++j)if(index[j].id!=i)cuda58::add(sum,cuda58::contribution(own,p[index[j].id],r));
    }return sum;
}
#undef MANTI64_HD
inline std::vector<Index> host_index(const std::vector<Point>& p,I r){
    cuda58::validate(p,r);std::vector<Index> out(p.size());
    for(std::size_t i=0;i<p.size();++i)out[i]={cuda60::key_of(p[i],r),i};
    std::sort(out.begin(),out.end(),Order{});return out;
}
inline void mark(const std::vector<Index>& index,Point p,I r,std::vector<unsigned>& flags){
    auto k=cuda60::key_of(p,r);
    for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
        Key key{k.x+x,k.y+y,k.z+z};
        for(auto j=lower(index.data(),index.size(),key),b=upper(index.data(),index.size(),key);j<b;++j)flags[index[j].id]=1;
    }
}
// CPU model of device phases. Existing exact forces required.
inline std::size_t host_update(std::vector<Point>& p,std::vector<Point>& f,I r,const std::vector<Edit>& changes,bool full=false){
    if(p.size()!=f.size())throw std::invalid_argument("force size");
    auto edits=cuda59::validated_edits(p.size(),changes);if(edits.empty())return 0;
    auto old=host_index(p,r);auto next=p;std::vector<unsigned> flags(p.size(),full?1:0);
    for(auto e:edits){flags[e.id]=1;if(!full)mark(old,p[e.id],r,flags);next[e.id]=e.point;}
    auto index=host_index(next,r);
    if(!full)for(auto e:edits)mark(index,e.point,r,flags);
    std::size_t count=0;for(std::size_t i=0;i<p.size();++i)if(flags[i]){f[i]=force(next.data(),index.data(),index.size(),i,r);++count;}
    p=std::move(next);return count;
}
}

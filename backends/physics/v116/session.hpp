#pragma once
#include "../v111/session.hpp"
#include <map>
#include <memory>
namespace manti::physics116 {
using physics111::I;using physics111::Point;using physics111::Points;
using Key=physics92::Key;
using Members=std::vector<std::size_t>;
struct Less{bool operator()(Key a,Key b)const noexcept{return cuda60::less(a,b);}};
using Index=std::map<Key,Members,Less>;
enum class Mode{patched,rebuild_index,adaptive};
struct Stats{
    std::size_t dirty=0,touched_cells=0,crossings=0;
    std::uint64_t old_visits=0,new_visits=0;
    bool rebuilt=false,index_rebuilt=false;
};
struct Result{Points force;Stats stats;};
inline std::unique_ptr<Index> index(const Points& p,I r){
    auto out=std::make_unique<Index>();
    for(std::size_t i=0;i<p.size();++i)(*out)[cuda60::key_of(p[i],r)].push_back(i);
    return out;
}
inline Members& stage(Index& patch,const Index& current,Key key){
    auto i=patch.find(key);if(i!=patch.end())return i->second;
    auto src=current.find(key);
    return patch.emplace(key,src==current.end()?Members{}:src->second).first->second;
}
inline const Members* lookup(const Index& base,const Index* patch,Key k)noexcept{
    if(patch){auto it=patch->find(k);if(it!=patch->end())return &it->second;}
    auto it=base.find(k);return it==base.end()?nullptr:&it->second;
}
inline std::uint64_t apply(Points& force,const Points& p,I r,const Index& grid,const Index* patch,
    const std::vector<std::size_t>& dirty,const std::vector<unsigned char>& changed,bool subtract){
    std::uint64_t visits=0;
    for(auto i:dirty){
        auto k=cuda60::key_of(p[i],r);
        for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
            auto members=lookup(grid,patch,{k.x+x,k.y+y,k.z+z});
            if(!members)continue;
            for(auto j:*members){
                if(i==j||(changed[j]&&j<i))continue;
                auto f=cuda58::contribution(p[i],p[j],r);if(subtract)f={-f.x,-f.y,-f.z};
                cuda58::add(force[i],f);cuda58::add(force[j],{-f.x,-f.y,-f.z});++visits;
            }
        }
    }return visits;
}
// All allocations and validation precede commit. Node handles transfer
// ownership between equal default allocators without allocating. The
// comparator is noexcept; key uniqueness follows erase-before-insert.
inline void publish(Index& current,Index& patch)noexcept{
    while(!patch.empty()){
        auto node=patch.extract(patch.begin());
        auto prior=current.find(node.key());
        if(prior!=current.end())current.erase(prior);
        if(!node.mapped().empty())current.insert(std::move(node));
    }
}
class Session{
    Points points_,force_;I radius_=0;std::unique_ptr<Index> index_;
public:
    Result update(const Points& p,I r,Mode mode=Mode::adaptive){
        cuda58::validate(p,r);
        if(mode!=Mode::patched&&mode!=Mode::rebuild_index&&mode!=Mode::adaptive)throw std::invalid_argument("patch mode");
        if(p.size()>UINT32_MAX)throw std::range_error("pair accounting");
        const auto n=p.size();Result out;std::unique_ptr<Index> fresh;Index patch;
        auto full=[&](){out.force=physics105::compute(p,r).force;fresh=index(p,r);
            out.stats.rebuilt=true;out.stats.index_rebuilt=true;};
        if(!index_||radius_!=r||points_.size()!=n){out.stats.dirty=n;full();}
        else{
            std::vector<unsigned char> changed(n,0);std::vector<std::size_t> dirty,crossing;
            for(std::size_t i=0;i<n;++i)if(p[i]!=points_[i]){
                changed[i]=1;dirty.push_back(i);
                if(!cuda60::equal(cuda60::key_of(p[i],r),cuda60::key_of(points_[i],r)))crossing.push_back(i);
            }
            out.stats.dirty=dirty.size();out.stats.crossings=crossing.size();
            if(dirty.empty()){out.force=force_;return out;}
            if(mode==Mode::adaptive&&dirty.size()>std::max<std::size_t>(1,n/16))full();
            else{
                if(!crossing.empty()&&mode==Mode::rebuild_index){fresh=index(p,r);out.stats.index_rebuilt=true;}
                else{
                    // First remove all migrating IDs, then add them to final
                    // destination buckets. Supports simultaneous swaps/cycles.
                    for(auto i:crossing){
                        auto& v=stage(patch,*index_,cuda60::key_of(points_[i],r));
                        auto it=std::find(v.begin(),v.end(),i);
                        if(it==v.end())throw std::logic_error("missing cell member");
                        *it=v.back();v.pop_back();
                    }
                    for(auto i:crossing)stage(patch,*index_,cuda60::key_of(p[i],r)).push_back(i);
                    out.stats.touched_cells=patch.size();
                }
                out.force=force_;
                out.stats.old_visits=apply(out.force,points_,r,*index_,nullptr,dirty,changed,true);
                out.stats.new_visits=apply(out.force,p,r,fresh?*fresh:*index_,fresh?nullptr:&patch,dirty,changed,false);
            }
        }
        Points next_points=p,next_force=out.force;
        if(fresh)index_.swap(fresh);else publish(*index_,patch);
        points_.swap(next_points);force_.swap(next_force);radius_=r;
        return out;
    }
};
}

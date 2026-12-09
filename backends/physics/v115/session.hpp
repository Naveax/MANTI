#pragma once
#include "../v111/session.hpp"
#include <memory>
namespace manti::physics115 {
using physics111::I;using physics111::Point;using physics111::Points;
using Key=physics92::Key;
using Index=std::unordered_map<Key,std::vector<std::size_t>,physics92::Hash,physics92::Equal>;
enum class Mode{indexed,adaptive};
struct Stats{std::size_t dirty=0;std::uint64_t old_visits=0,new_visits=0;bool rebuilt=false,index_rebuilt=false;};
struct Result{Points force;Stats stats;};
inline std::unique_ptr<Index> index(const Points& p,I r){
    auto out=std::make_unique<Index>();out->reserve(p.size());
    for(std::size_t i=0;i<p.size();++i)(*out)[cuda60::key_of(p[i],r)].push_back(i);
    return out;
}
// Only cells of width r adjacent to the changed endpoint can contribute.
// Each unordered pair touching a dirty endpoint is owned by its lowest
// dirty endpoint; evaluate old and new neighborhoods independently.
inline std::uint64_t apply(Points& force,const Points& p,I r,const Index& grid,
    const std::vector<std::size_t>& dirty,const std::vector<unsigned char>& changed,bool subtract){
    std::uint64_t visits=0;
    for(auto i:dirty){
        auto k=cuda60::key_of(p[i],r);
        for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
            auto it=grid.find({k.x+x,k.y+y,k.z+z});
            if(it==grid.end())continue;
            for(auto j:it->second){
                if(i==j||(changed[j]&&j<i))continue;
                auto f=cuda58::contribution(p[i],p[j],r);
                if(subtract)f={-f.x,-f.y,-f.z};
                cuda58::add(force[i],f);cuda58::add(force[j],{-f.x,-f.y,-f.z});
                ++visits;
            }
        }
    }
    return visits;
}
// Single caller. All retained state is owned. A new index is allocated only
// when membership changes; coordinate-only edits within cells reuse it.
class Session{
    Points points_,force_;I radius_=0;std::unique_ptr<Index> index_;
public:
    Result update(const Points& p,I r,Mode mode=Mode::adaptive){
        cuda58::validate(p,r);
        if(mode!=Mode::indexed&&mode!=Mode::adaptive)throw std::invalid_argument("indexed mode");
        if(p.size()>UINT32_MAX)throw std::range_error("pair accounting");
        const auto n=p.size();Result out;std::unique_ptr<Index> fresh;
        auto full=[&](){
            out.force=physics105::compute(p,r).force;fresh=index(p,r);
            out.stats.rebuilt=true;out.stats.index_rebuilt=true;
        };
        if(!index_||radius_!=r||points_.size()!=n){out.stats.dirty=n;full();}
        else{
            std::vector<unsigned char> changed(n,0);std::vector<std::size_t> dirty;
            bool moved_cell=false;
            for(std::size_t i=0;i<n;++i)if(p[i]!=points_[i]){
                changed[i]=1;dirty.push_back(i);
                if(!cuda60::equal(cuda60::key_of(p[i],r),cuda60::key_of(points_[i],r)))moved_cell=true;
            }
            out.stats.dirty=dirty.size();
            if(dirty.empty()){out.force=force_;return out;}
            if(mode==Mode::adaptive&&dirty.size()>std::max<std::size_t>(1,n/16))full();
            else{
                if(moved_cell){fresh=index(p,r);out.stats.index_rebuilt=true;}
                out.force=force_;
                // Subtract every old affected edge before adding new edges.
                // Any partial force is a subset of valid old or new edges,
                // bounded by the original N*4R^3 contract.
                out.stats.old_visits=apply(out.force,points_,r,*index_,dirty,changed,true);
                out.stats.new_visits=apply(out.force,p,r,fresh?*fresh:*index_,dirty,changed,false);
            }
        }
        Points next_points=p,next_force=out.force;
        points_.swap(next_points);force_.swap(next_force);
        if(fresh)index_.swap(fresh);radius_=r;return out;
    }
};
}

#pragma once
#include "../v60/spatial_grid.hpp"
#include "../v59/edits.hpp"
#include <utility>
namespace manti::cuda62 {
using cuda58::I;using cuda58::Point;using cuda59::Edit;
using cuda60::Grid;using cuda60::Entry;using cuda60::Cell;
struct Plan {
    std::vector<Point> positions;
    Grid grid;
    std::vector<std::uint64_t> tasks; // indices into NEW sorted entries
    std::size_t moved=0;
};
inline void mark_neighbors(const Grid& g,Point p,I r,std::vector<unsigned char>& marked){
    const auto k=cuda60::key_of(p,r);
    for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
        auto c=cuda60::lookup(g.cells.data(),g.cells.size(),{k.x+x,k.y+y,k.z+z});
        if(c==g.cells.size())continue;
        for(auto j=g.cells[c].begin;j<g.cells[c].end;++j)marked[g.entries[j].id]=1;
    }
}
// Internal old grid must correspond exactly to the validated previous positions and radius.
inline Plan make_plan(const std::vector<Point>& previous,const Grid& old_grid,I r,const std::vector<Edit>& changes,bool full=false){
    auto edits=cuda59::validated_edits(previous.size(),changes);
    edits.erase(std::remove_if(edits.begin(),edits.end(),[&](const Edit& e){return e.point==previous[e.id];}),edits.end());
    Plan p;p.moved=edits.size();
    if(edits.empty())return p;
    p.positions=previous;for(auto e:edits)p.positions[e.id]=e.point;
    p.grid=cuda60::build_grid(p.positions,r);
    std::vector<unsigned char> marked(previous.size(),full?1:0);
    if(!full)for(auto e:edits){
        marked[e.id]=1;
        mark_neighbors(old_grid,previous[e.id],r,marked);
        mark_neighbors(p.grid,e.point,r,marked);
    }
    for(std::size_t i=0;i<p.grid.entries.size();++i)if(marked[p.grid.entries[i].id])p.tasks.push_back(i);
    return p;
}
struct StepStats {std::size_t moved=0,recomputed=0;std::uint64_t candidate_visits=0;};
class HostContact {
    std::vector<Point> positions_,forces_;
    Grid grid_;I radius_=0;bool valid_=false;
public:
    void reset(const std::vector<Point>& p,I r){
        auto next=cuda60::build_grid(p,r);auto pos=p;std::vector<Point> f(p.size());
        for(std::size_t i=0;i<next.entries.size();++i)f[next.entries[i].id]=cuda60::force_at(next.entries.data(),next.cells.data(),next.cells.size(),i,r);
        positions_=std::move(pos);grid_=std::move(next);forces_=std::move(f);radius_=r;valid_=true;
    }
    StepStats update(const std::vector<Edit>& changes,bool full=false){
        if(!valid_)throw std::logic_error("reset required");
        auto p=make_plan(positions_,grid_,radius_,changes,full);StepStats s{p.moved,p.tasks.size(),0};
        if(!p.moved)return s;
        // Under existing lattice bounds, force arithmetic fits. Candidate counter saturates.
        for(auto i:p.tasks){
            std::uint64_t v=0;forces_[p.grid.entries[i].id]=cuda60::force_at(p.grid.entries.data(),p.grid.cells.data(),p.grid.cells.size(),i,radius_,&v);
            s.candidate_visits=v>std::numeric_limits<std::uint64_t>::max()-s.candidate_visits?std::numeric_limits<std::uint64_t>::max():s.candidate_visits+v;
        }
        positions_=std::move(p.positions);grid_=std::move(p.grid);return s;
    }
    const std::vector<Point>& force()const{if(!valid_)throw std::logic_error("reset required");return forces_;}
};
}

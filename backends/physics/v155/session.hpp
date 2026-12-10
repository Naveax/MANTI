#pragma once
#include "../v154/session.hpp"
namespace manti::physics155 {
using physics154::I;using physics154::Point;using physics154::Points;
using physics154::Index;using physics154::stage;using physics154::publish;
using physics154::index;using physics154::apply;using physics154::displacement;
enum class Mode{frame,fixed};
struct Stats:physics154::Stats{
    std::size_t frame_matches=0;
    bool frame_shifted=false,rebased=false;
};
struct Result{Points force;Stats stats;};
// Single caller. Local coordinates and world inputs are separately bounded
// by +/-2^40; offset is at most +/-2^41, subtraction at most +/-3*2^40.
// Relative vectors are invariant under an identical offset for all points.
// Grid and force snapshot always describe local coordinates, never world cells.
class Session{
    Points points_,force_;Point offset_{};I radius_=0;std::unique_ptr<Index> grid_;
    static bool local_valid(Point p)noexcept{
        constexpr I lim=cuda58::coordinate_limit;
        return p.x>=-lim&&p.x<=lim&&p.y>=-lim&&p.y<=lim&&p.z>=-lim&&p.z<=lim;
    }
public:
    Result update(const Points& p,I r,Mode mode=Mode::frame){
        cuda58::validate(p,r);
        if(mode!=Mode::frame&&mode!=Mode::fixed)throw std::invalid_argument("frame mode");
        if(p.size()>UINT32_MAX)throw std::range_error("pair accounting");
        const auto n=p.size();
        Result out;Index patch;std::unique_ptr<Index> fresh;
        Point chosen{};
        Points normalized;
        const Points* local=&p;
        bool full=!grid_||radius_!=r||points_.size()!=n;
        if(!full&&mode==Mode::frame&&n){
            // A deterministic candidate, not a correctness assumption.
            // Even if the midpoint is an outlier, fallback retains exactness.
            const Point candidate=displacement(p[n/2],points_[n/2]);
            std::size_t matches=0;
            for(std::size_t i=0;i<n;++i)matches+=displacement(p[i],points_[i])==candidate;
            out.stats.frame_matches=matches;
            if(matches==n){
                out.force=force_; // allocation before state commit
                out.stats.frame_shifted=candidate!=offset_;
                out.stats.rigid_reused=out.stats.frame_shifted;
                offset_=candidate;
                return out;
            }
            chosen=matches>=n-n/16?candidate:offset_;
        }
        if(!full&&chosen!=Point{}){
            normalized.reserve(n);
            for(auto x:p){
                auto y=displacement(x,chosen);
                if(!local_valid(y)){full=true;out.stats.rebased=true;chosen={};break;}
                normalized.push_back(y);
            }
            if(!full)local=&normalized;
        }
        out.stats.frame_shifted=chosen!=offset_;
        if(full){
            // Coordinate-frame escape, radius/shape change, cold start:
            // build exact world snapshot and publish zero offset only on success.
            chosen={};local=&p;out.stats.dirty=n;
            out.stats.frame_shifted=offset_!=Point{};
            out.force=physics105::compute(p,r).force;fresh=index(p,r);
            out.stats.rebuilt=true;out.stats.index_rebuilt=true;
        }else{
            const auto& q=*local;
            std::vector<unsigned char> changed(n,0);
            std::vector<std::size_t> dirty,crossing;
            for(std::size_t i=0;i<n;++i)if(q[i]!=points_[i]){
                changed[i]=1;dirty.push_back(i);
                if(!cuda60::equal(cuda60::key_of(q[i],r),cuda60::key_of(points_[i],r)))crossing.push_back(i);
            }
            out.stats.dirty=dirty.size();out.stats.crossings=crossing.size();
            out.force=force_;
            if(dirty.empty()){offset_=chosen;return out;}
            for(auto i:crossing){
                auto& v=stage(patch,*grid_,cuda60::key_of(points_[i],r));
                auto it=std::find(v.begin(),v.end(),i);
                if(it==v.end())throw std::logic_error("missing cell member");
                *it=v.back();v.pop_back();
            }
            for(auto i:crossing)stage(patch,*grid_,cuda60::key_of(q[i],r)).push_back(i);
            out.stats.touched_cells=patch.size();
            Points delta;
            const bool cancel=dirty.size()>1;
            if(cancel){delta.resize(n);for(auto i:dirty)delta[i]=displacement(q[i],points_[i]);}
            const auto old=cancel?apply<true>(out.force,points_,r,*grid_,nullptr,dirty,changed,true,delta):apply<false>(out.force,points_,r,*grid_,nullptr,dirty,changed,true,delta);
            const auto now=cancel?apply<true>(out.force,q,r,*grid_,&patch,dirty,changed,false,delta):apply<false>(out.force,q,r,*grid_,&patch,dirty,changed,false,delta);
            out.stats.old_visits=old.evaluated;out.stats.new_visits=now.evaluated;
            out.stats.old_cancelled=old.cancelled;out.stats.new_cancelled=now.cancelled;
        }
        // No member mutations before all potentially throwing allocations.
        Points next_points=*local,next_force=out.force;
        if(fresh)grid_.swap(fresh);else publish(*grid_,patch);
        points_.swap(next_points);force_.swap(next_force);radius_=r;offset_=chosen;
        return out;
    }
};
}

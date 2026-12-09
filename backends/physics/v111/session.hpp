#pragma once
#include "../v105/contact.hpp"
namespace manti::physics111 {
using physics92::I;using physics92::Point;using physics92::Points;
enum class Mode{delta,adaptive};
struct Stats{std::size_t dirty=0;std::uint64_t pairs=0;bool rebuilt=false;};
struct Result{Points force;Stats stats;};
// Single caller. Own previous coordinates and exact force snapshot.
// Every input is validated and compared, never trust caller dirty metadata.
class Session{
    Points points_,force_;I radius_=0;bool initialized_=false;
    static void change(Point& a,Point& b,Point old,Point now)noexcept{
        // Each delta magnitude <=2R^3. Even arbitrary old/new mixtures
        // across a particle's N-1 edges fit the original N*4R^3 bound.
        Point d{now.x-old.x,now.y-old.y,now.z-old.z};
        cuda58::add(a,d);cuda58::add(b,{-d.x,-d.y,-d.z});
    }
public:
    Result update(const Points& p,I r,Mode mode=Mode::adaptive){
        cuda58::validate(p,r);
        if(mode!=Mode::delta&&mode!=Mode::adaptive)throw std::invalid_argument("incremental mode");
        if(p.size()>UINT32_MAX)throw std::range_error("pair accounting");
        const auto n=p.size();Result result;
        auto rebuild=[&]{
            result.force=physics105::compute(p,r).force;
            result.stats.rebuilt=true;
        };
        if(!initialized_||radius_!=r||points_.size()!=n){
            result.stats.dirty=n;rebuild();
        }else{
            std::vector<std::size_t> dirty;std::vector<unsigned char> changed(n,0);
            for(std::size_t i=0;i<n;++i)if(p[i]!=points_[i]){dirty.push_back(i);changed[i]=1;}
            result.stats.dirty=dirty.size();
            // Conservative uncalibrated cutoff; explicit delta remains available.
            if(mode==Mode::adaptive&&dirty.size()>std::max<std::size_t>(1,n/16))rebuild();
            else if(dirty.empty()){
                // Returned output is a copy, not an alias of retained state.
                result.force=force_;return result;
            }else{
                result.force=force_;
                for(auto i:dirty)for(std::size_t j=0;j<n;++j){
                    // Exactly once for every pair touching a changed endpoint.
                    if(i==j||(changed[j]&&j<i))continue;
                    auto old=cuda58::contribution(points_[i],points_[j],r);
                    auto now=cuda58::contribution(p[i],p[j],r);
                    change(result.force[i],result.force[j],old,now);
                    ++result.stats.pairs;
                }
            }
        }
        // Strong exception guarantee: allocate both snapshots before commit.
        // swap and scalar assignment do not throw; returned result is independent.
        Points next_points=p,next_force=result.force;
        points_.swap(next_points);force_.swap(next_force);radius_=r;initialized_=true;
        return result;
    }
};
}

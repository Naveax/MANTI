#pragma once
#include "../../cuda/v60/spatial_grid.hpp"
#include <array>
#include <unordered_map>
#include <numeric>
#if !defined(__SIZEOF_INT128__)
#error "V92 requires int128"
#endif
namespace manti::physics92 {
using cuda58::Point;using cuda58::I;using Points=std::vector<Point>;using W=__int128;
enum class Route {all_pairs,sweep,grid,aggregate,adaptive};
struct Stats {Route actual=Route::all_pairs;std::uint64_t pairs=0,aggregated_pairs=0,moment_evaluations=0;unsigned axis=0;};
struct Result {Points force;Stats stats;};
inline I axis(Point p,unsigned a){return a==0?p.x:a==1?p.y:p.z;}
inline std::uint64_t pairs(std::size_t n){return static_cast<std::uint64_t>(n)*(n-1)/2;}
inline void add_pair(Points& out,const Points& p,std::size_t i,std::size_t j,I r){
    auto f=cuda58::contribution(p[i],p[j],r);cuda58::add(out[i],f);cuda58::add(out[j],{-f.x,-f.y,-f.z});
}
struct Bounds {Point lo{},hi{};};
inline void extend(Bounds& b,Point p){
    b.lo={std::min(b.lo.x,p.x),std::min(b.lo.y,p.y),std::min(b.lo.z,p.z)};
    b.hi={std::max(b.hi.x,p.x),std::max(b.hi.y,p.y),std::max(b.hi.z,p.z)};
}
inline Bounds bounds(const Points& p){Bounds b;if(!p.empty()){b.lo=b.hi=p.front();for(auto x:p)extend(b,x);}return b;}
inline unsigned sweep_axis(const Bounds& b){
    I span[]={b.hi.x-b.lo.x,b.hi.y-b.lo.y,b.hi.z-b.lo.z};
    return static_cast<unsigned>(std::max_element(span,span+3)-span);
}
inline Result sweep(const Points& p,I r){
    cuda58::validate(p,r);Result out;out.stats.actual=Route::sweep;out.stats.axis=sweep_axis(bounds(p));out.force.resize(p.size());
    auto a=out.stats.axis;std::vector<std::size_t> ids(p.size());std::iota(ids.begin(),ids.end(),0);
    std::sort(ids.begin(),ids.end(),[&](auto i,auto j){return axis(p[i],a)<axis(p[j],a);});
    for(std::size_t i=0;i<ids.size();++i)for(std::size_t j=i+1;j<ids.size();++j){
        if(axis(p[ids[j]],a)-axis(p[ids[i]],a)>=r)break;
        ++out.stats.pairs;add_pair(out.force,p,ids[i],ids[j],r);
    }return out;
}
struct Moment {
    W count=0,s[3]{},q[3][3]{},norm=0,t[3]{};
    void add(Point p,Point origin){
        W x[]={W(p.x)-origin.x,W(p.y)-origin.y,W(p.z)-origin.z};
        W d=x[0]*x[0]+x[1]*x[1]+x[2]*x[2];++count;norm+=d;
        for(unsigned i=0;i<3;++i){s[i]+=x[i];t[i]+=d*x[i];for(unsigned j=0;j<3;++j)q[i][j]+=x[i]*x[j];}
    }
    Point force(Point p,Point origin,I r)const{
        W x[]={W(p.x)-origin.x,W(p.y)-origin.y,W(p.z)-origin.z};
        W k=W(r)*r-x[0]*x[0]-x[1]*x[1]-x[2]*x[2];
        W dot=x[0]*s[0]+x[1]*s[1]+x[2]*s[2],out[3]{};
        // sum_j (r^2-|x-y_j|^2)(x-y_j). Self term is identically zero.
        for(unsigned i=0;i<3;++i){
            W xs=x[0]*q[i][0]+x[1]*q[i][1]+x[2]*q[i][2];
            out[i]=(k*count+2*dot-norm)*x[i]-k*s[i]-2*xs+t[i];
            if(out[i]<std::numeric_limits<I>::min()||out[i]>std::numeric_limits<I>::max())throw std::logic_error("moment bound");
        }return {I(out[0]),I(out[1]),I(out[2])};
    }
};
inline bool complete(const Bounds& a,const Bounds& b,I r){
    W sum=0;
    for(unsigned k=0;k<3;++k){
        I x=axis(a.hi,k)-axis(b.lo,k),y=axis(b.hi,k)-axis(a.lo,k);
        W d=std::max(x,y);sum+=d*d;
    }return sum<W(r)*r;
}
inline bool separate(const Bounds& a,const Bounds& b,I r){
    W sum=0;for(unsigned k=0;k<3;++k){
        W d=std::max({I(0),axis(a.lo,k)-axis(b.hi,k),axis(b.lo,k)-axis(a.hi,k)});sum+=d*d;
    }return sum>=W(r)*r;
}
using Key=cuda60::Key;
struct Hash{
    std::size_t operator()(const Key& k)const noexcept{
        auto mix=[](std::uint64_t x){x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);};
        return static_cast<std::size_t>(mix(k.x)^(mix(k.y)+UINT64_C(0x9e3779b97f4a7c15))^(mix(k.z)+UINT64_C(0x243f6a8885a308d3)));
    }
};
struct Equal{bool operator()(Key a,Key b)const noexcept{return cuda60::equal(a,b);}};
struct Cell{Key key;Bounds box;std::vector<std::size_t> ids;Moment moment;};
inline Result aggregate(const Points& p,I r){
    cuda58::validate(p,r);Result out;out.stats.actual=Route::aggregate;out.force.resize(p.size());
    if(p.empty())return out;
    auto all=bounds(p);
    // Whole-scene complete contact: O(N) moments, no cell allocation.
    if(complete(all,all,r)){
        Moment m;for(auto x:p)m.add(x,all.lo);
        for(std::size_t i=0;i<p.size();++i)out.force[i]=m.force(p[i],all.lo,r);
        out.stats.aggregated_pairs=pairs(p.size());out.stats.moment_evaluations=p.size();return out;
    }
    const I width=std::max<I>(1,r/2);
    const int reach=static_cast<int>((r-1)/width+1);
    std::unordered_map<Key,std::size_t,Hash,Equal> index;index.reserve(p.size());std::vector<Cell> cells;
    for(std::size_t i=0;i<p.size();++i){
        auto key=cuda60::key_of(p[i],width);auto entry=index.emplace(key,cells.size());
        if(entry.second)cells.push_back({key,{p[i],p[i]},{},{}});
        auto& c=cells[entry.first->second];c.ids.push_back(i);extend(c.box,p[i]);
    }
    for(auto& c:cells)for(auto i:c.ids)c.moment.add(p[i],c.box.lo);
    for(std::size_t a=0;a<cells.size();++a){
        const auto& c=cells[a];
        for(int x=-reach;x<=reach;++x)for(int y=-reach;y<=reach;++y)for(int z=-reach;z<=reach;++z){
            auto it=index.find({c.key.x+x,c.key.y+y,c.key.z+z});
            if(it==index.end()||it->second<a)continue;
            const auto b=it->second;const auto& d=cells[b];
            if(separate(c.box,d.box,r))continue;
            // Only aggregate if every cross-cell pair is strictly inside the radius
            // and there are enough points to pay for the moment evaluation.
            bool economical=a==b?c.ids.size()>=16:(c.ids.size()>=16&&d.ids.size()>=16);
            if(economical&&complete(c.box,d.box,r)){
                for(auto i:c.ids)cuda58::add(out.force[i],d.moment.force(p[i],d.box.lo,r));
                out.stats.moment_evaluations+=c.ids.size();
                if(a!=b){
                    for(auto j:d.ids)cuda58::add(out.force[j],c.moment.force(p[j],c.box.lo,r));
                    out.stats.moment_evaluations+=d.ids.size();
                }
                out.stats.aggregated_pairs+=a==b?pairs(c.ids.size()):std::uint64_t(c.ids.size())*d.ids.size();
            }else if(a==b){
                for(std::size_t i=0;i<c.ids.size();++i)for(std::size_t j=i+1;j<c.ids.size();++j){add_pair(out.force,p,c.ids[i],c.ids[j],r);++out.stats.pairs;}
            }else for(auto i:c.ids)for(auto j:d.ids){add_pair(out.force,p,i,j,r);++out.stats.pairs;}
        }
    }return out;
}
inline Result compute(const Points& p,I r,Route route=Route::adaptive){
    if(route==Route::adaptive){
        cuda58::validate(p,r);auto b=bounds(p);
        if(p.size()<32)route=Route::all_pairs;
        else if(complete(b,b,r))route=Route::aggregate;
        else {
            // Cheap bounded scene heuristic. Calibrate actual timing separately.
            // Estimate contacts via deterministic sampled pairs; dense -> moments,
            // sparse -> sweep along widest axis. No correctness dependency.
            unsigned hit=0,total=0;
            for(std::size_t k=0;k<64;++k){
                auto i=(k*UINT64_C(2654435761))%p.size(),j=(k*UINT64_C(11400714819323198485)+17)%p.size();
                if(i==j)continue;++total;
                auto a=p[i],d=p[j];W x=W(a.x)-d.x,y=W(a.y)-d.y,z=W(a.z)-d.z;
                if(x*x+y*y+z*z<W(r)*r)++hit;
            }
            route=hit*8>total?Route::aggregate:Route::sweep;
        }
    }
    if(route==Route::aggregate)return aggregate(p,r);
    if(route==Route::sweep)return sweep(p,r);
    Result out;out.stats.actual=route;
    if(route==Route::all_pairs){out.force=cuda58::cpu_reference(p,r);out.stats.pairs=p.empty()?0:pairs(p.size());}
    else if(route==Route::grid){auto g=cuda60::host_grid_force(p,r);out.force=std::move(g.force);out.stats.pairs=g.candidate_visits/2;}
    else throw std::invalid_argument("route");
    return out;
}
}

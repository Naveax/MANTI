#pragma once
#include "../../cuda/v60/spatial_grid.hpp"
#include <cmath>
#include <cstddef>
namespace manti::hybrid65 {
using cuda58::I;using cuda58::Point;using cuda60::Grid;
struct Partition {std::size_t cpu_count=0,gpu_count=0;long double cpu_weight=0,gpu_weight=0;};
// Internal validated sorted grid. Weight = 27 lookup units + directed neighbor visits.
inline Partition partition(const Grid& g,unsigned gpu_permille){
    if(gpu_permille>1000)throw std::invalid_argument("GPU share");
    std::vector<long double> weights;weights.reserve(g.cells.size());long double total=0;
    for(const auto& c:g.cells){
        auto k=c.key;std::uint64_t neighbors=0;
        for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
            auto j=cuda60::lookup(g.cells.data(),g.cells.size(),{k.x+x,k.y+y,k.z+z});
            if(j!=g.cells.size())neighbors+=g.cells[j].end-g.cells[j].begin;
        }
        auto weight=27.L+static_cast<long double>(neighbors)-1.L;weights.push_back(weight);total+=weight*(c.end-c.begin);
    }
    auto n=g.entries.size();
    if(!gpu_permille)return {n,0,total,0};
    if(gpu_permille==1000)return {0,n,0,total};
    auto target=total*(1000-gpu_permille)/1000.L;long double before=0;
    for(std::size_t i=0;i<g.cells.size();++i){
        const auto& c=g.cells[i];auto w=weights[i];auto span=c.end-c.begin;
        if(before+w*span>=target){
            auto k=static_cast<std::size_t>(std::floor((target-before)/w+0.5L));if(k>span)k=span;
            auto cpu=static_cast<std::size_t>(c.begin)+k;auto cw=before+w*k;
            return {cpu,n-cpu,cw,total-cw};
        }
        before+=w*span;
    }
    return {n,0,total,0};
}
inline std::vector<Point> host_range(const Grid& g,I r,std::size_t begin,std::size_t end,unsigned threads){
    if(!threads||threads>64||begin>end||end>g.entries.size())throw std::invalid_argument("host range");
    std::vector<Point> out(end-begin);
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(std::size_t i=begin;i<end;++i)out[i-begin]=cuda60::force_at(g.entries.data(),g.cells.data(),g.cells.size(),i,r);
    return out;
}
inline std::vector<Point> merge(const Grid& g,const Partition& p,const std::vector<Point>& cpu,const std::vector<Point>& gpu){
    if(p.cpu_count>g.entries.size()||p.gpu_count!=g.entries.size()-p.cpu_count||cpu.size()!=p.cpu_count||gpu.size()!=p.gpu_count)throw std::invalid_argument("partition result size");
    std::vector<Point> out(g.entries.size());
    for(std::size_t i=0;i<cpu.size();++i)out[g.entries[i].id]=cpu[i];
    for(std::size_t i=0;i<gpu.size();++i)out[g.entries[p.cpu_count+i].id]=gpu[i];
    return out;
}
struct AdaptPolicy {unsigned min_share=100,max_share=900,max_step=100;double deadband=0.10;};
// Adjustment is advisory; measured branch times include GPU transfer and allocation.
// No extrapolation from pure CPU/GPU endpoints or invalid observations.
inline unsigned adjust(unsigned current,double cpu_ms,double gpu_ms,AdaptPolicy p={}){
    if(p.min_share>=p.max_share||p.max_share>=1000||!p.min_share||p.max_step>1000||!p.max_step||
       !std::isfinite(p.deadband)||p.deadband<0||p.deadband>=1||current>1000)throw std::invalid_argument("adapt policy");
    if(current<p.min_share||current>p.max_share||!std::isfinite(cpu_ms)||!std::isfinite(gpu_ms)||cpu_ms<=0||gpu_ms<=0)return current;
    auto max=std::max(cpu_ms,gpu_ms);if(std::abs(cpu_ms-gpu_ms)/max<=p.deadband)return current;
    // A fixed bounded step; no unmeasured speedup claim.
    return cpu_ms>gpu_ms?std::min(p.max_share,current+p.max_step):std::max(p.min_share,current>p.max_step?current-p.max_step:0u);
}
}

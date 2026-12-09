#pragma once
#include "../v75/calibration.hpp"
#include "../../dag/v69/batch.hpp"
#include "../../physics/v92/contact.hpp"
#include <future>
#include <memory>
#include <thread>
namespace manti::runtime94 {
using dag69::Rows;
using Candidate=runtime75::Candidate<Rows,Rows>;
using Call=runtime75::Call<Rows,Rows>;
struct Options {unsigned workers=1;std::size_t min_rows=256;};
inline void validate(Options o){if(!o.workers||o.workers>64||!o.min_rows)throw std::invalid_argument("parallel options");}
inline unsigned workers_for(std::size_t n,Options o){
    validate(o);return static_cast<unsigned>(std::min<std::size_t>(o.workers,std::max<std::size_t>(1,n/o.min_rows)));
}
// Partition without n*worker overflow.
inline std::size_t boundary(std::size_t n,unsigned k,unsigned workers){
    return (n/workers)*k+std::min<std::size_t>(n%workers,k);
}
// Each async task is joined before return or rethrow, including launch failure.
// Caller owns all referenced data for the lifetime of this call.
template<class F> void parallel(unsigned workers,F work){
    if(workers==1){work(0);return;}
    std::vector<std::future<void>> jobs;jobs.reserve(workers-1);
    for(unsigned k=1;k<workers;++k)jobs.emplace_back(std::async(std::launch::async,[&,k]{work(k);}));
    std::exception_ptr failure;
    try{work(0);}catch(...){failure=std::current_exception();}
    for(auto& j:jobs)try{j.get();}catch(...){if(!failure)failure=std::current_exception();}
    if(failure)std::rethrow_exception(failure);
}
struct MathResult {Rows outputs;unsigned workers=1;std::size_t copied_rows=0;};
// Only for independent-row CPU candidates. Factory must create isolated sessions.
// Not for incremental state, GPU-affine contexts, or cross-row side effects.
// Single caller; retire all sessions on any failure, rebuild next call.
class Batch {
    Candidate source_;Options options_;std::vector<Call> sessions_;
    void prepare(){
        if(!sessions_.empty())return;
        std::vector<Call> fresh;fresh.reserve(options_.workers);
        for(unsigned k=0;k<options_.workers;++k){auto c=source_.factory();if(!c)throw std::logic_error("empty session");fresh.push_back(std::move(c));}
        sessions_.swap(fresh);
    }
public:
    Batch(Candidate c,Options o={}):source_(std::move(c)),options_(o){
        validate(o);if(!source_.factory||source_.id.empty())throw std::invalid_argument("candidate");
    }
    MathResult evaluate(const Rows& rows){
        MathResult result;result.workers=workers_for(rows.size(),options_);
        try{
            prepare();auto count=result.workers;
            if(count==1){result.outputs=sessions_[0](rows);if(result.outputs.size()!=rows.size())throw std::logic_error("row count");return result;}
            std::vector<Rows> partial(count);
            parallel(count,[&](unsigned k){
                auto lo=boundary(rows.size(),k,count),hi=boundary(rows.size(),k+1,count);
                Rows input(rows.begin()+lo,rows.begin()+hi);
                partial[k]=sessions_[k](input);
                if(partial[k].size()!=hi-lo)throw std::logic_error("row count");
            });
            result.outputs.reserve(rows.size());
            for(auto& part:partial)for(auto& row:part)result.outputs.push_back(std::move(row));
            result.copied_rows=rows.size();return result;
        }catch(...){sessions_.clear();throw;}
    }
};
inline Candidate candidate(Candidate base,Options o){
    validate(o);auto name="v94/"+std::to_string(o.workers)+"/"+base.id;
    return {name,[base=std::move(base),o](){auto p=std::make_shared<Batch>(base,o);return [p](const Rows& rows){return p->evaluate(rows).outputs;};}};
}
using physics92::Point;using physics92::Points;using physics92::I;
enum class PhysicsRoute{grid,moments,adaptive};
struct PhysicsResult{Points force;unsigned workers=1;PhysicsRoute actual=PhysicsRoute::grid;std::uint64_t candidate_visits=0;};
// Owner-computes: each worker writes only its own output indices.
// Grid construction/validation included. No per-thread O(N) force copies.
inline PhysicsResult contact(const Points& points,I radius,Options o={},PhysicsRoute route=PhysicsRoute::adaptive){
    validate(o);cuda58::validate(points,radius);
    if(route!=PhysicsRoute::grid&&route!=PhysicsRoute::moments&&route!=PhysicsRoute::adaptive)throw std::invalid_argument("physics route");
    PhysicsResult result;result.workers=workers_for(points.size(),o);
    auto box=physics92::bounds(points);
    bool complete=physics92::complete(box,box,radius);
    if(route==PhysicsRoute::adaptive)route=complete?PhysicsRoute::moments:PhysicsRoute::grid;
    result.actual=route;
    if(route==PhysicsRoute::moments){
        if(!complete){result.force=physics92::aggregate(points,radius).force;result.workers=1;return result;}
        physics92::Moment m;for(auto p:points)m.add(p,box.lo);
        result.force.resize(points.size());
        parallel(result.workers,[&](unsigned k){
            auto lo=boundary(points.size(),k,result.workers),hi=boundary(points.size(),k+1,result.workers);
            for(auto i=lo;i<hi;++i)result.force[i]=m.force(points[i],box.lo,radius);
        });return result;
    }
    auto grid=cuda60::build_grid(points,radius);result.force.resize(points.size());
    std::vector<std::uint64_t> visits(result.workers);
    parallel(result.workers,[&](unsigned k){
        auto lo=boundary(points.size(),k,result.workers),hi=boundary(points.size(),k+1,result.workers);
        for(auto i=lo;i<hi;++i){std::uint64_t n=0;
            auto f=cuda60::force_at(grid.entries.data(),grid.cells.data(),grid.cells.size(),i,radius,&n);
            result.force[grid.entries[i].id]=f;
            if(n>std::numeric_limits<std::uint64_t>::max()-visits[k])throw std::overflow_error("visits");visits[k]+=n;
        }
    });
    for(auto n:visits){if(n>std::numeric_limits<std::uint64_t>::max()-result.candidate_visits)throw std::overflow_error("visits");result.candidate_visits+=n;}
    return result;
}
}

#pragma once
#include "../v103/pool.hpp"
#include "../v104/range.hpp"
#include <atomic>
namespace manti::runtime107 {
using runtime104::Engine;using runtime104::Result;using runtime104::Rows;
using runtime104::Builder;using runtime104::Id;using runtime104::Options;using runtime104::Candidate;
enum class Schedule{contiguous,chunked};
// Single caller; all borrowed rows and disjoint output ranges are valid until
// synchronous drain. Failed calls publish no output and retire every engine.
template<class E> class Batch {
    Builder builder_;std::vector<Id> outputs_;Options options_;
    Schedule schedule_;std::size_t grain_;
    runtime103::Pool pool_;std::vector<std::unique_ptr<E>> engines_;
    void prepare(unsigned count){
        while(engines_.size()<count)
            engines_.push_back(std::make_unique<E>(builder_,outputs_));
    }
public:
    Batch(const Builder& b,const std::vector<Id>& out,Options o={},
          Schedule schedule=Schedule::contiguous,std::size_t grain=64):
        builder_(b),outputs_(out),options_(o),schedule_(schedule),grain_(grain),pool_(o.workers){
        runtime94::validate(o);
        if(!grain_||(schedule_!=Schedule::contiguous&&schedule_!=Schedule::chunked))
            throw std::invalid_argument("schedule");
        prepare(1);
    }
    Result evaluate(const Rows& rows){
        Result r;r.workers=runtime94::workers_for(rows.size(),options_);
        try{
            prepare(r.workers);r.outputs.resize(rows.size());
            const auto n=rows.size();
            const auto chunks=n/grain_+std::size_t(n%grain_!=0);
            std::atomic<std::size_t> next{0};
            pool_.run(r.workers,[&](unsigned k){
                auto run=[&](std::size_t lo,std::size_t hi){
                    engines_[k]->evaluate_into(rows,lo,hi,r.outputs);
                };
                if(schedule_==Schedule::contiguous||r.workers==1){
                    run(runtime94::boundary(n,k,r.workers),runtime94::boundary(n,k+1,r.workers));
                    return;
                }
                // Saturating CAS claims each chunk exactly once, no wraparound.
                // Relaxed ordering suffices: pool publication/drain synchronizes data.
                for(;;){
                    auto i=next.load(std::memory_order_relaxed);
                    if(i>=chunks)break;
                    if(!next.compare_exchange_weak(i,i+1,std::memory_order_relaxed))continue;
                    const auto lo=i*grain_;
                    run(lo,lo+std::min(grain_,n-lo));
                }
            });
            return r;
        }catch(...){engines_.clear();throw;}
    }
};
template<class E> Candidate make_candidate(std::string id,const Builder& b,
    const std::vector<Id>& out,Options o,Schedule s,std::size_t grain){
    return {std::move(id),[b,out,o,s,grain](){
        auto p=std::make_shared<Batch<E>>(b,out,o,s,grain);
        return [p](const Rows& rows){return p->evaluate(rows).outputs;};
    }};
}
inline Candidate candidate(const Builder& b,const std::vector<Id>& out,Engine e,
    Options o,Schedule s=Schedule::contiguous,std::size_t grain=64){
    runtime94::validate(o);
    if(!grain||(s!=Schedule::contiguous&&s!=Schedule::chunked))throw std::invalid_argument("schedule");
    auto id="v107/"+std::to_string(o.workers)+"/"+std::to_string(o.min_rows)+"/"+
        (s==Schedule::contiguous?"static/":"chunk"+std::to_string(grain)+"/");
    switch(e){
        case Engine::rational:return make_candidate<dag90::Batch>(id+"native_rational",b,out,o,s,grain);
        case Engine::fixed:return make_candidate<dag91::Batch>(id+"fixed_integer",b,out,o,s,grain);
        case Engine::gmp:return make_candidate<dag97::Batch>(id+"gmp_reuse",b,out,o,s,grain);
        default:throw std::invalid_argument("engine");
    }
}
}

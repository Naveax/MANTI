#pragma once
#include "../v94/parallel.hpp"
#include <condition_variable>
#include <mutex>
namespace manti::runtime103 {
using runtime94::Options;using runtime94::Rows;using runtime94::Candidate;using runtime94::Call;
using runtime94::MathResult;using runtime94::workers_for;using runtime94::boundary;
// Synchronous, bounded, single-submission pool. Worker zero is the caller.
// No nested submission to this pool and no destruction during submission.
class Pool{
    unsigned capacity_;
    std::vector<std::thread> threads_;
    std::mutex mutex_,submission_;
    std::condition_variable ready_,done_;
    bool stop_=false;
    std::uint64_t epoch_=0;
    unsigned active_=0,pending_=0;
    const std::function<void(unsigned)>* task_=nullptr;
    std::exception_ptr failure_;
    void worker(unsigned id){
        std::uint64_t seen=0;
        std::unique_lock<std::mutex> lock(mutex_);
        for(;;){
            ready_.wait(lock,[&]{return stop_||epoch_!=seen;});
            if(stop_)return;
            seen=epoch_;
            if(id>=active_)continue;
            auto task=task_;
            lock.unlock();
            std::exception_ptr error;
            try{(*task)(id);}catch(...){error=std::current_exception();}
            lock.lock();
            if(error&&!failure_)failure_=error;
            if(--pending_==0)done_.notify_one();
        }
    }
    void shutdown()noexcept{
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
        ready_.notify_all();
        for(auto& t:threads_)if(t.joinable())t.join();
    }
public:
    explicit Pool(unsigned capacity):capacity_(capacity){
        runtime94::validate({capacity,1});
        threads_.reserve(capacity-1);
        try{for(unsigned i=1;i<capacity;++i)threads_.emplace_back([this,i]{worker(i);});}
        catch(...){shutdown();throw;}
    }
    ~Pool(){shutdown();}
    Pool(const Pool&)=delete;Pool& operator=(const Pool&)=delete;
    unsigned capacity()const noexcept{return capacity_;}
    unsigned background_threads()const noexcept{return capacity_-1;}
    void run(unsigned count,const std::function<void(unsigned)>& task){
        if(!count||count>capacity_||!task)throw std::invalid_argument("pool submission");
        std::lock_guard<std::mutex> submit(submission_);
        if(count==1){task(0);return;}
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(epoch_==UINT64_MAX)throw std::overflow_error("pool epoch");
            failure_=nullptr;task_=&task;active_=count;pending_=count-1;++epoch_;
        }
        ready_.notify_all();
        std::exception_ptr caller;
        try{task(0);}catch(...){caller=std::current_exception();}
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock,[&]{return pending_==0;});
        auto error=caller?caller:failure_;
        task_=nullptr;active_=0;failure_=nullptr;
        lock.unlock();
        if(error)std::rethrow_exception(error);
    }
};
// Independent-row CPU factories only, single caller. Each worker has an
// isolated session; after failure, retire sessions only after all tasks join.
class Batch{
    Candidate source_;Options options_;Pool pool_;std::vector<Call> sessions_;
    void prepare(){
        if(!sessions_.empty())return;
        std::vector<Call> fresh;fresh.reserve(options_.workers);
        for(unsigned k=0;k<options_.workers;++k){
            auto c=source_.factory();if(!c)throw std::logic_error("empty session");fresh.push_back(std::move(c));
        }
        sessions_.swap(fresh);
    }
public:
    Batch(Candidate c,Options o={}):source_(std::move(c)),options_(o),pool_(o.workers){
        runtime94::validate(o);if(!source_.factory||source_.id.empty())throw std::invalid_argument("candidate");
    }
    MathResult evaluate(const Rows& rows){
        MathResult r;r.workers=workers_for(rows.size(),options_);
        try{
            // Reject malformed rationals before GMP copy construction.
            for(auto& row:rows)for(auto& q:row)if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");
            prepare();auto count=r.workers;
            if(count==1){r.outputs=sessions_[0](rows);if(r.outputs.size()!=rows.size())throw std::logic_error("row count");return r;}
            std::vector<Rows> partial(count);
            pool_.run(count,[&](unsigned k){
                auto lo=boundary(rows.size(),k,count),hi=boundary(rows.size(),k+1,count);
                Rows input;input.reserve(hi-lo);
                // Copy numerator and denominator separately: inputs may not
                // be canonical and the downstream session owns normalization.
                for(auto i=lo;i<hi;++i){
                    std::vector<dag66::Q> row(rows[i].size());
                    for(std::size_t j=0;j<row.size();++j){
                        auto src=rows[i][j].get_mpq_t();auto dst=row[j].get_mpq_t();
                        mpz_set(mpq_numref(dst),mpq_numref(src));mpz_set(mpq_denref(dst),mpq_denref(src));
                    }input.push_back(std::move(row));
                }
                partial[k]=sessions_[k](input);
                if(partial[k].size()!=hi-lo)throw std::logic_error("row count");
            });
            r.outputs.reserve(rows.size());
            for(auto& part:partial)for(auto& row:part)r.outputs.push_back(std::move(row));
            r.copied_rows=rows.size();return r;
        }catch(...){sessions_.clear();throw;}
    }
};
inline Candidate candidate(Candidate base,Options o){
    runtime94::validate(o);
    auto name="v103/"+std::to_string(o.workers)+"/"+base.id;
    return {name,[base=std::move(base),o](){auto p=std::make_shared<Batch>(base,o);return [p](const Rows& rows){return p->evaluate(rows).outputs;};}};
}
using runtime94::Point;using runtime94::Points;using runtime94::I;
using runtime94::PhysicsRoute;using runtime94::PhysicsResult;
class ContactSession{
    Options options_;Pool pool_;
public:
    explicit ContactSession(Options o={}):options_(o),pool_(o.workers){runtime94::validate(o);}
    PhysicsResult evaluate(const Points& points,I radius,PhysicsRoute route=PhysicsRoute::adaptive){
        cuda58::validate(points,radius);
        if(route!=PhysicsRoute::grid&&route!=PhysicsRoute::moments&&route!=PhysicsRoute::adaptive)throw std::invalid_argument("physics route");
        PhysicsResult r;r.workers=workers_for(points.size(),options_);
        auto box=physics92::bounds(points);bool complete=physics92::complete(box,box,radius);
        if(route==PhysicsRoute::adaptive)route=complete?PhysicsRoute::moments:PhysicsRoute::grid;
        r.actual=route;
        if(route==PhysicsRoute::moments){
            if(!complete){r.force=physics92::aggregate(points,radius).force;r.workers=1;return r;}
            physics92::Moment m;for(auto p:points)m.add(p,box.lo);r.force.resize(points.size());
            pool_.run(r.workers,[&](unsigned k){
                for(auto i=boundary(points.size(),k,r.workers);i<boundary(points.size(),k+1,r.workers);++i)
                    r.force[i]=m.force(points[i],box.lo,radius);
            });return r;
        }
        auto grid=cuda60::build_grid(points,radius);r.force.resize(points.size());
        std::vector<std::uint64_t> visits(r.workers);
        pool_.run(r.workers,[&](unsigned k){
            for(auto i=boundary(points.size(),k,r.workers);i<boundary(points.size(),k+1,r.workers);++i){
                std::uint64_t n=0;auto f=cuda60::force_at(grid.entries.data(),grid.cells.data(),grid.cells.size(),i,radius,&n);
                r.force[grid.entries[i].id]=f;
                if(n>UINT64_MAX-visits[k])throw std::overflow_error("visits");visits[k]+=n;
            }
        });
        for(auto n:visits){if(n>UINT64_MAX-r.candidate_visits)throw std::overflow_error("visits");r.candidate_visits+=n;}
        return r;
    }
};
}

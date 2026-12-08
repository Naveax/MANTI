#include "selector.hpp"
#include <chrono>
#include <numeric>
#include <random>
namespace manti::dag74 {
namespace {
template<class T> class RowSession final:public Session{
    T engine_;
public:
    RowSession(const Builder& b,const std::vector<Id>& o):engine_(b,o){}
    Rows evaluate(const Rows& rows)override{
        Rows out;out.reserve(rows.size());
        for(const auto& r:rows){engine_.reset(r);out.push_back(engine_.outputs());}return out;
    }
};
class SimdSession final:public Session{
    dag69::Batch engine_;dag69::Mode mode_;
public:
    SimdSession(const Builder& b,const std::vector<Id>& o,dag69::Mode m):engine_(b,o),mode_(m){}
    Rows evaluate(const Rows& r)override{return engine_.evaluate(r,mode_).outputs;}
};
class NativeSession final:public Session{
    dag70::Batch engine_;dag70::Options options_;
public:
    NativeSession(const Builder& b,const std::vector<Id>& o,dag70::Options p):engine_(b,o),options_(p){}
    Rows evaluate(const Rows& r)override{return engine_.evaluate(r,options_).outputs;}
};
class PersistentSession final:public Session{
    dag73::PersistentBatch engine_;
public:
    PersistentSession(const Builder& b,const std::vector<Id>& o,dag73::Options p):engine_(b,o,p){}
    Rows evaluate(const Rows& r)override{return engine_.evaluate(r).outputs;}
};
void validate(const Options& o){if(!o.max_rows||!o.buffer_budget)throw std::invalid_argument("workspace options");}
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
Trace oracle(const Builder& b,const std::vector<Id>& o,const Trace& trace){
    RowSession<dag66::Engine> ref(b,o);Trace result;result.reserve(trace.size());
    for(auto& rows:trace)result.push_back(ref.evaluate(rows));return result;
}
Sample trial(Route route,const Builder& b,const std::vector<Id>& outputs,const Options& o,const Trace& trace,const Trace& expected){
    auto t=Clock::now();auto session=make_session(route,b,outputs,o);
    auto first=session->evaluate(trace.front());Sample sample;sample.cold_ms=elapsed(t);
    if(first!=expected.front())throw std::runtime_error("cold result parity");
    for(std::size_t i=1;i<trace.size();++i){
        t=Clock::now();auto out=session->evaluate(trace[i]);sample.warm_ms.push_back(elapsed(t));
        if(out!=expected[i])throw std::runtime_error("warm result parity");
    }return sample;
}
std::vector<Evidence> measure(const std::vector<Route>& routes,const Builder& b,const std::vector<Id>& outputs,const Options& o,
    const Trace& trace,const Trace& expected,unsigned repeats,std::mt19937& rng){
    std::vector<Evidence> evidence;std::vector<std::size_t> order(routes.size());std::iota(order.begin(),order.end(),0);
    for(auto route:routes){evidence.push_back({route,{},{}});trial(route,b,outputs,o,trace,expected);}
    for(unsigned k=0;k<repeats;++k){std::shuffle(order.begin(),order.end(),rng);for(auto i:order)evidence[i].raw.push_back(trial(routes[i],b,outputs,o,trace,expected));}
    for(auto& e:evidence)e.timing=summarize(e.raw);return evidence;
}
}
std::vector<Route> candidates(const Options& o){
    validate(o);std::vector<Route> result{Route::gmp,Route::algebra,Route::adaptive,Route::native4,Route::native8};
    if(dag69::avx2_available())result.push_back(Route::avx2);
    if(dag69::avx512_available())result.push_back(Route::avx512);
    result.push_back(Route::host_model);result.push_back(Route::host_resident);
    if(o.enable_gpu&&dag73::gpu_available()){result.push_back(Route::cuda);result.push_back(Route::cuda_resident);}
    return result;
}
std::unique_ptr<Session> make_session(Route r,const Builder& b,const std::vector<Id>& outputs,const Options& o){
    validate(o);
    switch(r){
    case Route::gmp:return std::make_unique<RowSession<dag66::Engine>>(b,outputs);
    case Route::algebra:return std::make_unique<RowSession<dag67::Optimized>>(b,outputs);
    case Route::adaptive:return std::make_unique<RowSession<dag68::Engine>>(b,outputs);
    case Route::native4:return std::make_unique<SimdSession>(b,outputs,dag69::Mode::native4);
    case Route::native8:return std::make_unique<SimdSession>(b,outputs,dag69::Mode::native8);
    case Route::avx2:if(!dag69::avx2_available())throw std::runtime_error("AVX2 unavailable");return std::make_unique<SimdSession>(b,outputs,dag69::Mode::avx2);
    case Route::avx512:if(!dag69::avx512_available())throw std::runtime_error("AVX512 unavailable");return std::make_unique<SimdSession>(b,outputs,dag69::Mode::avx512);
    case Route::host_model:return std::make_unique<NativeSession>(b,outputs,dag70::Options{dag70::Mode::host_model,o.buffer_budget,o.max_rows});
    case Route::host_resident:return std::make_unique<PersistentSession>(b,outputs,dag73::Options{dag73::Mode::host_model,o.buffer_budget,o.max_rows});
    case Route::cuda:
    case Route::cuda_resident:
        if(!o.enable_gpu)throw std::invalid_argument("GPU not authorized");
        if(!dag73::gpu_available())throw std::runtime_error("CUDA unavailable");
        if(r==Route::cuda)return std::make_unique<NativeSession>(b,outputs,dag70::Options{dag70::Mode::cuda,o.buffer_budget,o.max_rows});
        return std::make_unique<PersistentSession>(b,outputs,dag73::Options{dag73::Mode::cuda,o.buffer_budget,o.max_rows});
    }throw std::invalid_argument("route");
}
Result calibrate(const Builder& b,const std::vector<Id>& outputs,const Trace& training,const Trace& holdout,const Options& o,Policy p){
    validate(o);if(!valid_policy(p)||training.size()<2||holdout.size()<2)throw std::invalid_argument("calibration policy or trace");
    for(const auto* trace:{&training,&holdout})for(auto& rows:*trace)if(rows.empty())throw std::invalid_argument("empty batch");
    Result result;
    if(!p.expected_calls)return result;
    auto start=Clock::now();auto routes=candidates(o);
    // Exclude bounded native routes when the explicit payload budget cannot hold even one row.
    dag70::Batch program(b,outputs);
    if(program.program().all_constants_native){
        try{dag70::detail::chunk_limit(program.program(),{dag70::Mode::host_model,o.buffer_budget,o.max_rows},1);}
        catch(const std::range_error&){routes.erase(std::remove_if(routes.begin(),routes.end(),[](Route r){
            return r==Route::host_model||r==Route::host_resident||r==Route::cuda||r==Route::cuda_resident;}),routes.end());}
    }
    auto reference=oracle(b,outputs,training);std::mt19937 rng(740074);
    result.training=measure(routes,b,outputs,o,training,reference,p.repeats,rng);
    const auto* best=&result.training.front();
    for(const auto& e:result.training)if(projected(e.timing,p.expected_calls)<projected(best->timing,p.expected_calls))best=&e;
    result.winner=best->route;
    if(best->route!=Route::gmp){
        auto expected=oracle(b,outputs,holdout);
        result.holdout=measure({Route::gmp,best->route},b,outputs,o,holdout,expected,p.repeats,rng);
    }
    result.calibration_ms=elapsed(start);
    if(result.holdout.size()==2&&accept(result.holdout[0].timing,result.holdout[1].timing,result.calibration_ms,p)){
        result.accepted=true;result.selected=result.winner;
    }
    return result;
}
}

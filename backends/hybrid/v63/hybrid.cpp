#include "hybrid.hpp"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
#ifdef MANTI_HYBRID_CUDA
#include "../../cuda/v58/cuda_contact.hpp"
#include "../../cuda/v59/resident_contact.hpp"
#include "../../cuda/v60/cuda_grid.hpp"
#include "../../cuda/v61/incremental_contact.hpp"
#include "../../cuda/v62/spatial_contact.hpp"
#endif
namespace manti::hybrid63 {
namespace {
class CPU final:public Session {
    Config cfg_;std::unique_ptr<NativeContact> engine_;
    std::vector<Point> read()const{
        const auto& f=engine_->native_force();std::vector<Point> out(f.size()/3);
        for(std::size_t i=0;i<out.size();++i)out[i]={f[3*i],f[3*i+1],f[3*i+2]};return out;
    }
public:
    explicit CPU(Config c):cfg_(c){}
    std::vector<Point> reset(const std::vector<Point>& p,I r)override{
        cuda58::validate(p,r);std::vector<manti::Point> q; q.reserve(p.size());for(auto v:p)q.push_back({v.x,v.y,v.z});
        auto next=std::make_unique<NativeContact>(1,r,Rational(1),cfg_);next->reset(std::move(q));engine_=std::move(next);return read();
    }
    std::vector<Point> update(const std::vector<Edit>& e)override{
        if(!engine_)throw std::logic_error("reset required");
        auto sorted=cuda59::validated_edits(engine_->native_positions().size(),e);std::vector<NativeEdit> q;q.reserve(sorted.size());
        for(auto x:sorted)q.push_back({static_cast<std::size_t>(x.id),{x.point.x,x.point.y,x.point.z}});
        engine_->update(q);return read();
    }
};
#ifdef MANTI_HYBRID_CUDA
class OneShot final:public Session {
    bool spatial_;std::vector<Point> p_;I r_=0;
    std::vector<Point> run(const std::vector<Point>& p,I r){return spatial_?cuda60::gpu_grid_force(p,r):cuda58::gpu_force(p,r);}
public:
    explicit OneShot(bool spatial):spatial_(spatial){}
    std::vector<Point> reset(const std::vector<Point>& p,I r)override{auto next=p;auto f=run(next,r);p_=std::move(next);r_=r;return f;}
    std::vector<Point> update(const std::vector<Edit>& e)override{
        if(!r_)throw std::logic_error("reset required");auto edits=cuda59::validated_edits(p_.size(),e);
        auto next=p_;for(auto x:edits)next[x.id]=x.point;
        auto f=run(next,r_);p_=std::move(next);return f;
    }
};
class Resident final:public Session {
    cuda59::ResidentContact e_;
public:
    std::vector<Point> reset(const std::vector<Point>& p,I r)override{e_.reset(p,r);e_.compute();return e_.download();}
    std::vector<Point> update(const std::vector<Edit>& e)override{e_.update(e);e_.compute();return e_.download();}
};
template<class T> class Incremental final:public Session {
    T e_;
public:
    std::vector<Point> reset(const std::vector<Point>& p,I r)override{e_.reset(p,r);return e_.download();}
    std::vector<Point> update(const std::vector<Edit>& e)override{e_.update(e);return e_.download();}
};
#endif
using Clock=std::chrono::steady_clock;
using Outputs=std::vector<std::vector<Point>>;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
Outputs reference(I r,const Trace& t,const Options& o){
    auto c=o.baseline;c.threads=1;c.use_avx2=c.use_avx512=c.use_soa=c.use_compact=c.use_sparse_force=false;
    CPU ref(c);Outputs out;out.reserve(t.frames.size()+1);out.push_back(ref.reset(t.initial,r));
    for(auto& e:t.frames)out.push_back(ref.update(e));return out;
}
Timing trial(Route route,const Options& o,I r,const Trace& trace,const Outputs& expected){
    auto s=make_session(route,o);auto t=Clock::now();auto f=s->reset(trace.initial,r);Timing ms{elapsed(t),0};
    if(f!=expected[0])throw std::runtime_error("hybrid reset parity");
    for(std::size_t i=0;i<trace.frames.size();++i){t=Clock::now();f=s->update(trace.frames[i]);ms.updates_ms+=elapsed(t);
        if(f!=expected[i+1])throw std::runtime_error("hybrid update parity");}
    return ms;
}
Timing median(std::vector<Timing> samples){
    std::sort(samples.begin(),samples.end(),[](Timing a,Timing b){return a.reset_ms<b.reset_ms;});
    auto reset=samples[samples.size()/2].reset_ms;
    std::sort(samples.begin(),samples.end(),[](Timing a,Timing b){return a.updates_ms<b.updates_ms;});
    return {reset,samples[samples.size()/2].updates_ms};
}
}
bool gpu_available(){
#ifdef MANTI_HYBRID_CUDA
    return cuda58::gpu_available();
#else
    return false;
#endif
}
std::vector<Route> candidates(const Options& o){
    std::vector<Route> out{Route::cpu_baseline,Route::cpu_alternate};
    if(o.enable_gpu&&gpu_available())out.insert(out.end(),{Route::gpu_tiled,Route::gpu_resident,Route::gpu_spatial,Route::gpu_delta,Route::gpu_combined});return out;
}
std::unique_ptr<Session> make_session(Route route,const Options& o){
    if(route==Route::cpu_baseline)return std::make_unique<CPU>(o.baseline);
    if(route==Route::cpu_alternate)return std::make_unique<CPU>(o.alternate);
#ifdef MANTI_HYBRID_CUDA
    if(o.enable_gpu&&gpu_available())switch(route){
        case Route::gpu_tiled:return std::make_unique<OneShot>(false);
        case Route::gpu_spatial:return std::make_unique<OneShot>(true);
        case Route::gpu_resident:return std::make_unique<Resident>();
        case Route::gpu_delta:return std::make_unique<Incremental<cuda61::IncrementalContact>>();
        case Route::gpu_combined:return std::make_unique<Incremental<cuda62::SpatialContact>>();
        default:break;
    }
#endif
    throw std::invalid_argument("route unavailable or disabled");
}
Result calibrate(I r,const Options& o,const Trace& training,const Trace& holdout,CalibrationPolicy p){
    if(training.frames.empty()||holdout.frames.empty()||training.initial.size()!=holdout.initial.size()||p.repeats<3||p.repeats>15||p.repeats%2==0||
       !std::isfinite(p.min_gain)||p.min_gain<0||p.min_gain>=1)throw std::invalid_argument("calibration inputs");
    auto start=Clock::now();auto routes=candidates(o);Result result;result.candidates=routes.size();
    auto expected=reference(r,training,o);
    std::mt19937 rng(630063);std::vector<std::size_t> order(routes.size());std::iota(order.begin(),order.end(),0);
    std::vector<std::vector<Timing>> samples(routes.size());
    for(auto route:routes)trial(route,o,r,training,expected);
    for(unsigned k=0;k<p.repeats;++k){std::shuffle(order.begin(),order.end(),rng);for(auto i:order)samples[i].push_back(trial(routes[i],o,r,training,expected));}
    result.training_baseline=median(samples[0]);result.training_winner=result.training_baseline;
    for(std::size_t i=1;i<routes.size();++i){auto m=median(samples[i]);if(m.updates_ms<result.training_winner.updates_ms){result.winner=routes[i];result.training_winner=m;}}
    if(result.winner!=Route::cpu_baseline){
        auto oracle=reference(r,holdout,o);std::vector<Timing> a,b;
        trial(Route::cpu_baseline,o,r,holdout,oracle);trial(result.winner,o,r,holdout,oracle);
        for(unsigned k=0;k<p.repeats;++k){if(rng()%2){a.push_back(trial(Route::cpu_baseline,o,r,holdout,oracle));b.push_back(trial(result.winner,o,r,holdout,oracle));}
            else{b.push_back(trial(result.winner,o,r,holdout,oracle));a.push_back(trial(Route::cpu_baseline,o,r,holdout,oracle));}}
        result.holdout_baseline=median(a);result.holdout_winner=median(b);
    }
    result.calibration_ms=elapsed(start);
    result.accepted=result.winner!=Route::cpu_baseline&&accept(result.holdout_baseline,result.holdout_winner,result.calibration_ms,holdout.frames.size(),p);
    if(result.accepted)result.selected=result.winner;
    return result;
}
}

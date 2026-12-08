#pragma once
#include "manti.hpp"
#include "calibration_policy.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>
namespace manti {
struct CalibrationTrace {
    std::vector<Point> initial;
    std::vector<std::vector<NativeEdit>> frames;
};
struct CalibrationResult {
    Config selected;
    bool accepted=false;
    unsigned candidates=0;
    std::size_t winner=0;
    double training_baseline_ms=0,training_winner_ms=0;
    double holdout_baseline_ms=0,holdout_winner_ms=0,calibration_ms=0;
};
namespace detail {
inline bool same_calibration_config(const Config& a,const Config& b) noexcept {
    return a.threads==b.threads&&a.factor==b.factor&&a.rebuild_percent==b.rebuild_percent&&a.parallel_min==b.parallel_min&&
        a.use_avx2==b.use_avx2&&a.use_avx512==b.use_avx512&&a.use_soa==b.use_soa&&a.use_compact==b.use_compact&&a.use_sparse_force==b.use_sparse_force;
}
inline std::vector<Config> calibration_candidates(Config baseline){
    std::vector<Config> out{baseline};
    for(unsigned mode=0;mode<7;++mode)for(unsigned sparse=0;sparse<2;++sparse){
        Config c=baseline;c.use_avx2=mode!=0;c.use_avx512=mode==2||mode==4||mode==6;
        c.use_soa=mode==3||mode==4;c.use_compact=mode>=5;c.use_sparse_force=sparse!=0;
        if((c.use_avx2&&!contact_avx2_available())||(c.use_avx512&&!contact_avx512_available())||(c.use_sparse_force&&c.threads==1))continue;
        if(std::none_of(out.begin(),out.end(),[&](const Config& v){return same_calibration_config(c,v);}))out.push_back(c);
    }
    return out;
}
using ForceTrace=std::vector<std::vector<std::int64_t>>;
inline ForceTrace calibration_reference(std::int64_t scale,std::int64_t radius,const Rational& k,const Config& cfg,const CalibrationTrace& trace){
    auto scalar=cfg;scalar.use_avx2=scalar.use_avx512=scalar.use_soa=scalar.use_compact=scalar.use_sparse_force=false;scalar.threads=1;
    NativeContact ref(scale,radius,k,scalar);ref.reset(trace.initial);
    ForceTrace out;out.reserve(trace.frames.size()+1);out.push_back(ref.native_force());
    for(const auto& e:trace.frames){ref.update(e);out.push_back(ref.native_force());}
    return out;
}
inline double calibration_run(std::int64_t scale,std::int64_t radius,const Rational& k,const Config& c,const CalibrationTrace& trace,const ForceTrace& ref){
    using Clock=std::chrono::steady_clock;NativeContact engine(scale,radius,k,c);engine.reset(trace.initial);
    if(engine.native_force()!=ref[0])throw std::runtime_error("calibration reset parity");
    double total=0;for(std::size_t i=0;i<trace.frames.size();++i){
        const auto start=Clock::now();engine.update(trace.frames[i]);total+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(engine.native_force()!=ref[i+1])throw std::runtime_error("calibration update parity");
    }
    return total;
}
inline double calibration_median(std::vector<double>& values){std::sort(values.begin(),values.end());return values[values.size()/2];}
}
// Explicit offline/initialization calibration. Caller supplies representative, separate holdout.
// Does not alter any live engine, persist a profile, or silently change the default.
inline CalibrationResult calibrate_contact(std::int64_t scale,std::int64_t radius,const Rational& stiffness,Config baseline,
    const CalibrationTrace& training,const CalibrationTrace& holdout,CalibrationPolicy policy={}){
    if(training.frames.empty()||holdout.frames.empty()||training.initial.size()!=holdout.initial.size()||
       policy.repeats<3||policy.repeats>15||policy.repeats%2==0||!std::isfinite(policy.min_gain)||policy.min_gain<0||policy.min_gain>=1)
        throw std::invalid_argument("calibration policy or trace");
    using Clock=std::chrono::steady_clock;const auto start=Clock::now();
    CalibrationResult result;result.selected=baseline;
    auto configs=detail::calibration_candidates(baseline);result.candidates=static_cast<unsigned>(configs.size());
    auto expected=detail::calibration_reference(scale,radius,stiffness,baseline,training);
    auto run=[&](std::size_t i,const CalibrationTrace& t,const detail::ForceTrace& ref){return detail::calibration_run(scale,radius,stiffness,configs[i],t,ref);};
    std::vector<std::vector<double>> times(configs.size());std::vector<std::size_t> order(configs.size());std::iota(order.begin(),order.end(),0);
    std::mt19937 rng(570057);
    for(auto i:order)run(i,training,expected); // warmup + parity
    for(unsigned rep=0;rep<policy.repeats;++rep){std::shuffle(order.begin(),order.end(),rng);for(auto i:order)times[i].push_back(run(i,training,expected));}
    result.training_baseline_ms=detail::calibration_median(times[0]);result.training_winner_ms=result.training_baseline_ms;
    for(std::size_t i=1;i<times.size();++i){auto ms=detail::calibration_median(times[i]);if(ms<result.training_winner_ms){result.training_winner_ms=ms;result.winner=i;}}
    if(result.winner!=0){
        auto oracle=detail::calibration_reference(scale,radius,stiffness,baseline,holdout);
        std::array<std::size_t,2> ids{0,result.winner};std::array<std::vector<double>,2> validation;
        run(0,holdout,oracle);run(result.winner,holdout,oracle);
        for(unsigned rep=0;rep<policy.repeats;++rep){unsigned first=rng()%2;validation[first].push_back(run(ids[first],holdout,oracle));validation[1-first].push_back(run(ids[1-first],holdout,oracle));}
        result.holdout_baseline_ms=detail::calibration_median(validation[0]);result.holdout_winner_ms=detail::calibration_median(validation[1]);
    }
    result.calibration_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    result.accepted=result.winner!=0&&calibration_accept(result.holdout_baseline_ms,result.holdout_winner_ms,result.calibration_ms,holdout.frames.size(),policy);
    if(result.accepted)result.selected=configs[result.winner];
    return result;
}
}

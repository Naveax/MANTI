#pragma once
#include "policy.hpp"
#include "manti/manti.hpp"
#include "../../cuda/v59/edits.hpp"
#include <memory>
namespace manti::hybrid63 {
using cuda58::Point;using cuda58::I;using cuda59::Edit;
enum class Route {cpu_baseline,cpu_alternate,gpu_tiled,gpu_resident,gpu_spatial,gpu_delta,gpu_combined};
struct Options {Config baseline;Config alternate;bool enable_gpu=false;};
struct Trace {std::vector<Point> initial;std::vector<std::vector<Edit>> frames;};
class Session {
public:
    virtual ~Session()=default;
    virtual std::vector<Point> reset(const std::vector<Point>& p,I radius)=0;
    virtual std::vector<Point> update(const std::vector<Edit>& e)=0;
};
bool gpu_available();
std::vector<Route> candidates(const Options& options);
std::unique_ptr<Session> make_session(Route route,const Options& options);
struct Result {
    Route selected=Route::cpu_baseline,winner=Route::cpu_baseline;
    bool accepted=false;std::size_t candidates=0;
    Timing training_baseline,training_winner,holdout_baseline,holdout_winner;
    double calibration_ms=0;
};
// Explicit calibration; all outputs materialized on host, exact parity required.
Result calibrate(I radius,const Options& options,const Trace& training,const Trace& holdout,CalibrationPolicy policy={});
}

#pragma once
#include "policy.hpp"
#include "../v67/algebra.hpp"
#include "../v68/adaptive_dag.hpp"
#include "../v69/batch.hpp"
#include "../v73/persistent.hpp"
#include <memory>
namespace manti::dag74 {
using dag66::Builder;using dag66::Id;using dag66::Q;using dag66::Op;using dag69::Rows;
enum class Route {gmp,algebra,adaptive,native4,native8,avx2,avx512,host_model,host_resident,cuda,cuda_resident};
struct Options {bool enable_gpu=false;std::size_t buffer_budget=64u*1024u*1024u,max_rows=65536;};
using Trace=std::vector<Rows>;
class Session {
public:
    virtual ~Session()=default;
    virtual Rows evaluate(const Rows&)=0;
};
std::vector<Route> candidates(const Options&);
std::unique_ptr<Session> make_session(Route,const Builder&,const std::vector<Id>&,const Options& = {});
struct Evidence {Route route=Route::gmp;std::vector<Sample> raw;Timing timing;};
struct Result {
    Route selected=Route::gmp,winner=Route::gmp;bool accepted=false;
    double calibration_ms=0;std::vector<Evidence> training,holdout;
};
// Train on caller data, then test winner on separate holdout. No live migration.
Result calibrate(const Builder&,const std::vector<Id>&,const Trace&,const Trace&,const Options& = {},Policy = {});
}

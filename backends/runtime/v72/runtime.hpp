#pragma once
#include "manti/manti.hpp"
#include "../../dag/v66/exact_dag.hpp"
#include "../../dag/v67/algebra.hpp"
#include "../../dag/v68/adaptive_dag.hpp"
#include "../../dag/v69/batch.hpp"
#include "../../dag/v70/batch.hpp"
#include "../../geometry/v71/geometry.hpp"
#include "../../hybrid/v63/hybrid.hpp"
#include "../../hybrid/v65/hybrid.hpp"
#include <memory>
namespace manti::runtime72 {
using dag66::Q;using dag66::Id;using dag66::Builder;using dag66::Op;
using Rows=dag69::Rows;using DagEdit=dag66::Edit;using DagStats=dag66::Stats;
using ContactPoint=cuda58::Point;using ContactEdit=cuda59::Edit;using ContactI=cuda58::I;
namespace geometry=geometry71;
enum class DagRoute {gmp,algebra,adaptive};
enum class BatchRoute {gmp,native4,native8,avx2,avx512,host_model,cuda};
enum class ContactRoute {cpu_baseline,cpu_alternate,gpu_tiled,gpu_resident,gpu_spatial,gpu_delta,gpu_combined,gpu_device_grid};
struct Capabilities {bool avx2=false,avx512=false,cuda_compiled=false,cuda_device=false;};
Capabilities capabilities(bool probe_cuda=false);
class DagSession {
public:
    virtual ~DagSession()=default;
    virtual const std::vector<Id>& inputs()const noexcept=0;
    virtual DagStats reset(const std::vector<Q>&)=0;
    virtual DagStats update(const std::vector<DagEdit>&)=0;
    virtual std::vector<Q> outputs()const=0;
};
std::unique_ptr<DagSession> make_dag(DagRoute,const Builder&,const std::vector<Id>&);
struct BatchOptions {BatchRoute route=BatchRoute::gmp;bool allow_gpu=false;bool allow_isa_fallback=false;std::size_t buffer_budget=64u*1024u*1024u,max_rows=65536;};
struct BatchStats {BatchRoute requested=BatchRoute::gmp,actual=BatchRoute::gmp;std::size_t native_rows=0,gmp_rows=0,vector_ops=0,chunks=0,peak_payload_bytes=0,upload_bytes=0,download_bytes=0;};
struct BatchResult {Rows outputs;BatchStats stats;};
class BatchSession {
    Builder source_;std::vector<Id> outputs_;
    dag69::Batch cpu_;dag70::Batch device_;
public:
    BatchSession(const Builder&,std::vector<Id>);
    const std::vector<Id>& inputs()const noexcept{return cpu_.inputs();}
    BatchResult evaluate(const Rows&,BatchOptions={})const;
};
using ContactOptions=hybrid63::Options;
using ContactSession=hybrid63::Session;
std::vector<ContactRoute> contact_routes(const ContactOptions&);
std::unique_ptr<ContactSession> make_contact(ContactRoute,const ContactOptions&);
using ContactTrace=hybrid63::Trace;
inline hybrid63::Result calibrate_contact(ContactI r,const ContactOptions& o,const hybrid63::Trace& a,const hybrid63::Trace& b,CalibrationPolicy p={}){
    return hybrid63::calibrate(r,o,a,b,p);
}
inline hybrid65::Result concurrent_contact(const std::vector<ContactPoint>& p,ContactI r,unsigned share,unsigned threads=1,bool adaptive=false,bool allow_gpu=false){
    if(share&&!allow_gpu)throw std::invalid_argument("GPU not authorized");
    return hybrid65::compute(p,r,share,threads,adaptive);
}
}

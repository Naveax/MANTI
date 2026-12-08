#include "runtime.hpp"
#ifdef MANTI72_CUDA
#include "../../cuda/v64/device_grid.hpp"
#endif
namespace manti::runtime72 {
Capabilities capabilities(bool probe_cuda){
    Capabilities c;c.avx2=dag69::avx2_available();c.avx512=dag69::avx512_available();
#ifdef MANTI72_CUDA
    c.cuda_compiled=true;if(probe_cuda)c.cuda_device=dag70::gpu_available();
#else
    (void)probe_cuda;
#endif
    return c;
}
namespace {
template<class T> class DagAdapter final:public DagSession{
    T e_;
public:
    DagAdapter(const Builder& b,const std::vector<Id>& o):e_(b,o){}
    const std::vector<Id>& inputs()const noexcept override{return e_.inputs();}
    DagStats reset(const std::vector<Q>& v)override{return e_.reset(v);}
    DagStats update(const std::vector<DagEdit>& v)override{return e_.update(v);}
    std::vector<Q> outputs()const override{return e_.outputs();}
};
#ifdef MANTI72_CUDA
class DeviceGridAdapter final:public ContactSession{
    cuda64::DeviceGrid e_;
public:
    std::vector<ContactPoint> reset(const std::vector<ContactPoint>& p,ContactI r)override{e_.reset(p,r);return e_.download();}
    std::vector<ContactPoint> update(const std::vector<ContactEdit>& e)override{e_.update(e);return e_.download();}
};
#endif
dag69::Mode cpu_mode(BatchRoute r){
    switch(r){
        case BatchRoute::gmp:return dag69::Mode::gmp;
        case BatchRoute::native4:return dag69::Mode::native4;
        case BatchRoute::native8:return dag69::Mode::native8;
        case BatchRoute::avx2:return dag69::Mode::avx2;
        case BatchRoute::avx512:return dag69::Mode::avx512;
        default:throw std::invalid_argument("batch route");
    }
}
BatchRoute from_cpu(dag69::Mode r){
    switch(r){
        case dag69::Mode::gmp:return BatchRoute::gmp;
        case dag69::Mode::native4:return BatchRoute::native4;
        case dag69::Mode::native8:return BatchRoute::native8;
        case dag69::Mode::avx2:return BatchRoute::avx2;
        case dag69::Mode::avx512:return BatchRoute::avx512;
    }throw std::logic_error("unknown CPU mode");
}
hybrid63::Route contact_mode(ContactRoute r){
    switch(r){
        case ContactRoute::cpu_baseline:return hybrid63::Route::cpu_baseline;
        case ContactRoute::cpu_alternate:return hybrid63::Route::cpu_alternate;
        case ContactRoute::gpu_tiled:return hybrid63::Route::gpu_tiled;
        case ContactRoute::gpu_resident:return hybrid63::Route::gpu_resident;
        case ContactRoute::gpu_spatial:return hybrid63::Route::gpu_spatial;
        case ContactRoute::gpu_delta:return hybrid63::Route::gpu_delta;
        case ContactRoute::gpu_combined:return hybrid63::Route::gpu_combined;
        default:throw std::invalid_argument("contact route");
    }
}
}
std::unique_ptr<DagSession> make_dag(DagRoute r,const Builder& b,const std::vector<Id>& o){
    switch(r){
        case DagRoute::gmp:return std::make_unique<DagAdapter<dag66::Engine>>(b,o);
        case DagRoute::algebra:return std::make_unique<DagAdapter<dag67::Optimized>>(b,o);
        case DagRoute::adaptive:return std::make_unique<DagAdapter<dag68::Engine>>(b,o);
    }throw std::invalid_argument("DAG route");
}
BatchSession::BatchSession(const Builder& b,std::vector<Id> o):source_(b),outputs_(std::move(o)),cpu_(source_,outputs_),device_(source_,outputs_){}
BatchResult BatchSession::evaluate(const Rows& rows,BatchOptions o)const{
    BatchResult result;result.stats.requested=o.route;result.stats.actual=o.route;
    if(o.route==BatchRoute::cuda||o.route==BatchRoute::host_model){
        if(o.route==BatchRoute::cuda&&!o.allow_gpu)throw std::invalid_argument("GPU not authorized");
        auto mode=o.route==BatchRoute::cuda?dag70::Mode::cuda:dag70::Mode::host_model;
        auto r=device_.evaluate(rows,{mode,o.buffer_budget,o.max_rows});
        result.outputs=std::move(r.outputs);result.stats.native_rows=r.stats.native_rows;result.stats.gmp_rows=r.stats.gmp_rows;
        result.stats.chunks=r.stats.chunks;result.stats.peak_payload_bytes=r.stats.peak_payload_bytes;
        result.stats.upload_bytes=r.stats.upload_bytes;result.stats.download_bytes=r.stats.download_bytes;
        return result;
    }
    auto requested=cpu_mode(o.route),actual=dag69::resolved(requested);
    if(actual!=requested&&!o.allow_isa_fallback)throw std::runtime_error("requested ISA unavailable");
    auto r=cpu_.evaluate(rows,actual);result.outputs=std::move(r.outputs);
    result.stats.actual=from_cpu(r.stats.actual);result.stats.native_rows=r.stats.native_rows;result.stats.gmp_rows=r.stats.gmp_rows;result.stats.vector_ops=r.stats.vector_ops;
    return result;
}
std::vector<ContactRoute> contact_routes(const ContactOptions& o){
    std::vector<ContactRoute> routes{ContactRoute::cpu_baseline,ContactRoute::cpu_alternate};
    if(o.enable_gpu&&capabilities(true).cuda_device)routes.insert(routes.end(),{ContactRoute::gpu_tiled,ContactRoute::gpu_resident,ContactRoute::gpu_spatial,ContactRoute::gpu_delta,ContactRoute::gpu_combined,ContactRoute::gpu_device_grid});
    return routes;
}
std::unique_ptr<ContactSession> make_contact(ContactRoute r,const ContactOptions& o){
    if(r==ContactRoute::cpu_baseline||r==ContactRoute::cpu_alternate)return hybrid63::make_session(contact_mode(r),o);
    if(!o.enable_gpu)throw std::invalid_argument("GPU not authorized");
    if(!capabilities(true).cuda_device)throw std::runtime_error("CUDA unavailable");
#ifdef MANTI72_CUDA
    if(r==ContactRoute::gpu_device_grid)return std::make_unique<DeviceGridAdapter>();
#endif
    return hybrid63::make_session(contact_mode(r),o);
}
}

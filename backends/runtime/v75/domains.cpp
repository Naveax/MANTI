#include "domains.hpp"
#ifdef MANTI75_CUDA
#include "../../cuda/v64/device_grid.hpp"
#endif
namespace manti::runtime75 {
namespace {
const char* math_name(dag74::Route r){
    switch(r){
    case dag74::Route::gmp:return "gmp";case dag74::Route::algebra:return "algebra";case dag74::Route::adaptive:return "adaptive";
    case dag74::Route::native4:return "native4";case dag74::Route::native8:return "native8";case dag74::Route::avx2:return "avx2";
    case dag74::Route::avx512:return "avx512";case dag74::Route::host_model:return "host_model";case dag74::Route::host_resident:return "host_resident";
    case dag74::Route::cuda:return "cuda";case dag74::Route::cuda_resident:return "cuda_resident";
    }throw std::invalid_argument("math route");
}
const char* contact_name(hybrid63::Route r){
    switch(r){
    case hybrid63::Route::cpu_baseline:return "cpu_baseline";case hybrid63::Route::cpu_alternate:return "cpu_alternate";
    case hybrid63::Route::gpu_tiled:return "gpu_tiled";case hybrid63::Route::gpu_resident:return "gpu_resident";
    case hybrid63::Route::gpu_spatial:return "gpu_spatial";case hybrid63::Route::gpu_delta:return "gpu_delta";case hybrid63::Route::gpu_combined:return "gpu_combined";
    }throw std::invalid_argument("contact route");
}
template<class Reset,class Update> Call<ContactCall,Forces> stateful(Reset reset,Update update){
    return [reset,update,ready=false](const ContactCall& c)mutable{
        if(c.reset){if(!c.edits.empty())throw std::invalid_argument("reset edits");auto out=reset(c.initial,c.radius);ready=true;return out;}
        if(!ready||!c.initial.empty()||c.radius)throw std::invalid_argument("update shape");
        return update(c.edits);
    };
}
template<class Compute> Call<ContactCall,Forces> full_scene(Compute compute){
    return [compute,p=std::vector<Point>{},radius=I(0)](const ContactCall& c)mutable{
        if(c.reset){if(!c.edits.empty())throw std::invalid_argument("reset edits");auto result=compute(c.initial,c.radius);p=c.initial;radius=c.radius;return result;}
        if(!radius||!c.initial.empty()||c.radius)throw std::invalid_argument("update shape");
        auto edits=cuda59::validated_edits(p.size(),c.edits);auto next=p;for(auto e:edits)next[e.id]=e.point;
        auto out=compute(next,radius);p=std::move(next);return out;
    };
}
}
std::vector<MathCandidate> math_routes(const dag74::Builder& b,const std::vector<dag74::Id>& outputs,const dag74::Options& o){
    auto routes=dag74::candidates(o);dag70::Batch program(b,outputs);
    if(program.program().all_constants_native)try{dag70::detail::chunk_limit(program.program(),{dag70::Mode::host_model,o.buffer_budget,o.max_rows},1);}
    catch(const std::range_error&){routes.erase(std::remove_if(routes.begin(),routes.end(),[](auto r){
        return r==dag74::Route::host_model||r==dag74::Route::host_resident||r==dag74::Route::cuda||r==dag74::Route::cuda_resident;}),routes.end());}
    std::vector<MathCandidate> result;auto graph=std::make_shared<const dag74::Builder>(b);
    for(auto r:routes)result.push_back({math_name(r),[graph,outputs,o,r](){
        auto session=std::shared_ptr<dag74::Session>(dag74::make_session(r,*graph,outputs,o));
        return [session](const MathRows& rows){return session->evaluate(rows);};
    }});
    return result;
}
Factory<ContactCall,Forces> contact_oracle(){
    return [](){return full_scene([](const std::vector<Point>& p,I r){return cuda58::cpu_reference(p,r);});};
}
std::vector<ContactCandidate> contact_routes(const ContactOptions& o){
    if(!o.concurrent_threads||o.concurrent_threads>64)throw std::invalid_argument("threads");
    std::vector<ContactCandidate> result;
    for(auto r:hybrid63::candidates(o.routes))result.push_back({contact_name(r),[r,o](){
        auto s=std::shared_ptr<hybrid63::Session>(hybrid63::make_session(r,o.routes));
        return stateful([s](const std::vector<Point>& p,I r){return s->reset(p,r);},[s](const std::vector<Edit>& e){return s->update(e);});
    }});
    result.push_back({"concurrent_cpu",[o](){return full_scene([o](const std::vector<Point>& p,I r){return hybrid65::compute(p,r,0,o.concurrent_threads).forces;});}});
#ifdef MANTI75_CUDA
    if(o.routes.enable_gpu&&hybrid63::gpu_available()){
        result.push_back({"gpu_device_grid",[](){auto s=std::make_shared<cuda64::DeviceGrid>();return stateful(
            [s](const std::vector<Point>& p,I r){s->reset(p,r);return s->download();},[s](const std::vector<Edit>& e){s->update(e);return s->download();});}});
        for(unsigned share:{250u,500u,750u})result.push_back({"hybrid_"+std::to_string(share),[o,share](){
            return full_scene([o,share](const std::vector<Point>& p,I r){return hybrid65::compute(p,r,share,o.concurrent_threads).forces;});}});
    }
#endif
    return result;
}
std::vector<GeometryCandidate> geometry_routes(){
    auto factory=[](g::Mode mode)->Factory<GeometryBatch,GeometryOutput>{
        return [mode](){return [mode](const GeometryBatch& batch){
            GeometryOutput out;out.reserve(batch.size());
            for(auto& c:batch){auto& a=c.p2;auto& b=c.p3;
                out.push_back({g::orientation2(a[0],a[1],a[2],mode),g::orientation3(b[0],b[1],b[2],b[3],mode),
                    g::compare_distance(a[0],a[1],a[2],a[3],mode),g::compare_distance(b[0],b[1],b[2],b[3],mode),
                    static_cast<int>(g::intersects(a[0],a[1],a[2],a[3],mode)),static_cast<int>(g::locate(a[0],a[1],a[2],a[3],mode))});}
            return out;
        };};
    };
    return {{"geometry_gmp",factory(g::Mode::gmp)},{"geometry_adaptive",factory(g::Mode::adaptive)}};
}
}
